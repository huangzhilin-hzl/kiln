"""Persistent `vllm serve --omni` (vLLM-Omni) serving engine and thin offline driver.

Supports Diffusion/Omni workloads (e.g. MiniMax-H3 FL2VA/Ref2VA, video/image/audio
generation) via OpenAI-compatible media endpoints (`/v1/videos`, `/v1/videos/sync`,
`/v1/images/generations`) and hot reload through `/collective_rpc` backed by
`kiln.engine.vllm_omni_ext.OmniHotReloadExt`.

Intentionally omits LLM-only `--max-model-len` flags and `/reset_prefix_cache` calls.
"""
from __future__ import annotations

import concurrent.futures
import gc
import io
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from kiln.bench.correctness import MediaContract, inspect_media_file
from kiln.bench.traffic import MediaRequest, media_request_bucket_label
from kiln.config import EngineConfig, TierConfig
from kiln.micro.snapshots import DIFFUSION_SEQ_BUCKETS

from .base import (
    Engine,
    MeasureResult,
    bucket_latencies_for_media,
    shutdown_process_group,
)
from .media_replay import build_media_payload, replay_media_request
from .prebuild import ensure_extension_cache_env
from .vllm_omni_ext import decode_probe_value
from .vllm_profiler import build_trace_payload, configure_torch_profiler

_OMNI_INTERNAL_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "unified_memory",
        "cfg_distilled",
        "is_cfg_distilled",
        "endpoint",
        "media_endpoint",
        "probe_endpoint",
        "sync_video_endpoint",
        "use_sync_video_endpoint",
        "request_format",
        "video_request_format",
        "max_concurrency",
        "max_model_len",
        "model",
        "model_name",
    }
)

_OMNI_STORE_TRUE_KEYS: frozenset[str] = frozenset(
    {
        "enable_distributed_layerwise_offload",
        "enable_diffusion_pipeline_profiler",
        "enable_cpu_offload",
        "enable_model_cpu_offload",
        "enable_sequential_cpu_offload",
        "dlo_no_use_allgather",
        "vae_use_tiling",
        "vae_use_slicing",
        "trust_remote_code",
        "enforce_eager",
    }
)

_READONLY_ALLOW_UNSUPPORTED_RPCS: frozenset[str] = frozenset({"kiln_omni_probe"})

_OFFLOAD_FLAG_KEYS: frozenset[str] = frozenset(
    {
        "enable_distributed_layerwise_offload",
        "distributed_layerwise_offload",
        "layerwise_offload",
        "enable_cpu_offload",
        "cpu_offload",
        "enable_model_cpu_offload",
        "enable_sequential_cpu_offload",
    }
)

_CFG_DISTILLED_MODEL_TOKENS: tuple[str, ...] = (
    "minimax-h3",
    "minimax_h3",
    "fasth3",
    "flux",
    "turbo",
    "schnell",
    "lcm",
    "distill",
    "dmd",
)

_IMAGE_TASKS: frozenset[str] = frozenset(
    {
        "t2i",
        "i2i",
        "image",
        "text2image",
        "image_edit",
        "img2img",
    }
)

_BOOT_LOCK = threading.Lock()


def _normalize_arg_key(key: str) -> str:
    return str(key).strip().lstrip("-").replace("-", "_").lower()


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _omni_cli_args(d: Mapping[str, Any]) -> list[str]:
    """Convert a vLLM-Omni config dict into CLI flags for `vllm serve --omni`.

    Skips `None` values and Kiln-internal keys (such as `unified_memory`, `max_model_len`,
    and `max_concurrency`), and omits `False` values for `store_true` flags like
    `--enable-distributed-layerwise-offload`, `--dlo-no-use-allgather`, `--vae-use-tiling`,
    and `--trust-remote-code`.
    """
    out: list[str] = []
    for raw_k, v in (d or {}).items():
        if v is None:
            continue
        norm_k = _normalize_arg_key(raw_k)
        if norm_k in _OMNI_INTERNAL_ONLY_KEYS:
            continue
        flag = "--" + norm_k.replace("_", "-")
        if isinstance(v, bool):
            if v is True:
                out.append(flag)
            else:
                is_store_true = (
                    norm_k in _OMNI_STORE_TRUE_KEYS
                    or norm_k.startswith(("enable_", "disable_", "no_", "dlo_no_", "vae_use_"))
                )
                if not is_store_true:
                    out.append("--no-" + flag[2:])
        elif isinstance(v, Mapping):
            out += [flag, json.dumps(dict(v))]
        elif isinstance(v, (list, tuple)):
            if v:
                out += [flag, *(json.dumps(x) if isinstance(x, Mapping) else str(x) for x in v)]
        else:
            out += [flag, str(v)]
    return out


def validate_vllm_omni_args(
    args: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Validate vLLM-Omni launch arguments and return non-fatal warnings.

    - Refuses `--enable-distributed-layerwise-offload` / `--enable-cpu-offload` when
      `unified_memory=True` (or `KILN_UNIFIED_MEMORY=1`) to prevent GB10 OOM killer crashes.
    - Rejects non-positive parallelism degrees (`num_gpus`, `usp`, `ring`, `cfg_parallel_size`, etc.).
    - Warns when `cfg_parallel_size > 1` is configured on CFG-distilled models (e.g. MiniMax-H3).
    """
    norm: dict[str, Any] = {_normalize_arg_key(k): v for k, v in (args or {}).items()}
    env_map = {str(k): str(v) for k, v in (env or {}).items()}
    warnings: list[str] = []

    unified_mem = _is_truthy(norm.get("unified_memory", False)) or _is_truthy(
        env_map.get("KILN_UNIFIED_MEMORY", "")
    )
    active_offload_flags = [k for k in sorted(_OFFLOAD_FLAG_KEYS) if _is_truthy(norm.get(k, False))]
    if unified_mem and active_offload_flags:
        flags_str = ", ".join("--" + k.replace("_", "-") for k in active_offload_flags)
        raise ValueError(
            f"Cannot enable {flags_str} when unified_memory=True: on unified-memory systems "
            f"(e.g. GB10) CPU/layerwise offload duplicates weight buffers in shared RAM and "
            f"triggers the OOM killer."
        )

    for pkey in (
        "num_gpus",
        "usp",
        "ring",
        "tensor_parallel_size",
        "text_encoder_tp_size",
        "vae_patch_parallel_size",
        "cfg_parallel_size",
    ):
        val = norm.get(pkey)
        if val is not None:
            if isinstance(val, bool):
                raise ValueError(f"vLLM-Omni arg {pkey!r} must be a positive integer, got bool {val!r}")
            try:
                ival = int(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"vLLM-Omni arg {pkey!r} must be a positive integer, got {val!r}") from exc
            if ival <= 0:
                raise ValueError(f"vLLM-Omni arg {pkey!r} must be >= 1, got {ival}")

    cfg_p = int(norm["cfg_parallel_size"]) if norm.get("cfg_parallel_size") is not None else 1
    model_name = str(norm.get("model") or norm.get("model_name") or "").strip()
    model_low = model_name.lower()
    task_type = str(norm.get("task_type") or "").strip().lower()
    raw_gs = norm.get("guidance_scale")
    gs_is_distilled = False
    if raw_gs is not None and not isinstance(raw_gs, bool):
        try:
            gs_is_distilled = float(raw_gs) <= 1.0
        except (TypeError, ValueError):
            gs_is_distilled = False

    is_cfg_distilled = (
        _is_truthy(norm.get("cfg_distilled", False))
        or _is_truthy(norm.get("is_cfg_distilled", False))
        or any(tok in model_low for tok in _CFG_DISTILLED_MODEL_TOKENS)
        or task_type in ("fl2va", "ref2va")
        or gs_is_distilled
    )
    if cfg_p > 1 and is_cfg_distilled:
        label = model_name or task_type or "CFG-distilled model"
        warnings.append(
            f"cfg_parallel_size={cfg_p} is redundant on CFG-distilled model {label!r}; "
            f"set cfg_parallel_size=1 and allocate GPUs to USP/Ring/TP instead."
        )

    if _is_truthy(norm.get("dlo_no_use_allgather", False)) and not _is_truthy(
        norm.get("enable_distributed_layerwise_offload", False)
    ):
        warnings.append(
            "dlo_no_use_allgather=True has no effect unless enable_distributed_layerwise_offload=True."
        )

    return warnings


def _default_omni_media_request(
    *,
    prompt: str = (
        "A cinematic wide shot of golden sunlight filtering through a misty pine forest "
        "with gentle wind rustling leaves and distant birdsong"
    ),
    num_inference_steps: int | None = None,
    seed: int = 42,
) -> MediaRequest:
    """Build a MiniMax-H3-valid text-to-video-audio (T2VA) default `MediaRequest`."""
    return MediaRequest(
        task="t2va",
        prompt=prompt,
        width=1344,
        height=768,
        num_frames=124,
        fps=24,
        duration_s=5.0,
        num_inference_steps=num_inference_steps,
        seed=seed,
        extra={
            "aspect_ratio": "16:9",
            "flow_shift": 12,
            "audio_flow_shift": 3.0,
        },
    )


def _flatten_rpc_results(raw: Any) -> Any:
    """Flatten nested stage/executor RPC result lists (`[[rank0, ...]]` -> `[rank0, ...]`)."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        return raw
    flat: list[Any] = []

    def _walk(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)
        else:
            flat.append(item)

    _walk(raw)
    return flat


def _validate_rpc_results(method: str, raw: Any) -> Any:
    """Flatten `/collective_rpc` results and raise `RuntimeError` on rank/stage failure dicts.

    vLLM-Omni `StagePool.collective_rpc` catches worker exceptions on custom RPCs and returns
    `{"supported": False, "error": "..."}` with HTTP 200. Mutating and standard RPCs must fail
    loudly whenever any rank/stage reports `error`, `ok is False`, or `supported is False`.
    Read-only `kiln_omni_probe` is allowed to return `{"supported": False}` when no `error`
    is present.
    """
    flat = _flatten_rpc_results(raw)
    if flat is None:
        return None
    items = flat if isinstance(flat, list) else [flat]
    allow_unsupported = method in _READONLY_ALLOW_UNSUPPORTED_RPCS
    for item in items:
        if not isinstance(item, Mapping):
            continue
        err = item.get("error")
        if err:
            raise RuntimeError(f"vLLM-Omni collective_rpc({method!r}) failed: {err}")
        if item.get("ok") is False:
            raise RuntimeError(f"vLLM-Omni collective_rpc({method!r}) returned ok=False: {dict(item)}")
        if item.get("supported") is False and not allow_unsupported:
            raise RuntimeError(f"vLLM-Omni collective_rpc({method!r}) unsupported or failed: {dict(item)}")
        if item.get("todo") and not allow_unsupported:
            raise RuntimeError(f"vLLM-Omni collective_rpc({method!r}) not implemented on stage: {dict(item)}")
    return flat


def _coerce_media_requests(requests: Sequence[Any]) -> list[MediaRequest]:
    out: list[MediaRequest] = []
    known_keys = {
        "task",
        "prompt",
        "negative_prompt",
        "width",
        "height",
        "num_frames",
        "fps",
        "duration_s",
        "num_inference_steps",
        "steps",
        "guidance_scale",
        "seed",
        "first_frame_path",
        "last_frame_path",
        "ref_images",
        "ref_video",
        "ref_audio",
        "extra",
    }
    for req in requests or ():
        if isinstance(req, MediaRequest):
            out.append(req)
        elif isinstance(req, Mapping):
            raw_extra = req.get("extra")
            extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, Mapping) else {}
            for k, v in req.items():
                if k not in known_keys and v is not None:
                    extra.setdefault(str(k), v)
            task = str(req.get("task") or "t2va")
            if task.strip().lower() == "t2va":
                extra.setdefault("aspect_ratio", "16:9")
                extra.setdefault("flow_shift", 12)
                extra.setdefault("audio_flow_shift", 3.0)
            raw_steps = req.get("num_inference_steps")
            if raw_steps is None and "steps" in req:
                raw_steps = req.get("steps")
            ref_imgs = req.get("ref_images")
            out.append(
                MediaRequest(
                    task=task,
                    prompt=str(req.get("prompt") or ""),
                    negative_prompt=str(req.get("negative_prompt") or ""),
                    width=int(req.get("width", 1344)),
                    height=int(req.get("height", 768)),
                    num_frames=int(req.get("num_frames", 124)),
                    fps=int(req.get("fps", 24)),
                    duration_s=float(req["duration_s"]) if req.get("duration_s") is not None else 5.0,
                    num_inference_steps=int(raw_steps) if raw_steps is not None else None,
                    guidance_scale=float(req["guidance_scale"]) if req.get("guidance_scale") is not None else None,
                    seed=int(req["seed"]) if req.get("seed") is not None else None,
                    first_frame_path=(
                        str(req["first_frame_path"]) if req.get("first_frame_path") is not None else None
                    ),
                    last_frame_path=(
                        str(req["last_frame_path"]) if req.get("last_frame_path") is not None else None
                    ),
                    ref_images=[str(x) for x in ref_imgs] if isinstance(ref_imgs, (list, tuple)) else [],
                    ref_video=str(req["ref_video"]) if req.get("ref_video") is not None else None,
                    ref_audio=str(req["ref_audio"]) if req.get("ref_audio") is not None else None,
                    extra=extra,
                )
            )
    return out or [_default_omni_media_request()]


def _effective_media_request(req: MediaRequest, tier: TierConfig) -> MediaRequest:
    width, height = req.width, req.height
    if tier.resolution_override is not None:
        width, height = int(tier.resolution_override[0]), int(tier.resolution_override[1])
    num_frames = int(tier.num_frames_override) if tier.num_frames_override is not None else int(req.num_frames)
    steps = (
        int(tier.num_inference_steps_override)
        if tier.num_inference_steps_override is not None
        else req.num_inference_steps
    )
    duration_s = req.duration_s
    if tier.num_frames_override is not None and req.fps > 0:
        duration_s = float(num_frames) / float(req.fps)
    return replace(
        req,
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=steps,
        duration_s=duration_s,
    )


def _aggregate_media_results(
    eff_reqs: Sequence[MediaRequest],
    repeat_batches: Sequence[tuple[list[dict[str, Any]], float]],
    *,
    concurrent_mode: bool,
    kernel_report: str | None = None,
    trace_analysis: dict[str, Any] | None = None,
) -> MeasureResult:
    """Aggregate per-repeat media replay results into a standardized Diffusion `MeasureResult`."""
    runs_latency_s: list[float] = []
    repeat_rps: list[float] = []
    all_step_ms: list[float] = []
    all_server_inf_s: list[float] = []
    all_peak_mem_mb: list[float] = []
    stage_samples: dict[str, list[float]] = defaultdict(list)
    bucket_samples: dict[str, list[float]] = defaultdict(list)

    for res_list, batch_wall_s in repeat_batches:
        if not res_list:
            continue
        lats = [max(float(r.get("latency_s", 0.0)), 1e-9) for r in res_list]
        mean_lat = sum(lats) / len(lats)
        runs_latency_s.append(mean_lat)
        if concurrent_mode and len(lats) > 1:
            eff_batch_s = max(float(batch_wall_s), max(lats), 1e-9)
        else:
            eff_batch_s = max(sum(lats), 1e-9)
        repeat_rps.append(float(len(lats)) / eff_batch_s)

        for req, r in zip(eff_reqs, res_list):
            lbl = media_request_bucket_label(req)
            bucket_samples[lbl].append(max(float(r.get("latency_s", 0.0)), 1e-9))
            dsm = r.get("denoise_step_ms")
            if isinstance(dsm, (int, float)) and not isinstance(dsm, bool) and math.isfinite(dsm) and dsm > 0:
                all_step_ms.append(float(dsm))
            inf_s = r.get("inference_time_s")
            if isinstance(inf_s, (int, float)) and not isinstance(inf_s, bool) and math.isfinite(inf_s) and inf_s > 0:
                all_server_inf_s.append(float(inf_s))
            pmem = r.get("peak_memory_mb")
            if isinstance(pmem, (int, float)) and not isinstance(pmem, bool) and math.isfinite(pmem) and pmem > 0:
                all_peak_mem_mb.append(float(pmem))
            smap = r.get("stage_ms")
            if isinstance(smap, Mapping):
                for sk, sv in smap.items():
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(sv) and sv >= 0:
                        stage_samples[str(sk)].append(float(sv))

    e2e_latency_s = float(statistics.median(runs_latency_s)) if runs_latency_s else 0.0
    e2e_mean_s = (sum(runs_latency_s) / len(runs_latency_s)) if runs_latency_s else 0.0
    denoise_step_ms = float(statistics.median(all_step_ms)) if all_step_ms else 0.0
    throughput_rps = (
        float(statistics.median(repeat_rps))
        if repeat_rps
        else ((1.0 / e2e_latency_s) if e2e_latency_s > 0 else 0.0)
    )

    stage_ms: dict[str, float] = {
        k: float(statistics.median(vals)) for k, vals in stage_samples.items() if vals
    }

    frames_list = [max(0, int(r.num_frames)) for r in eff_reqs]
    avg_frames = (sum(frames_list) / len(frames_list)) if frames_list else 0.0
    durs_list = [r.effective_duration_s for r in eff_reqs if r.effective_duration_s > 0]
    avg_media_dur_s = (sum(durs_list) / len(durs_list)) if durs_list else 0.0

    fps = (avg_frames / e2e_latency_s) if (e2e_latency_s > 0 and avg_frames > 0) else 0.0
    rtf = (e2e_latency_s / avg_media_dur_s) if (e2e_latency_s > 0 and avg_media_dur_s > 0) else 0.0

    buckets = bucket_latencies_for_media(eff_reqs, e2e_latency_s, denoise_step_ms)
    if len(bucket_samples) > 1:
        for lbl, vals in bucket_samples.items():
            if vals:
                buckets[lbl] = float(statistics.median(vals))

    extra: dict[str, Any] = {}
    if buckets:
        extra["bucket_latencies"] = buckets
    if stage_ms:
        extra["stage_ms"] = dict(stage_ms)
    if runs_latency_s:
        extra["e2e_latency_median_s"] = e2e_latency_s
        extra["e2e_latency_mean_s"] = e2e_mean_s
    if all_step_ms:
        extra["denoise_step_mean_ms"] = sum(all_step_ms) / len(all_step_ms)
    if all_server_inf_s:
        extra["server_inference_time_s"] = float(statistics.median(all_server_inf_s))
    if all_peak_mem_mb:
        extra["peak_memory_mb"] = float(max(all_peak_mem_mb))

    return MeasureResult(
        decode_tps=0.0,
        prefill_tps=0.0,
        ttft_s=0.0,
        kernel_report=kernel_report,
        trace_analysis=trace_analysis,
        extra=extra,
        e2e_latency_s=e2e_latency_s,
        denoise_step_ms=denoise_step_ms,
        throughput_rps=throughput_rps,
        fps=fps,
        rtf=rtf,
        runs_latency_s=runs_latency_s,
        stage_ms=stage_ms,
    )


def _is_image_bytes(raw_bytes: bytes | None) -> bool:
    if not raw_bytes:
        return False
    return (
        raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        or raw_bytes.startswith(b"\xff\xd8\xff")
        or (raw_bytes.startswith(b"RIFF") and b"WEBP" in raw_bytes[:16])
    )


def _is_mp4_bytes(raw_bytes: bytes | None) -> bool:
    if not raw_bytes or len(raw_bytes) < 12:
        return False
    return raw_bytes[4:8] == b"ftyp" or b"ftyp" in raw_bytes[:32]


def _try_decode_image_bytes(raw_bytes: bytes | None) -> np.ndarray | None:
    if not _is_image_bytes(raw_bytes):
        return None
    assert raw_bytes is not None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float32)
    except Exception:
        return None


def _decode_mp4_with_ffmpeg(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, MediaContract]:
    """Decode MP4 video frames (RGB uint8), audio PCM (float32), and ffprobe `MediaContract`."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg/ffprobe executables not found in PATH")

    with tempfile.TemporaryDirectory(prefix="kiln_mp4_") as tmpdir:
        mp4_path = Path(tmpdir) / "probe.mp4"
        mp4_path.write_bytes(raw_bytes)

        meta = inspect_media_file(mp4_path)
        if not meta or not meta.get("has_video"):
            raise RuntimeError("ffprobe found no valid video stream in MP4 response")

        width = int(meta.get("width") or 0)
        height = int(meta.get("height") or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"ffprobe reported invalid video dimensions: {width}x{height}")

        vproc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-map",
                "0:v:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            timeout=120.0,
            check=False,
        )
        if vproc.returncode != 0:
            err_txt = vproc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg video decode failed (rc={vproc.returncode}): {err_txt}")

        frame_bytes = width * height * 3
        raw_video = vproc.stdout
        if not raw_video or (len(raw_video) % frame_bytes) != 0:
            raise RuntimeError(
                f"ffmpeg decoded {len(raw_video)} video bytes which is not a positive multiple "
                f"of frame size {width}x{height}x3 ({frame_bytes})"
            )
        num_frames = len(raw_video) // frame_bytes
        video_frames = np.frombuffer(raw_video, dtype=np.uint8).reshape(num_frames, height, width, 3).copy()

        fps_val = float(meta.get("fps") or 0.0)
        if fps_val <= 0.0:
            dur_s = float(meta.get("duration_s") or 0.0)
            if dur_s > 0.0:
                fps_val = float(num_frames) / dur_s

        audio: np.ndarray | None = None
        audio_sr: int | None = None
        audio_ch: int | None = None
        if meta.get("has_audio"):
            audio_sr = int(meta["audio_sample_rate"]) if meta.get("audio_sample_rate") else None
            audio_ch = int(meta["audio_channels"]) if meta.get("audio_channels") else None
            aproc = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    str(mp4_path),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-",
                ],
                capture_output=True,
                timeout=120.0,
                check=False,
            )
            if aproc.returncode != 0:
                err_txt = aproc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg audio decode failed (rc={aproc.returncode}): {err_txt}")
            raw_audio = aproc.stdout
            if not raw_audio or (len(raw_audio) % 4) != 0:
                raise RuntimeError(f"ffmpeg decoded invalid audio PCM length: {len(raw_audio)} bytes")
            pcm = np.frombuffer(raw_audio, dtype=np.float32).copy()
            if pcm.size == 0:
                raise RuntimeError("MP4 audio stream decoded 0 PCM samples")
            if audio_ch and audio_ch > 1:
                usable = (pcm.size // audio_ch) * audio_ch
                audio = pcm[:usable].reshape(-1, audio_ch).T.copy()
            else:
                audio = pcm
                if audio_ch is None:
                    audio_ch = 1

        contract = MediaContract(
            width=width,
            height=height,
            fps=fps_val,
            frames=int(num_frames),
            audio_sample_rate=audio_sr,
            audio_channels=audio_ch,
        )
        return video_frames, audio, contract


def _decode_mp4_with_av(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, MediaContract]:
    """Decode MP4 video frames, audio PCM, and `MediaContract` using PyAV (`av`)."""
    import av

    with av.open(io.BytesIO(raw_bytes)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise RuntimeError("PyAV found no video stream in MP4 response")
        v_stream = v_streams[0]
        frames_list = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        if not frames_list:
            raise RuntimeError("PyAV decoded 0 video frames from MP4 response")
        video_frames = np.stack(frames_list, axis=0).astype(np.uint8, copy=False)
        height, width = int(video_frames.shape[1]), int(video_frames.shape[2])
        rate = v_stream.average_rate or v_stream.base_rate
        fps_val = float(rate) if rate else 0.0
        if fps_val <= 0.0 and container.duration and container.duration > 0:
            fps_val = float(video_frames.shape[0]) / (float(container.duration) / 1_000_000.0)
        has_audio = any(s.type == "audio" for s in container.streams)

    audio: np.ndarray | None = None
    audio_sr: int | None = None
    audio_ch: int | None = None
    if has_audio:
        with av.open(io.BytesIO(raw_bytes)) as a_container:
            a_stream = next(s for s in a_container.streams if s.type == "audio")
            audio_sr = int(a_stream.rate) if a_stream.rate else None
            audio_ch = int(getattr(a_stream, "channels", 0) or 0) or None
            chunks: list[np.ndarray] = []
            for aframe in a_container.decode(audio=0):
                arr = aframe.to_ndarray()
                if np.issubdtype(arr.dtype, np.integer):
                    info = np.iinfo(arr.dtype)
                    arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
                else:
                    arr = arr.astype(np.float32, copy=False)
                if arr.ndim == 1:
                    arr = arr[None, :]
                elif arr.ndim == 2 and getattr(aframe.format, "is_packed", False):
                    ch = int(getattr(aframe.layout, "nb_channels", 0) or audio_ch or 1)
                    arr = arr.reshape(-1, ch).T
                chunks.append(arr)
            if not chunks:
                raise RuntimeError("PyAV decoded 0 audio samples from MP4 audio stream")
            audio_cn = np.concatenate(chunks, axis=-1)
            audio = audio_cn[0] if audio_cn.shape[0] == 1 else audio_cn
            if audio_ch is None:
                audio_ch = int(audio_cn.shape[0])

    contract = MediaContract(
        width=width,
        height=height,
        fps=fps_val,
        frames=int(video_frames.shape[0]),
        audio_sample_rate=audio_sr,
        audio_channels=audio_ch,
    )
    return video_frames, audio, contract


def _decode_mp4_bytes(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, MediaContract]:
    """Decode MP4 bytes into `(video_frames, audio_or_none, media_contract)` or raise `RuntimeError`."""
    if not raw_bytes:
        raise RuntimeError("Cannot decode empty MP4 response bytes")

    errors: list[str] = []
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        try:
            return _decode_mp4_with_ffmpeg(raw_bytes)
        except Exception as exc:
            errors.append(f"ffmpeg/ffprobe: {exc}")
    else:
        errors.append("ffmpeg/ffprobe not installed")

    try:
        import av  # noqa: F401
    except ImportError:
        errors.append("PyAV (`av`) not installed")
    else:
        try:
            return _decode_mp4_with_av(raw_bytes)
        except Exception as exc:
            errors.append(f"PyAV: {exc}")

    raise RuntimeError(
        "Failed to decode MP4 video response for diffusion correctness gate ("
        + "; ".join(errors)
        + ")"
    )


class VLLMOmniServerEngine(Engine):
    """Persistent `vllm serve <model> --omni` server engine with quiesced hot-reload."""

    def __init__(self, cfg: EngineConfig, tier: TierConfig):
        self.cfg, self.tier = cfg, tier
        self.port = tier.port or 8200
        self.url = f"http://127.0.0.1:{self.port}"
        self.http = httpx.Client(
            trust_env=False,
            timeout=tier.timeout_s,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self.proc: subprocess.Popen | None = None
        self.served_name = cfg.model
        self._trace_dir: str | None = None
        self._candidate_active: bool = False
        self._baseline_graphs_dirty: bool = False
        self._log_file: Any = None

        self._inflight_lock = threading.Lock()
        self._inflight_cv = threading.Condition(self._inflight_lock)
        self._inflight_count: int = 0
        self._quiescing: bool = False

    @property
    def is_diffusion(self) -> bool:
        return True

    # ---------------------------------------------------------------- inflight quiesce / drain
    @contextmanager
    def _track_inflight(self):
        with self._inflight_cv:
            while self._quiescing:
                self._inflight_cv.wait()
            self._inflight_count += 1
        try:
            yield
        finally:
            with self._inflight_cv:
                self._inflight_count = max(0, self._inflight_count - 1)
                if self._inflight_count == 0:
                    self._inflight_cv.notify_all()

    def _drain_inflight(self, timeout_s: float | None = None) -> None:
        """Block until all in-flight media requests complete (caller holds or acquires `_inflight_lock`)."""
        eff_timeout = self.tier.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(eff_timeout, 0.0)
        with self._inflight_cv:
            while self._inflight_count > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out after {eff_timeout:.1f}s waiting for {self._inflight_count} "
                        f"in-flight vLLM-Omni request(s) to drain"
                    )
                self._inflight_cv.wait(timeout=remaining)

    @contextmanager
    def _quiesce_inflight(self, timeout_s: float | None = None):
        """Block new media requests and wait for all active in-flight requests to drain."""
        eff_timeout = self.tier.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(eff_timeout, 0.0)
        with self._inflight_cv:
            while self._quiescing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting to enter vLLM-Omni quiesce window")
                self._inflight_cv.wait(timeout=remaining)
            self._quiescing = True
        try:
            self._drain_inflight(timeout_s=max(0.0, deadline - time.monotonic()))
            yield
        finally:
            with self._inflight_cv:
                self._quiescing = False
                self._inflight_cv.notify_all()

    # ---------------------------------------------------------------- lifecycle
    def _merged_args(self) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if self.cfg.tensor_parallel_size and int(self.cfg.tensor_parallel_size) > 1:
            args["tensor_parallel_size"] = int(self.cfg.tensor_parallel_size)
        args.update(self.cfg.extra_args)
        args.update(self.tier.engine_overrides)
        return args

    def _build_launch_spec(self) -> tuple[list[str], dict[str, str], list[str]]:
        args = self._merged_args()
        merged_env = {str(k): str(v) for k, v in {**self.cfg.env, **self.tier.env}.items()}
        warnings = validate_vllm_omni_args({**args, "model": self.cfg.model}, env=merged_env)
        if self.tier.trace_kernels:
            self._trace_dir = configure_torch_profiler(args, self.tier.name)

        norm_keys = {_normalize_arg_key(k) for k in args}
        if "enable_diffusion_pipeline_profiler" not in norm_keys:
            args["enable_diffusion_pipeline_profiler"] = True

        args["worker_extension_cls"] = "kiln.engine.vllm_omni_ext.OmniHotReloadExt"
        args["port"] = self.port
        args["host"] = "127.0.0.1"
        args.pop("max_model_len", None)

        venv_bin = str(Path(sys.executable).parent)
        path_env = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        vllm_bin = shutil.which("vllm", path=path_env) or "vllm"
        cmd = [vllm_bin, "serve", self.cfg.model, "--omni", *_omni_cli_args(args)]

        env = ensure_extension_cache_env(
            {
                **os.environ,
                **merged_env,
                "PATH": path_env,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_DISABLE_COMPILE_CACHE": "1",
            }
        )
        env.pop("VLLM_TORCH_PROFILER_DIR", None)
        if self.tier.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.tier.gpus))
        return cmd, env, warnings

    def start(self) -> None:
        cmd, env, warnings = self._build_launch_spec()
        for w in warnings:
            print(f"[kiln] WARNING {self.tier.name}: {w}", file=sys.stderr)
        log = open(Path(f"vllm_omni_serve_{self.tier.name}.log"), "ab")
        self._log_file = log
        print(f"[kiln] {self.tier.name}: {shlex.join(cmd)}")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.time()
        while time.time() - t0 < 3600:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"vllm serve --omni exited ({self.proc.returncode}); "
                    f"see vllm_omni_serve_{self.tier.name}.log"
                )
            try:
                if self.http.get(f"{self.url}/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("vllm serve --omni did not become healthy in 1h")
        info = None
        try:
            info = self._rpc("kiln_info")
        except Exception:
            info = None
        print(f"[kiln] {self.tier.name}: vllm-omni server up in {time.time() - t0:.0f}s, info {info}")

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def health_probe(self) -> bool:
        if not self.is_alive():
            return False
        try:
            resp = self.http.get(f"{self.url}/health", timeout=5)
            return int(getattr(resp, "status_code", 0)) == 200
        except Exception:
            return False

    def shutdown(self) -> None:
        shutdown_process_group(self.proc, timeout=120.0)
        self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    # ---------------------------------------------------------------- reload / RPC
    def _rpc(self, method: str, *args: Any) -> Any:
        r = self.http.post(
            f"{self.url}/collective_rpc",
            json={"method": method, "args": list(args), "timeout": self.tier.timeout_s},
        )
        r.raise_for_status()
        raw = r.json().get("results") if r.content else None
        return _validate_rpc_results(method, raw)

    def hot_reload(self, candidate_path: str) -> None:
        with self._quiesce_inflight():
            rpc_args = (
                [os.path.abspath(candidate_path)]
                if self.assessment_phase == "both"
                else [os.path.abspath(candidate_path), self.assessment_phase]
            )
            self._rpc("kiln_hot_reload", *rpc_args)
            self._candidate_active = True
            self._baseline_graphs_dirty = True

    def teardown_candidate(self) -> None:
        with self._quiesce_inflight():
            self._rpc("kiln_teardown")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def teardown_candidate_lazy(self) -> None:
        if (
            "teardown_candidate" in self.__dict__
            or type(self).teardown_candidate is not VLLMOmniServerEngine.teardown_candidate
        ):
            self.teardown_candidate()
            return
        with self._quiesce_inflight():
            results = self._rpc("kiln_teardown_lazy")
            self._candidate_active = False
            items = results if isinstance(results, list) else ([results] if results is not None else [])
            all_valid = bool(items) and all(
                isinstance(r, Mapping) and bool(r.get("baseline_graphs_valid", False))
                for r in items
            )
            self._baseline_graphs_dirty = not all_valid

    def ensure_baseline(self) -> None:
        if not self._baseline_graphs_dirty and not self._candidate_active:
            return
        with self._quiesce_inflight():
            self._rpc("kiln_ensure_baseline")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def needs_baseline_rebuild(self) -> bool:
        return bool(self._baseline_graphs_dirty)

    # ---------------------------------------------------------------- media replay / measure
    def _endpoint_for_request(self, req: MediaRequest) -> tuple[str, bool]:
        merged = self._merged_args()
        explicit = merged.get("media_endpoint") or merged.get("endpoint")
        if isinstance(explicit, str) and explicit.strip():
            ep = explicit.strip()
            return (ep if ep.startswith("/") else "/" + ep), True
        task = (req.task or "").strip().lower()
        if task in _IMAGE_TASKS:
            return "/v1/images/generations", False
        norm_merged = {_normalize_arg_key(k): v for k, v in merged.items()}
        for key in ("sync_video_endpoint", "use_sync_video_endpoint"):
            if key in norm_merged and norm_merged[key] is not None:
                return ("/v1/videos/sync" if _is_truthy(norm_merged[key]) else "/v1/videos"), False
        # Default to blocking `/v1/videos/sync` for live vLLM-Omni serving (`/v1/videos` is async).
        return "/v1/videos/sync", False

    def _request_format_for_endpoint(self, endpoint: str) -> str:
        merged = self._merged_args()
        norm_merged = {_normalize_arg_key(k): v for k, v in merged.items()}
        explicit_fmt = norm_merged.get("request_format") or norm_merged.get("video_request_format")
        if isinstance(explicit_fmt, str) and explicit_fmt.strip():
            return explicit_fmt.strip().lower()
        ep = (endpoint or "").strip().lower().rstrip("/")
        if ep == "/v1/videos" or ep.startswith("/v1/videos/"):
            return "multipart"
        return "json"

    def _replay_one(
        self,
        req: MediaRequest,
        *,
        step_override: int | None = None,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_step = (
            int(step_override)
            if step_override is not None
            else self.tier.num_inference_steps_override
        )
        endpoint, is_explicit = self._endpoint_for_request(req)
        req_fmt = self._request_format_for_endpoint(endpoint)
        with self._track_inflight():
            res = replay_media_request(
                self.http,
                self.url,
                req,
                model=self.served_name,
                endpoint=endpoint,
                timeout_s=self.tier.timeout_s,
                step_override=eff_step,
                resolution_override=self.tier.resolution_override,
                frames_override=self.tier.num_frames_override,
                skip_vae_decode=bool(self.tier.skip_vae_decode),
                extra_payload=extra_payload,
                request_format=req_fmt,
            )
            if (
                not is_explicit
                and endpoint in ("/v1/videos/sync", "/v1/videos")
                and int(res.get("status_code", 0)) in (404, 405)
            ):
                endpoint = "/v1/videos" if endpoint == "/v1/videos/sync" else "/v1/videos/sync"
                req_fmt = self._request_format_for_endpoint(endpoint)
                res = replay_media_request(
                    self.http,
                    self.url,
                    req,
                    model=self.served_name,
                    endpoint=endpoint,
                    timeout_s=self.tier.timeout_s,
                    step_override=eff_step,
                    resolution_override=self.tier.resolution_override,
                    frames_override=self.tier.num_frames_override,
                    skip_vae_decode=bool(self.tier.skip_vae_decode),
                    extra_payload=extra_payload,
                    request_format=req_fmt,
                )
        status = int(res.get("status_code", 0))
        if status >= 400 or status == 0:
            detail = ""
            jbody = res.get("json")
            if isinstance(jbody, Mapping):
                detail = str(jbody.get("detail") or jbody.get("error") or jbody.get("message") or "")
            elif isinstance(res.get("media_bytes"), (bytes, bytearray)) and res["media_bytes"]:
                detail = bytes(res["media_bytes"][:300]).decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"vLLM-Omni request to {endpoint} failed with HTTP status {status}{suffix}")
        return res

    def _kernel_report(self, requests: Sequence[MediaRequest]) -> tuple[str | None, dict[str, Any] | None]:
        if not requests:
            return None, None
        tdir = self._trace_dir
        if not tdir:
            p = (Path("runs/traces") / self.tier.name).resolve()
            p.mkdir(parents=True, exist_ok=True)
            tdir = str(p)
        req0 = requests[0]

        # Try HTTP `/start_profile` first; fall back to worker RPC `kiln_omni_profile_start/stop`.
        http_started = False
        try:
            resp = self.http.post(f"{self.url}/start_profile")
            resp.raise_for_status()
            http_started = True
        except Exception:
            http_started = False

        if http_started:
            try:
                self._replay_one(req0)
            finally:
                try:
                    self.http.post(f"{self.url}/stop_profile").raise_for_status()
                except Exception:
                    pass
            return build_trace_payload(tdir)

        try:
            self._rpc("kiln_omni_profile_start", tdir)
            try:
                self._replay_one(req0)
            finally:
                self._rpc("kiln_omni_profile_stop")
            return build_trace_payload(tdir)
        except Exception:
            return None, None

    def measure(
        self,
        requests: Sequence[MediaRequest],
        repeats: int,
        trace: bool,
    ) -> MeasureResult:
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        media_reqs = _coerce_media_requests(requests)
        eff_reqs = [_effective_media_request(r, self.tier) for r in media_reqs]
        merged = self._merged_args()
        max_conc = max(1, int(merged.get("max_concurrency", 1)))
        concurrent_mode = max_conc > 1 and len(media_reqs) > 1

        repeat_batches: list[tuple[list[dict[str, Any]], float]] = []
        if concurrent_mode:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_conc, len(media_reqs))) as pool:
                for _ in range(max(0, int(repeats))):
                    t0 = time.perf_counter()
                    res_list = list(pool.map(self._replay_one, media_reqs))
                    batch_wall_s = time.perf_counter() - t0
                    repeat_batches.append((res_list, batch_wall_s))
        else:
            for _ in range(max(0, int(repeats))):
                t0 = time.perf_counter()
                res_list = [self._replay_one(r) for r in media_reqs]
                batch_wall_s = time.perf_counter() - t0
                repeat_batches.append((res_list, batch_wall_s))

        report, trace_analysis = self._kernel_report(media_reqs) if trace else (None, None)
        return _aggregate_media_results(
            eff_reqs,
            repeat_batches,
            concurrent_mode=concurrent_mode,
            kernel_report=report,
            trace_analysis=trace_analysis,
        )

    def measure_more(
        self,
        requests: Sequence[MediaRequest],
        repeats: int,
        trace: bool,
    ) -> MeasureResult:
        return self.measure(requests, repeats, trace)

    def diffusion_probe(
        self,
        requests: Sequence[MediaRequest],
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        """Run deterministic seeded RPC probe (when supported) + HTTP media replay."""
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        media_reqs = _coerce_media_requests(requests)
        req0 = media_reqs[0]
        eff_seed = int(seed)
        eff_steps = (
            int(steps)
            if steps is not None
            else (
                int(self.tier.num_inference_steps_override)
                if self.tier.num_inference_steps_override is not None
                else req0.num_inference_steps
            )
        )
        eff_req = _effective_media_request(req0, self.tier)
        probe_req = replace(eff_req, seed=eff_seed, num_inference_steps=eff_steps)

        controls: dict[str, Any] = {
            "task": probe_req.task,
            "seed": eff_seed,
            "width": int(probe_req.width),
            "height": int(probe_req.height),
            "num_frames": int(probe_req.num_frames),
            "fps": int(probe_req.fps),
        }
        if eff_steps is not None:
            controls["steps"] = int(eff_steps)

        latents: Any = None
        video_frames: Any = None
        audio: Any = None
        media_contract: Any = None
        stage_ms: dict[str, float] = {}
        media_bytes: bytes | None = None

        # 1. Optional worker-side RPC probe (`kiln_omni_probe`).
        try:
            rpc_res = self._rpc(
                "kiln_omni_probe",
                json.dumps(probe_req.to_dict()),
                str(eff_seed),
                "" if eff_steps is None else str(eff_steps),
            )
            if isinstance(rpc_res, list) and rpc_res:
                r0 = next(
                    (
                        x
                        for x in rpc_res
                        if isinstance(x, Mapping) and x.get("supported", True) is not False
                    ),
                    rpc_res[0],
                )
            else:
                r0 = rpc_res
            if isinstance(r0, Mapping) and r0.get("supported", True) is not False:
                if r0.get("latents") is not None:
                    latents = decode_probe_value(r0["latents"])
                if r0.get("video_frames") is not None:
                    video_frames = decode_probe_value(r0["video_frames"])
                if r0.get("audio") is not None:
                    audio = decode_probe_value(r0["audio"])
                if r0.get("media_contract") is not None:
                    media_contract = r0["media_contract"]
                if isinstance(r0.get("controls"), Mapping):
                    controls.update(dict(r0["controls"]))
                    controls["seed"] = eff_seed
                if isinstance(r0.get("stage_ms"), Mapping):
                    stage_ms.update({str(k): float(v) for k, v in r0["stage_ms"].items()})
        except Exception:
            pass

        # 2. HTTP media replay probe.
        http_res = self._replay_one(probe_req, step_override=eff_steps)
        media_bytes = http_res.get("media_bytes")
        content_type = str(http_res.get("content_type") or "").lower()
        if isinstance(http_res.get("stage_ms"), Mapping):
            for k, v in http_res["stage_ms"].items():
                stage_ms.setdefault(str(k), float(v))
        if latents is None and http_res.get("latents") is not None:
            latents = decode_probe_value(http_res["latents"])

        jbody = http_res.get("json")
        if isinstance(jbody, Mapping):
            if video_frames is None and jbody.get("video_frames") is not None:
                video_frames = decode_probe_value(jbody["video_frames"])
            if audio is None and jbody.get("audio") is not None:
                audio = decode_probe_value(jbody["audio"])
            if media_contract is None and jbody.get("media_contract") is not None:
                media_contract = jbody["media_contract"]
            if isinstance(jbody.get("controls"), Mapping):
                for ck, cv in jbody["controls"].items():
                    controls.setdefault(str(ck), cv)

        # 3. Decode real image or MP4 media bytes so correctness never rubber-stamps undecoded video.
        if video_frames is None and media_bytes is not None:
            if _is_image_bytes(media_bytes):
                decoded_img = _try_decode_image_bytes(media_bytes)
                if decoded_img is not None:
                    video_frames = decoded_img
                    if media_contract is None:
                        media_contract = MediaContract(
                            width=int(decoded_img.shape[1]),
                            height=int(decoded_img.shape[0]),
                            fps=float(probe_req.fps),
                            frames=1,
                        )
                elif latents is None and audio is None:
                    raise RuntimeError(
                        "Failed to decode image response bytes in vLLM-Omni diffusion_probe"
                    )
            elif (
                _is_mp4_bytes(media_bytes)
                or content_type.startswith("video/")
                or (latents is None and audio is None)
            ):
                decoded_frames, decoded_audio, decoded_contract = _decode_mp4_bytes(media_bytes)
                video_frames = decoded_frames
                if audio is None and decoded_audio is not None:
                    audio = decoded_audio
                if media_contract is None:
                    media_contract = decoded_contract

        # Never fabricate a no-op MediaContract when no real latents, video frames, or audio were decoded.
        if latents is None and video_frames is None and audio is None:
            raise RuntimeError(
                "vLLM-Omni diffusion_probe produced no verifiable latents, video_frames, or audio "
                "(ensure synchronous /v1/videos/sync returns decodable MP4 bytes or worker returns latents)"
            )

        if media_contract is None:
            if isinstance(video_frames, np.ndarray) and video_frames.ndim == 4:
                t_len, h_val, w_val = int(video_frames.shape[0]), int(video_frames.shape[1]), int(video_frames.shape[2])
                media_contract = MediaContract(
                    width=w_val,
                    height=h_val,
                    fps=float(probe_req.fps),
                    frames=t_len,
                )
            elif isinstance(video_frames, np.ndarray) and video_frames.ndim == 3:
                media_contract = MediaContract(
                    width=int(video_frames.shape[1]),
                    height=int(video_frames.shape[0]),
                    fps=float(probe_req.fps),
                    frames=1,
                )
            else:
                media_contract = MediaContract(
                    width=int(probe_req.width),
                    height=int(probe_req.height),
                    fps=float(probe_req.fps),
                    frames=int(probe_req.num_frames),
                )

        out: dict[str, Any] = {"controls": controls}
        if latents is not None:
            out["latents"] = latents
        if video_frames is not None:
            out["video_frames"] = video_frames
        if audio is not None:
            out["audio"] = audio
        if media_contract is not None:
            out["media_contract"] = media_contract
        if stage_ms:
            out["stage_ms"] = stage_ms
        if media_bytes is not None:
            out["media_bytes"] = media_bytes
        return out

    def capture_snapshots(
        self,
        snapshot_dir: str,
        m_buckets: list[int] | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_alive():
            return None
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        buckets = [int(b) for b in m_buckets] if m_buckets else list(DIFFUSION_SEQ_BUCKETS)
        self._rpc(
            "kiln_enable_snapshot_capture",
            os.path.abspath(snapshot_dir),
            json.dumps(buckets),
        )
        try:
            probe_req = _default_omni_media_request(
                prompt="snapshot probe",
                num_inference_steps=1,
                seed=42,
            )
            self._replay_one(probe_req, step_override=1)
        finally:
            res = self._rpc("kiln_finish_snapshot_capture")
        if isinstance(res, list) and res:
            with_snaps = next(
                (r for r in res if isinstance(r, Mapping) and r.get("snapshots")),
                None,
            )
            return dict(with_snaps) if with_snaps is not None else res[0]
        return res

    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        raise NotImplementedError("VLLMOmniServerEngine is a diffusion engine; use diffusion_probe()")


class VLLMOmniOfflineEngine(Engine):
    """Thin offline vLLM-Omni engine (`vllm_omni.Omni`) sharing the exact same Diffusion contracts."""

    def __init__(self, cfg: EngineConfig, tier: TierConfig):
        self.cfg, self.tier = cfg, tier
        self.omni: Any = None
        self._trace_dir: str | None = None
        self._candidate_active: bool = False
        self._baseline_graphs_dirty: bool = False
        self._inflight_lock = threading.Lock()
        self._inflight_cv = threading.Condition(self._inflight_lock)
        self._inflight_count: int = 0
        self._quiescing: bool = False

    @property
    def is_diffusion(self) -> bool:
        return True

    @contextmanager
    def _track_inflight(self):
        with self._inflight_cv:
            while self._quiescing:
                self._inflight_cv.wait()
            self._inflight_count += 1
        try:
            yield
        finally:
            with self._inflight_cv:
                self._inflight_count = max(0, self._inflight_count - 1)
                if self._inflight_count == 0:
                    self._inflight_cv.notify_all()

    @contextmanager
    def _quiesce_inflight(self, timeout_s: float | None = None):
        eff_timeout = self.tier.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(eff_timeout, 0.0)
        with self._inflight_cv:
            while self._quiescing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting to quiesce VLLMOmniOfflineEngine")
                self._inflight_cv.wait(timeout=remaining)
            self._quiescing = True
        try:
            with self._inflight_cv:
                while self._inflight_count > 0:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out waiting for offline vLLM-Omni requests to drain")
                    self._inflight_cv.wait(timeout=remaining)
            yield
        finally:
            with self._inflight_cv:
                self._quiescing = False
                self._inflight_cv.notify_all()

    def start(self) -> None:
        with _BOOT_LOCK:
            self._start()

    def _start(self) -> None:
        merged_env = {str(k): str(v) for k, v in {**self.cfg.env, **self.tier.env}.items()}
        kwargs: dict[str, Any] = {}
        if self.cfg.tensor_parallel_size and int(self.cfg.tensor_parallel_size) > 1:
            kwargs["tensor_parallel_size"] = int(self.cfg.tensor_parallel_size)
        kwargs.update(self.cfg.extra_args)
        kwargs.update(self.tier.engine_overrides)
        warnings = validate_vllm_omni_args({**kwargs, "model": self.cfg.model}, env=merged_env)
        for w in warnings:
            print(f"[kiln] WARNING {self.tier.name}: {w}", file=sys.stderr)

        for k, v in merged_env.items():
            os.environ[k] = v
        if self.tier.gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.tier.gpus))
        os.environ.update(ensure_extension_cache_env(os.environ))
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

        clean_kwargs = {
            k: v
            for k, v in kwargs.items()
            if v is not None and _normalize_arg_key(k) not in _OMNI_INTERNAL_ONLY_KEYS
        }
        if "enable_diffusion_pipeline_profiler" not in {_normalize_arg_key(k) for k in clean_kwargs}:
            clean_kwargs["enable_diffusion_pipeline_profiler"] = True
        clean_kwargs["worker_extension_cls"] = "kiln.engine.vllm_omni_ext.OmniHotReloadExt"
        if self.tier.trace_kernels:
            self._trace_dir = configure_torch_profiler(clean_kwargs, self.tier.name)

        try:
            from vllm_omni.entrypoints.omni import Omni
        except ImportError:
            from vllm_omni import Omni  # type: ignore[no-redef]

        t0 = time.time()
        self.omni = Omni(model=self.cfg.model, **clean_kwargs)
        print(f"[kiln] {self.tier.name}: offline vllm-omni up in {time.time() - t0:.0f}s")

    def is_alive(self) -> bool:
        return self.omni is not None

    def health_probe(self) -> bool:
        return self.is_alive()

    def _rpc(self, method: str, *args: Any) -> Any:
        if self.omni is None:
            raise RuntimeError("VLLMOmniOfflineEngine is not started")
        rpc_fn = getattr(self.omni, "collective_rpc", None)
        if not callable(rpc_fn):
            raise RuntimeError("Offline vLLM-Omni driver does not expose collective_rpc")
        raw = rpc_fn(method, args=tuple(args), timeout=self.tier.timeout_s)
        return _validate_rpc_results(method, raw)

    def hot_reload(self, candidate_path: str) -> None:
        with self._quiesce_inflight():
            rpc_args = (
                (os.path.abspath(candidate_path),)
                if self.assessment_phase == "both"
                else (os.path.abspath(candidate_path), self.assessment_phase)
            )
            self._rpc("kiln_hot_reload", *rpc_args)
            self._candidate_active = True
            self._baseline_graphs_dirty = True

    def teardown_candidate(self) -> None:
        with self._quiesce_inflight():
            self._rpc("kiln_teardown")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def teardown_candidate_lazy(self) -> None:
        with self._quiesce_inflight():
            results = self._rpc("kiln_teardown_lazy")
            self._candidate_active = False
            items = results if isinstance(results, list) else ([results] if results is not None else [])
            all_valid = bool(items) and all(
                isinstance(r, Mapping) and bool(r.get("baseline_graphs_valid", False))
                for r in items
            )
            self._baseline_graphs_dirty = not all_valid

    def ensure_baseline(self) -> None:
        if not self._baseline_graphs_dirty and not self._candidate_active:
            return
        with self._quiesce_inflight():
            self._rpc("kiln_ensure_baseline")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def needs_baseline_rebuild(self) -> bool:
        return bool(self._baseline_graphs_dirty)

    def _generate_one(self, req: MediaRequest, *, step_override: int | None = None) -> dict[str, Any]:
        if self.omni is None:
            raise RuntimeError("VLLMOmniOfflineEngine is not started")
        payload = build_media_payload(
            req,
            model=self.cfg.model,
            step_override=step_override if step_override is not None else self.tier.num_inference_steps_override,
            resolution_override=self.tier.resolution_override,
            frames_override=self.tier.num_frames_override,
            skip_vae_decode=bool(self.tier.skip_vae_decode),
        )
        with self._track_inflight():
            t0 = time.perf_counter()
            raw = self.omni.generate(payload)
            latency_s = time.perf_counter() - t0
        if isinstance(raw, Mapping):
            out = dict(raw)
            out.setdefault("latency_s", latency_s)
            return out
        return {"latency_s": latency_s, "raw": raw}

    def measure(
        self,
        requests: Sequence[MediaRequest],
        repeats: int,
        trace: bool,
    ) -> MeasureResult:
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        media_reqs = _coerce_media_requests(requests)
        eff_reqs = [_effective_media_request(r, self.tier) for r in media_reqs]
        repeat_batches: list[tuple[list[dict[str, Any]], float]] = []
        for _ in range(max(0, int(repeats))):
            t0 = time.perf_counter()
            res_list = [self._generate_one(r) for r in media_reqs]
            repeat_batches.append((res_list, time.perf_counter() - t0))

        report, trace_analysis = None, None
        if trace and media_reqs:
            tdir = self._trace_dir or str((Path("runs/traces") / self.tier.name).resolve())
            Path(tdir).mkdir(parents=True, exist_ok=True)
            try:
                self._rpc("kiln_omni_profile_start", tdir)
                try:
                    self._generate_one(media_reqs[0])
                finally:
                    self._rpc("kiln_omni_profile_stop")
                report, trace_analysis = build_trace_payload(tdir)
            except Exception:
                report, trace_analysis = None, None

        return _aggregate_media_results(
            eff_reqs,
            repeat_batches,
            concurrent_mode=False,
            kernel_report=report,
            trace_analysis=trace_analysis,
        )

    def measure_more(
        self,
        requests: Sequence[MediaRequest],
        repeats: int,
        trace: bool,
    ) -> MeasureResult:
        return self.measure(requests, repeats, trace)

    def diffusion_probe(
        self,
        requests: Sequence[MediaRequest],
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        media_reqs = _coerce_media_requests(requests)
        eff_req = _effective_media_request(media_reqs[0], self.tier)
        eff_seed = int(seed)
        eff_steps = (
            int(steps)
            if steps is not None
            else (
                int(self.tier.num_inference_steps_override)
                if self.tier.num_inference_steps_override is not None
                else eff_req.num_inference_steps
            )
        )
        probe_req = replace(eff_req, seed=eff_seed, num_inference_steps=eff_steps)
        rpc_res = self._rpc(
            "kiln_omni_probe",
            json.dumps(probe_req.to_dict()),
            str(eff_seed),
            "" if eff_steps is None else str(eff_steps),
        )
        if isinstance(rpc_res, list) and rpc_res:
            r0 = next(
                (
                    x
                    for x in rpc_res
                    if isinstance(x, Mapping) and x.get("supported", True) is not False
                ),
                rpc_res[0],
            )
        else:
            r0 = rpc_res
        controls: dict[str, Any] = {
            "task": probe_req.task,
            "seed": eff_seed,
            "width": int(probe_req.width),
            "height": int(probe_req.height),
            "num_frames": int(probe_req.num_frames),
            "fps": int(probe_req.fps),
        }
        if eff_steps is not None:
            controls["steps"] = int(eff_steps)
        out: dict[str, Any] = {"controls": controls}
        if isinstance(r0, Mapping) and r0.get("supported", True) is not False:
            if r0.get("latents") is not None:
                out["latents"] = decode_probe_value(r0["latents"])
            if r0.get("video_frames") is not None:
                out["video_frames"] = decode_probe_value(r0["video_frames"])
            if r0.get("audio") is not None:
                out["audio"] = decode_probe_value(r0["audio"])
            if r0.get("stage_ms") is not None:
                out["stage_ms"] = dict(r0["stage_ms"])
            if r0.get("media_contract") is not None:
                out["media_contract"] = r0["media_contract"]
        if "latents" not in out and "video_frames" not in out:
            gen = self._generate_one(probe_req, step_override=eff_steps)
            if gen.get("latents") is not None:
                out["latents"] = decode_probe_value(gen["latents"])
            if gen.get("video_frames") is not None:
                out["video_frames"] = decode_probe_value(gen["video_frames"])
            if gen.get("audio") is not None:
                out["audio"] = decode_probe_value(gen["audio"])
            if "video_frames" not in out and isinstance(gen.get("media_bytes"), (bytes, bytearray)):
                raw_b = bytes(gen["media_bytes"])
                if _is_image_bytes(raw_b):
                    img = _try_decode_image_bytes(raw_b)
                    if img is not None:
                        out["video_frames"] = img
                else:
                    vf, au, mc = _decode_mp4_bytes(raw_b)
                    out["video_frames"] = vf
                    if "audio" not in out and au is not None:
                        out["audio"] = au
                    out.setdefault("media_contract", mc)
        if "latents" not in out and "video_frames" not in out and "audio" not in out:
            raise RuntimeError(
                "VLLMOmniOfflineEngine diffusion_probe produced no verifiable latents, video_frames, or audio"
            )
        out.setdefault(
            "media_contract",
            MediaContract(
                width=int(probe_req.width),
                height=int(probe_req.height),
                fps=float(probe_req.fps),
                frames=int(probe_req.num_frames),
            ),
        )
        return out

    def capture_snapshots(
        self,
        snapshot_dir: str,
        m_buckets: list[int] | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_alive():
            return None
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        buckets = [int(b) for b in m_buckets] if m_buckets else list(DIFFUSION_SEQ_BUCKETS)
        self._rpc("kiln_enable_snapshot_capture", os.path.abspath(snapshot_dir), json.dumps(buckets))
        try:
            self._generate_one(
                _default_omni_media_request(prompt="snapshot probe", num_inference_steps=1, seed=42),
                step_override=1,
            )
        finally:
            res = self._rpc("kiln_finish_snapshot_capture")
        if isinstance(res, list) and res:
            with_snaps = next(
                (r for r in res if isinstance(r, Mapping) and r.get("snapshots")),
                None,
            )
            return dict(with_snaps) if with_snaps is not None else res[0]
        return res

    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        raise NotImplementedError("VLLMOmniOfflineEngine is a diffusion engine; use diffusion_probe()")

    def shutdown(self) -> None:
        if self.omni is not None:
            close_fn = getattr(self.omni, "close", None) or getattr(self.omni, "shutdown", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self.omni = None
            gc.collect()


__all__ = [
    "VLLMOmniOfflineEngine",
    "VLLMOmniServerEngine",
    "_omni_cli_args",
    "validate_vllm_omni_args",
]
