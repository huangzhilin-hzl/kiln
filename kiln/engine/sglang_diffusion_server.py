"""Persistent SGLang Diffusion (`sglang serve` / `sglang.multimodal_gen`) HTTP serving engine.

Hot reload goes through SGLang's `POST /update_weights_from_disk` control-plane route
intercepted by `kiln.engine.sglang_diffusion_ext`, broadcasting synchronized RPCs across all
SP (Ulysses / Ring / KV-gather) and TP worker ranks. Active media requests (`/v1/videos`) are
drained via a quiesce guard before any hot-reload or teardown RPC is dispatched.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from kiln.bench.correctness import MediaContract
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
from .sglang_diffusion_ext import (
    all_sglang_baseline_valid,
    any_sglang_rebuilt,
    bootstrap_diffusion_env,
    deserialize_probe_value,
    encode_rpc,
    max_rpc_timing,
    parse_rpc_message,
    unwrap_sglang_snapshot_manifest,
)
from .vllm_profiler import build_trace_payload

# SGLang Diffusion `ServerArgs` uses explicit `true|false` values for these StoreBoolean flags
# (because several offload flags default to true and must accept `--flag false`).
EXPLICIT_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "dit_cpu_offload",
        "dit_layerwise_offload",
        "text_encoder_cpu_offload",
        "image_encoder_cpu_offload",
        "vae_cpu_offload",
        "pin_cpu_memory",
        "use_fsdp_inference",
        "enable_cfg_parallel",
        "vae_tiling",
        "vae_sp",
    }
)

# Internal kiln configuration knobs stripped before invoking the SGLang Diffusion CLI.
_KILN_ONLY_ARGS: frozenset[str] = frozenset(
    {
        "allow_unsafe_fsdp",
        "launch_command",
        "media_endpoint",
        "endpoint",
        "endpoint_style",
        "warmup_runs",
        "max_concurrency",
    }
)

_IMAGE_TASKS: frozenset[str] = frozenset({"t2i", "i2i", "image", "text2image", "img2img"})


def _parse_bool_value(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return False


def _coerce_degree(name: str, val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        try:
            if isinstance(val, str) and val.strip():
                iv = int(val.strip())
            else:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"SGLang Diffusion `{name}` must be a positive integer, got {val!r}") from exc
    else:
        iv = int(val)
    if iv < 1:
        raise ValueError(f"SGLang Diffusion `{name}` must be >= 1, got {iv}")
    return iv


def _is_minimax_h3_target(model: str, args: Mapping[str, Any]) -> bool:
    parts = [
        str(model or ""),
        str(args.get("model_path") or ""),
        str(args.get("pipeline") or ""),
        str(args.get("model_variant") or ""),
    ]
    hay = " ".join(parts).lower()
    compact = "".join(ch for ch in hay if ch.isalnum())
    return (
        "minimaxh3" in compact
        or "minimax-h3" in hay
        or "minimax_h3" in hay
        or "fasth3" in compact
        or "h3pipeline" in compact
    )


def check_ffmpeg_tools() -> dict[str, Any]:
    """Check availability of `ffmpeg` and `ffprobe` binaries for video/audio decoding & inspection."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    return {
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "ok": bool(ffmpeg and ffprobe),
    }


def _sglang_diffusion_cli_args(d: Mapping[str, Any]) -> list[str]:
    """Translate a YAML/config dict into `sglang serve` CLI flags for SGLang Diffusion.

    - Explicit boolean-value flags (`dit_cpu_offload`, `dit_layerwise_offload`,
      `text_encoder_cpu_offload`, `pin_cpu_memory`, `use_fsdp_inference`, etc.) are formatted
      as `--flag true|false` when `bool` (including `False`, never dropped).
    - Standard `store_true` booleans emit `--flag` when `True` and are omitted when `False`.
    - Multi-value list flags emit `--flag item1 item2 ...` (e.g.
      `--layerwise-offload-components dit text_encoder vae`).
    - Kiln-only control keys (such as `allow_unsafe_fsdp` and `launch_command`) are stripped.
    """
    out: list[str] = []
    for k, v in d.items():
        if k in _KILN_ONLY_ARGS or v is None:
            continue
        flag = "--" + str(k).replace("_", "-")
        if k in EXPLICIT_BOOL_FLAGS:
            if isinstance(v, bool):
                out += [flag, "true" if v else "false"]
            else:
                out += [flag, str(v).lower() if str(v).lower() in ("true", "false") else str(v)]
            continue
        if v is False:
            continue
        if v is True:
            out.append(flag)
        elif isinstance(v, dict):
            out += [flag, json.dumps(v)]
        elif isinstance(v, (list, tuple)):
            if v:
                out += [flag, *(str(x) for x in v)]
        else:
            out += [flag, str(v)]
    return out


def validate_sglang_diffusion_args(model: str, args: Mapping[str, Any]) -> list[str]:
    """Validate SGLang Diffusion parallelism and safety invariants; return non-fatal warnings."""
    warnings: list[str] = []

    sp_degree = _coerce_degree("sp_degree", args.get("sp_degree"))
    ulysses_degree = _coerce_degree("ulysses_degree", args.get("ulysses_degree"))
    ring_degree = _coerce_degree("ring_degree", args.get("ring_degree"))
    kv_gather_degree = _coerce_degree("kv_gather_degree", args.get("kv_gather_degree"))
    tp_size = _coerce_degree("tp_size", args.get("tp_size"))
    num_gpus = _coerce_degree("num_gpus", args.get("num_gpus"))

    if kv_gather_degree is not None and kv_gather_degree > 1:
        if (ulysses_degree is not None and ulysses_degree > 1) or (
            ring_degree is not None and ring_degree > 1
        ):
            raise ValueError(
                f"Invalid SGLang Diffusion parallelism: kv_gather_degree={kv_gather_degree} cannot be "
                f"combined with ulysses_degree={ulysses_degree} or ring_degree={ring_degree}"
            )
        if sp_degree is not None and sp_degree != kv_gather_degree:
            raise ValueError(
                f"Invalid SGLang Diffusion parallelism: sp_degree ({sp_degree}) must equal "
                f"kv_gather_degree ({kv_gather_degree}) when kv_gather_degree > 1"
            )
    elif sp_degree is not None and (ulysses_degree is not None or ring_degree is not None):
        eff_u = ulysses_degree if ulysses_degree is not None else 1
        eff_r = ring_degree if ring_degree is not None else 1
        if sp_degree != eff_u * eff_r:
            raise ValueError(
                f"Invalid SGLang Diffusion parallelism: sp_degree ({sp_degree}) must equal "
                f"ulysses_degree ({eff_u}) * ring_degree ({eff_r})"
            )

    if num_gpus is not None:
        eff_sp = sp_degree or (
            kv_gather_degree
            if (kv_gather_degree is not None and kv_gather_degree > 1)
            else (ulysses_degree or 1) * (ring_degree or 1)
        )
        eff_tp = tp_size or 1
        if eff_sp > num_gpus or eff_tp > num_gpus:
            warnings.append(
                f"num_gpus={num_gpus} is smaller than sp_degree={eff_sp} or tp_size={eff_tp}"
            )

    if _is_minimax_h3_target(model, args) and _parse_bool_value(args.get("use_fsdp_inference")):
        if _parse_bool_value(args.get("allow_unsafe_fsdp")):
            warnings.append(
                "use_fsdp_inference=True enabled on MiniMax-H3 via allow_unsafe_fsdp=True; "
                "known silent corruption risk."
            )
        else:
            raise ValueError(
                "Refusing `--use-fsdp-inference true` on MiniMax-H3 models due to known silent "
                "corruption; disable `use_fsdp_inference` or set `allow_unsafe_fsdp=True` explicitly "
                "to override."
            )

    ff = check_ffmpeg_tools()
    if not ff["ok"]:
        missing = [tool for tool in ("ffmpeg", "ffprobe") if not ff[tool]]
        warnings.append(
            f"Missing media inspection tool(s): {', '.join(missing)}; install ffmpeg for full media verification."
        )

    return warnings


def _pick_ephemeral_port(default: int = 30000) -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])
    except OSError:
        return default


def _resolved_media_request(req: MediaRequest, tier: TierConfig, steps_override: int | None = None) -> MediaRequest:
    width, height = (
        (int(tier.resolution_override[0]), int(tier.resolution_override[1]))
        if tier.resolution_override is not None
        else (int(req.width), int(req.height))
    )
    num_frames = int(tier.num_frames_override) if tier.num_frames_override is not None else int(req.num_frames)
    if steps_override is not None:
        eff_steps: int | None = int(steps_override)
    elif tier.num_inference_steps_override is not None:
        eff_steps = int(tier.num_inference_steps_override)
    else:
        eff_steps = req.num_inference_steps
    eff_duration_s = req.duration_s
    if tier.num_frames_override is not None and req.fps > 0 and num_frames > 0:
        eff_duration_s = float(num_frames) / float(req.fps)
    return dataclasses.replace(
        req,
        width=width,
        height=height,
        num_frames=num_frames,
        duration_s=eff_duration_s,
        num_inference_steps=eff_steps,
    )


def _media_duration_s(req: MediaRequest) -> float:
    if req.duration_s is not None and req.duration_s > 0:
        return float(req.duration_s)
    if req.fps > 0 and req.num_frames > 0:
        return float(req.num_frames) / float(req.fps)
    return 0.0


def _unwrap_probe_rpc(res: Any) -> dict[str, Any] | None:
    if isinstance(res, dict):
        return res
    if isinstance(res, (list, tuple)):
        dicts = [item for item in res if isinstance(item, dict)]
        for item in dicts:
            if item.get("supported"):
                return item
        return dicts[0] if dicts else None
    return None


class SGLangDiffusionServerEngine(Engine):
    """Persistent SGLang Diffusion HTTP server engine with synchronized hot-reload RPCs."""

    def __init__(self, cfg: EngineConfig, tier: TierConfig):
        self.cfg, self.tier = cfg, tier
        self.port = tier.port or 30000
        self.url = f"http://127.0.0.1:{self.port}"
        self.http = httpx.Client(
            trust_env=False,
            timeout=tier.timeout_s,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self.proc: subprocess.Popen | None = None
        self._log_file = None
        self._shutdown_called: bool = False

        merged = {**cfg.extra_args, **tier.engine_overrides}
        self.served_name = str(merged.get("served_model_name") or cfg.model)
        self._explicit_endpoint: str | None = (
            str(merged["media_endpoint"])
            if merged.get("media_endpoint")
            else (str(merged["endpoint"]) if merged.get("endpoint") else None)
        )
        self._endpoint_style: str | None = (
            str(merged["endpoint_style"]) if merged.get("endpoint_style") else None
        )
        self._launch_command = merged.get("launch_command")
        self._warmup_runs = max(0, int(merged.get("warmup_runs", 0) or 0))
        self._max_concurrency = max(1, int(merged.get("max_concurrency", 1) or 1))
        self._trace_dir: str | None = None
        self._candidate_active: bool = False
        self._baseline_graphs_dirty: bool = False

        admin_key = (
            tier.engine_overrides.get("admin_api_key")
            or cfg.extra_args.get("admin_api_key")
            or os.environ.get("SGLANG_ADMIN_API_KEY")
        )
        self._admin_headers = {"Authorization": f"Bearer {admin_key}"} if admin_key else {}

        # Quiesce / drain guard so active `/v1/videos` requests finish before control RPCs.
        self._inflight_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._inflight_lock)
        self._inflight_count: int = 0
        self._draining: bool = False

    @property
    def is_diffusion(self) -> bool:
        return True

    # ---------------------------------------------------------------- quiesce / drain guard
    @contextlib.contextmanager
    def _track_inflight(self):
        with self._inflight_cond:
            while self._draining:
                self._inflight_cond.wait(timeout=0.5)
            self._inflight_count += 1
        try:
            yield
        finally:
            with self._inflight_cond:
                self._inflight_count = max(0, self._inflight_count - 1)
                if self._inflight_count == 0:
                    self._inflight_cond.notify_all()

    @contextlib.contextmanager
    def _quiesce_for_control(self, timeout_s: float | None = None):
        limit = float(timeout_s) if timeout_s is not None else max(float(self.tier.timeout_s), 60.0)
        deadline = time.monotonic() + limit
        with self._inflight_cond:
            while self._draining:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Timed out waiting for prior SGLang Diffusion control operation")
                self._inflight_cond.wait(timeout=min(rem, 0.5))
            self._draining = True
            while self._inflight_count > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._draining = False
                    self._inflight_cond.notify_all()
                    raise TimeoutError(
                        f"Timed out waiting for {self._inflight_count} active SGLang Diffusion request(s) to drain"
                    )
                self._inflight_cond.wait(timeout=min(rem, 0.5))
        try:
            yield
        finally:
            with self._inflight_cond:
                self._draining = False
                self._inflight_cond.notify_all()

    # ---------------------------------------------------------------- lifecycle
    def _build_launch_args(self) -> tuple[dict[str, Any], list[str]]:
        args: dict[str, Any] = {
            "model_path": self.cfg.model,
            "host": "127.0.0.1",
            "port": self.port,
        }
        merged = {**self.cfg.extra_args, **self.tier.engine_overrides}
        if self.cfg.tensor_parallel_size > 1 and "tp_size" not in merged:
            args["tp_size"] = self.cfg.tensor_parallel_size
        args.update(merged)
        warnings = validate_sglang_diffusion_args(self.cfg.model, args)
        if args.get("served_model_name"):
            self.served_name = str(args["served_model_name"])
        return args, warnings

    def _build_launch_cmd(self, args: Mapping[str, Any]) -> list[str]:
        if isinstance(self._launch_command, str) and self._launch_command.strip():
            prefix = shlex.split(self._launch_command)
        elif isinstance(self._launch_command, (list, tuple)) and self._launch_command:
            prefix = [str(x) for x in self._launch_command]
        elif shutil.which("sglang"):
            prefix = ["sglang", "serve"]
        else:
            prefix = [sys.executable, "-m", "sglang.launch_server"]
        return [*prefix, *_sglang_diffusion_cli_args(args)]

    def start(self) -> None:
        self._shutdown_called = False
        args, warnings = self._build_launch_args()
        for w in warnings:
            print(f"[kiln] warning ({self.tier.name}): {w}")

        base_env = {
            **os.environ,
            **{str(k): str(v) for k, v in {**self.cfg.env, **self.tier.env}.items()},
        }
        env = bootstrap_diffusion_env(base_env)
        if self.tier.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, self.tier.gpus))
        if self.tier.trace_kernels:
            directory = (
                os.environ.get("SGLANG_TORCH_PROFILER_DIR")
                or Path("runs/traces") / self.tier.name
            )
            directory = Path(directory).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            self._trace_dir = str(directory)
            env["SGLANG_TORCH_PROFILER_DIR"] = self._trace_dir

        cmd = self._build_launch_cmd(args)
        self._log_file = open(Path(f"sglang_diffusion_serve_{self.tier.name}.log"), "ab")
        print(f"[kiln] {self.tier.name}: {shlex.join(cmd)}")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.time()
        while time.time() - t0 < 3600:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"SGLang Diffusion server exited ({self.proc.returncode}); "
                    f"see sglang_diffusion_serve_{self.tier.name}.log"
                )
            try:
                if self.http.get(f"{self.url}/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("SGLang Diffusion server did not become healthy in 1h")
        print(
            f"[kiln] {self.tier.name}: sglang diffusion server up in {time.time() - t0:.0f}s, "
            f"info {self._rpc('kiln_info')}"
        )

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def health_probe(self) -> bool:
        if self._shutdown_called:
            return False
        if self.proc is not None and self.proc.poll() is not None:
            return False
        try:
            return self.http.get(f"{self.url}/health", timeout=5.0).status_code == 200
        except Exception:
            return False

    def shutdown(self) -> None:
        self._shutdown_called = True
        shutdown_process_group(self.proc, timeout=120.0)
        self.proc = None
        if self._log_file is not None and not self._log_file.closed:
            self._log_file.close()
        self._log_file = None

    # ---------------------------------------------------------------- control RPC & hot reload
    def _rpc(self, method: str, *args: Any):
        r = self.http.post(
            f"{self.url}/update_weights_from_disk",
            headers=self._admin_headers,
            json={"model_path": encode_rpc(method, *args)},
        )
        body: dict[str, Any] = {}
        if r.content:
            try:
                parsed = r.json()
                body = parsed if isinstance(parsed, dict) else {"message": r.text}
            except ValueError:
                body = {"message": r.text}
        if r.status_code >= 400 or not body.get("success", False):
            msg = body.get("message") or body.get("detail") or r.text or f"HTTP {r.status_code}"
            raise RuntimeError(f"SGLang Diffusion {method} failed: {msg}")
        return parse_rpc_message(body.get("message"))

    def hot_reload(self, candidate_path: str) -> None:
        stage = self.assessment_phase
        args = (
            [os.path.abspath(candidate_path)]
            if stage in ("both", "all")
            else [os.path.abspath(candidate_path), stage]
        )
        with self._quiesce_for_control():
            secs = max_rpc_timing(self._rpc("kiln_hot_reload", *args))
            self._candidate_active = True
            self._baseline_graphs_dirty = True
        if secs is not None:
            print(f"[kiln] {self.tier.name}: hot reload {secs:.1f}s")

    def hot_reload_source(
        self, source: str, label: str = "candidate.py", stage: str | None = None
    ) -> None:
        eff_stage = stage if stage is not None else (
            None if self.assessment_phase in ("both", "all") else self.assessment_phase
        )
        args = [source, label] if eff_stage is None else [source, label, eff_stage]
        with self._quiesce_for_control():
            secs = max_rpc_timing(self._rpc("kiln_hot_reload_source", *args))
            self._candidate_active = True
            self._baseline_graphs_dirty = True
        if secs is not None:
            print(f"[kiln] {self.tier.name}: hot reload (inline) {secs:.1f}s")

    def teardown_candidate(self) -> None:
        with self._quiesce_for_control():
            self._rpc("kiln_teardown")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def teardown_candidate_lazy(self) -> None:
        if (
            "teardown_candidate" in self.__dict__
            or type(self).teardown_candidate is not SGLangDiffusionServerEngine.teardown_candidate
        ):
            self.teardown_candidate()
            return
        with self._quiesce_for_control():
            res = self._rpc("kiln_teardown_lazy")
            self._candidate_active = False
            self._baseline_graphs_dirty = not all_sglang_baseline_valid(res)

    def ensure_baseline(self) -> None:
        if not self._baseline_graphs_dirty and not self._candidate_active:
            return
        with self._quiesce_for_control():
            self._rpc("kiln_ensure_baseline")
            self._candidate_active = False
            self._baseline_graphs_dirty = False

    def needs_baseline_rebuild(self) -> bool:
        return bool(self._baseline_graphs_dirty)

    # ---------------------------------------------------------------- media replay & measurement
    def _endpoint_for_request(self, req: MediaRequest) -> str:
        if self._explicit_endpoint:
            return self._explicit_endpoint
        if (req.task or "").strip().lower() in _IMAGE_TASKS:
            return "/v1/images/generations"
        return "/v1/videos"

    def _replay_one(
        self,
        req: MediaRequest,
        *,
        step_override: int | None = None,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_steps = (
            int(step_override)
            if step_override is not None
            else self.tier.num_inference_steps_override
        )
        eff_req = req
        if self.tier.num_frames_override is not None and req.duration_s is not None and req.fps > 0:
            eff_req = dataclasses.replace(
                req, duration_s=float(self.tier.num_frames_override) / float(req.fps)
            )
        ep = self._endpoint_for_request(eff_req)
        with self._track_inflight():
            res = replay_media_request(
                self.http,
                self.url,
                eff_req,
                model=self.served_name,
                endpoint=ep,
                timeout_s=self.tier.timeout_s,
                step_override=eff_steps,
                resolution_override=self.tier.resolution_override,
                frames_override=self.tier.num_frames_override,
                skip_vae_decode=self.tier.skip_vae_decode,
                extra_payload=extra_payload,
                endpoint_style=self._endpoint_style,
            )
        if int(res.get("status_code", 0)) >= 400:
            detail = ""
            jbody = res.get("json")
            if isinstance(jbody, Mapping):
                detail = str(jbody.get("detail") or jbody.get("error") or jbody.get("message") or "")
            raise RuntimeError(
                f"SGLang Diffusion request to {ep} failed (HTTP {res['status_code']}): {detail}".rstrip(": ")
            )
        return res

    def _kernel_report(self, requests: Sequence[MediaRequest]) -> tuple[str | None, dict | None]:
        if not self._trace_dir or not requests:
            return None, None
        probe_req = requests[0]
        # Primary path: HTTP /start_profile -> single replay -> /stop_profile
        try:
            r = self.http.post(
                f"{self.url}/start_profile",
                headers=self._admin_headers,
                json={"output_dir": self._trace_dir},
            )
            r.raise_for_status()
            try:
                self._replay_one(probe_req)
            finally:
                self.http.post(
                    f"{self.url}/stop_profile",
                    headers=self._admin_headers,
                ).raise_for_status()
            payload = build_trace_payload(self._trace_dir)
            if payload[0] is not None or payload[1] is not None:
                return payload
        except Exception:
            pass

        # Fallback path: worker-side torch.profiler RPC
        try:
            self._rpc("kiln_omni_profile_start", self._trace_dir)
            try:
                self._replay_one(probe_req)
            finally:
                self._rpc("kiln_omni_profile_stop")
            return build_trace_payload(self._trace_dir)
        except Exception:
            return None, None

    def measure(
        self,
        requests: Sequence[MediaRequest] | Sequence[Any],
        repeats: int,
        trace: bool,
        *,
        skip_warmup: bool = False,
    ) -> MeasureResult:
        """Measure Diffusion/Omni media requests against the SGLang Diffusion HTTP server."""
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()

        media_reqs = [r for r in requests if isinstance(r, MediaRequest)]
        if not media_reqs:
            media_reqs = [MediaRequest()]
        resolved_reqs = [_resolved_media_request(r, self.tier) for r in media_reqs]

        if not skip_warmup and self._warmup_runs > 0 and repeats > 0:
            for _ in range(self._warmup_runs):
                self._replay_one(media_reqs[0])

        runs_latency_s: list[float] = []
        repeat_rps: list[float] = []
        per_req_latencies: list[float] = []
        denoise_steps_samples: list[float] = []
        stage_samples: dict[str, list[float]] = defaultdict(list)
        bucket_samples: dict[str, list[float]] = defaultdict(list)

        total_frames = 0
        total_media_dur_s = 0.0

        def _run_batch() -> tuple[float, list[tuple[MediaRequest, dict[str, Any]]]]:
            t_batch = time.perf_counter()
            if self._max_concurrency > 1 and len(media_reqs) > 1:
                workers = min(self._max_concurrency, len(media_reqs))
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    outs = list(pool.map(self._replay_one, media_reqs))
                paired = list(zip(resolved_reqs, outs))
            else:
                paired = [(res_r, self._replay_one(raw_r)) for raw_r, res_r in zip(media_reqs, resolved_reqs)]
            wall_s = max(time.perf_counter() - t_batch, 1e-9)
            return wall_s, paired

        for _ in range(max(0, int(repeats))):
            wall_s, paired = _run_batch()
            rep_lats: list[float] = []
            for res_r, out in paired:
                lat = max(float(out["latency_s"]), 1e-9)
                rep_lats.append(lat)
                per_req_latencies.append(lat)
                lbl = media_request_bucket_label(res_r)
                bucket_samples[lbl].append(lat)

                dsm = out.get("denoise_step_ms")
                if isinstance(dsm, (int, float)) and math.isfinite(dsm) and dsm > 0:
                    denoise_steps_samples.append(float(dsm))
                for sk, sv in (out.get("stage_ms") or {}).items():
                    if isinstance(sv, (int, float)) and math.isfinite(sv) and sv >= 0:
                        stage_samples[str(sk)].append(float(sv))

                total_frames += max(0, int(res_r.num_frames))
                total_media_dur_s += _media_duration_s(res_r)

            runs_latency_s.append(sum(rep_lats) / len(rep_lats))
            repeat_rps.append(float(len(paired)) / wall_s)

        e2e_latency_s = (sum(runs_latency_s) / len(runs_latency_s)) if runs_latency_s else 0.0
        denoise_step_ms = (
            (sum(denoise_steps_samples) / len(denoise_steps_samples))
            if denoise_steps_samples
            else 0.0
        )
        throughput_rps = (sum(repeat_rps) / len(repeat_rps)) if repeat_rps else 0.0
        total_lat_s = sum(per_req_latencies)
        gen_fps = (float(total_frames) / total_lat_s) if (total_lat_s > 0 and total_frames > 0) else 0.0
        rtf = (total_lat_s / total_media_dur_s) if (total_lat_s > 0 and total_media_dur_s > 0) else 0.0
        stage_ms = {
            k: sum(vals) / len(vals)
            for k, vals in stage_samples.items()
            if vals
        }

        bucket_latencies: dict[str, float] = {
            lbl: sum(vals) / len(vals)
            for lbl, vals in bucket_samples.items()
            if vals
        }
        if not bucket_latencies and (e2e_latency_s > 0 or denoise_step_ms > 0):
            bucket_latencies = bucket_latencies_for_media(resolved_reqs, e2e_latency_s, denoise_step_ms)
        elif denoise_step_ms > 0:
            bucket_latencies["denoise_step_ms"] = denoise_step_ms

        report, trace_analysis = self._kernel_report(media_reqs) if trace else (None, None)
        extra: dict[str, Any] = {}
        if bucket_latencies:
            extra["bucket_latencies"] = bucket_latencies
        if stage_ms:
            extra["stage_ms"] = dict(stage_ms)

        return MeasureResult(
            decode_tps=0.0,
            prefill_tps=0.0,
            ttft_s=0.0,
            kernel_report=report,
            trace_analysis=trace_analysis,
            extra=extra,
            e2e_latency_s=e2e_latency_s,
            denoise_step_ms=denoise_step_ms,
            throughput_rps=throughput_rps,
            fps=gen_fps,
            rtf=rtf,
            runs_latency_s=runs_latency_s,
            stage_ms=stage_ms,
        )

    def measure_more(
        self,
        requests: Sequence[MediaRequest] | Sequence[Any],
        repeats: int,
        trace: bool,
    ) -> MeasureResult:
        """Run extra diffusion repeats and/or trace on an already-warmed server."""
        return self.measure(requests, repeats, trace, skip_warmup=True)

    # ---------------------------------------------------------------- probe & snapshots
    def diffusion_probe(
        self,
        requests: Sequence[MediaRequest],
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic seeded Diffusion/Omni correctness probe (worker RPC + HTTP fallback)."""
        if not self._candidate_active and self._baseline_graphs_dirty:
            self.ensure_baseline()
        req0 = next((r for r in requests if isinstance(r, MediaRequest)), None) or MediaRequest()
        seeded_req = dataclasses.replace(req0, seed=int(seed))
        resolved = _resolved_media_request(seeded_req, self.tier, steps_override=steps)
        eff_steps = resolved.num_inference_steps

        payload = build_media_payload(
            seeded_req,
            model=self.served_name,
            step_override=eff_steps,
            resolution_override=self.tier.resolution_override,
            frames_override=self.tier.num_frames_override,
            skip_vae_decode=self.tier.skip_vae_decode,
            endpoint_style=self._endpoint_style or "openai_videos",
        )
        controls: dict[str, Any] = {
            "task": resolved.task,
            "seed": int(seed),
            "width": int(resolved.width),
            "height": int(resolved.height),
            "num_frames": int(resolved.num_frames),
            "fps": int(resolved.fps),
        }
        if eff_steps is not None:
            controls["steps"] = int(eff_steps)

        out: dict[str, Any] = {"controls": dict(controls)}

        # 1. Try worker-side RPC probe first (gives direct access to pre-VAE latents).
        rpc_supported = False
        try:
            raw_rpc = self._rpc("kiln_omni_probe", json.dumps(payload), int(seed), eff_steps)
            rpc_dict = _unwrap_probe_rpc(raw_rpc)
            if isinstance(rpc_dict, Mapping) and rpc_dict.get("supported"):
                rpc_supported = True
                if isinstance(rpc_dict.get("controls"), Mapping):
                    out["controls"].update(dict(rpc_dict["controls"]))
                    out["controls"]["seed"] = int(seed)
                for key in ("latents", "video_frames", "audio"):
                    if rpc_dict.get(key) is not None:
                        out[key] = deserialize_probe_value(rpc_dict[key])
                if isinstance(rpc_dict.get("media_contract"), Mapping):
                    mc = rpc_dict["media_contract"]
                    out["media_contract"] = MediaContract(
                        width=int(mc.get("width", resolved.width)),
                        height=int(mc.get("height", resolved.height)),
                        fps=float(mc.get("fps", resolved.fps)),
                        frames=int(mc.get("frames", resolved.num_frames)),
                        audio_sample_rate=mc.get("audio_sample_rate"),
                        audio_channels=mc.get("audio_channels"),
                    )
                if isinstance(rpc_dict.get("stage_ms"), Mapping):
                    out["stage_ms"] = dict(rpc_dict["stage_ms"])
        except Exception:
            rpc_supported = False

        # 2. Run HTTP replay if RPC probe was unsupported or omitted decoded media/latents.
        need_http = (
            not rpc_supported
            or (out.get("latents") is None and out.get("video_frames") is None and out.get("audio") is None)
            or (not self.tier.skip_vae_decode and out.get("video_frames") is None)
        )
        if need_http:
            resp = self._replay_one(seeded_req, step_override=eff_steps, extra_payload={"seed": int(seed)})
            if isinstance(resp.get("controls"), Mapping):
                out["controls"].update(dict(resp["controls"]))
                out["controls"]["seed"] = int(seed)
            if out.get("latents") is None and resp.get("latents") is not None:
                out["latents"] = deserialize_probe_value(resp["latents"])
            jbody = resp.get("json")
            if isinstance(jbody, Mapping):
                if out.get("video_frames") is None and jbody.get("video_frames") is not None:
                    out["video_frames"] = deserialize_probe_value(jbody["video_frames"])
                if out.get("audio") is None and jbody.get("audio") is not None:
                    out["audio"] = deserialize_probe_value(jbody["audio"])
                if "media_contract" not in out and isinstance(jbody.get("media_contract"), Mapping):
                    mc = jbody["media_contract"]
                    out["media_contract"] = MediaContract(
                        width=int(mc.get("width", resolved.width)),
                        height=int(mc.get("height", resolved.height)),
                        fps=float(mc.get("fps", resolved.fps)),
                        frames=int(mc.get("frames", resolved.num_frames)),
                        audio_sample_rate=mc.get("audio_sample_rate"),
                        audio_channels=mc.get("audio_channels"),
                    )
            if resp.get("stage_ms") and "stage_ms" not in out:
                out["stage_ms"] = dict(resp["stage_ms"])
            if resp.get("media_bytes") is not None:
                out["media_bytes"] = resp["media_bytes"]

        if "media_contract" not in out:
            out["media_contract"] = MediaContract(
                width=int(resolved.width),
                height=int(resolved.height),
                fps=float(resolved.fps),
                frames=int(resolved.num_frames),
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
        buckets = [int(b) for b in (m_buckets if m_buckets else DIFFUSION_SEQ_BUCKETS)]
        self._rpc("kiln_enable_snapshot_capture", os.path.abspath(snapshot_dir), buckets)
        try:
            probe_req = MediaRequest(
                task="fl2va",
                prompt="snapshot capture probe",
                width=256,
                height=256,
                num_frames=5,
                fps=8,
                num_inference_steps=1,
                seed=42,
            )
            self._replay_one(probe_req, step_override=1)
        finally:
            res = self._rpc("kiln_finish_snapshot_capture")
        return unwrap_sglang_snapshot_manifest(res)

    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        raise NotImplementedError(f"{type(self).__name__} is a diffusion engine; use diffusion_probe()")


class SGLangDiffusionOfflineEngine(SGLangDiffusionServerEngine):
    """Thin offline/local adapter for `sglang_diffusion_offline` / `sglang_diffusion` configs.

    Allocates an ephemeral local port when `tier.port` is unset and drives the same validated
    SGLang Diffusion hot-reload hook and media replay contracts.
    """

    def __init__(self, cfg: EngineConfig, tier: TierConfig):
        super().__init__(cfg, tier)
        if tier.port is None:
            self.port = _pick_ephemeral_port(30000)
            self.url = f"http://127.0.0.1:{self.port}"


__all__ = [
    "EXPLICIT_BOOL_FLAGS",
    "SGLangDiffusionOfflineEngine",
    "SGLangDiffusionServerEngine",
    "_sglang_diffusion_cli_args",
    "check_ffmpeg_tools",
    "validate_sglang_diffusion_args",
]
