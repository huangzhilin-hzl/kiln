"""Shared HTTP media replay client for Diffusion/Omni server backends (vLLM-Omni & SGLang Diffusion)."""
from __future__ import annotations

import base64
import io
import json
import math
import mimetypes
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kiln.bench.traffic import MediaRequest

_BINARY_MEDIA_PREFIXES = ("video/", "image/", "audio/")
_B64_MEDIA_KEYS = ("b64_json", "video_b64", "image_b64", "audio_b64", "media_b64", "b64_mp4", "b64_png")
_PATH_MEDIA_KEYS = ("file_path", "media_path", "video_path", "output_path", "image_path", "audio_path")

# Top-level scalar form fields accepted by vLLM-Omni `_parse_video_form`
# (`vllm_omni/entrypoints/openai/video/generation/helpers.py`).
_VLLM_OMNI_TOP_LEVEL_FORM_FIELDS: frozenset[str] = frozenset(
    {
        "prompt",
        "model",
        "seconds",
        "size",
        "user",
        "width",
        "height",
        "num_frames",
        "fps",
        "aspect_ratio",
        "short_edge",
        "num_outputs_per_prompt",
        "start_time_seconds",
        "quality",
        "num_inference_steps",
        "guidance_scale",
        "guidance_scale_2",
        "boundary_ratio",
        "flow_shift",
        "true_cfg_scale",
        "seed",
        "generate_sound",
        "sound_duration",
        "negative_prompt",
        "enable_frame_interpolation",
        "frame_interpolation_exp",
        "frame_interpolation_scale",
        "frame_interpolation_model_path",
        "return_stage_metrics",
        "control_type",
    }
)
_VLLM_OMNI_JSON_FORM_FIELDS: frozenset[str] = frozenset(
    {
        "lora",
        "image_reference",
        "video_reference",
        "audio_reference",
        "timeline_guides",
    }
)
_MINIMAX_H3_SUPPORTED_ASPECT_RATIOS: tuple[tuple[str, float], ...] = (
    ("21:9", 21.0 / 9.0),
    ("16:9", 16.0 / 9.0),
    ("4:3", 4.0 / 3.0),
    ("1:1", 1.0),
    ("3:4", 3.0 / 4.0),
    ("9:16", 9.0 / 16.0),
)
_URL_PREFIXES: tuple[str, ...] = ("http://", "https://", "data:")


def _infer_endpoint_style(endpoint: str) -> str:
    ep = (endpoint or "").strip().lower().rstrip("/")
    if "/images/" in ep or ep.endswith("/images"):
        return "openai_images"
    if "/chat/completions" in ep:
        return "openai_chat"
    if ep.endswith("/generate"):
        return "sglang_generate"
    return "openai_videos"


def build_media_payload(
    req: MediaRequest,
    *,
    model: str,
    step_override: int | None = None,
    resolution_override: Sequence[int] | None = None,
    frames_override: int | None = None,
    skip_vae_decode: bool = False,
    endpoint_style: str = "openai_videos",
    extra_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON request payload for Diffusion/Omni HTTP endpoints from a `MediaRequest`."""
    if resolution_override is not None:
        if len(resolution_override) != 2:
            raise ValueError("resolution_override must contain [width, height]")
        width, height = int(resolution_override[0]), int(resolution_override[1])
    else:
        width, height = int(req.width), int(req.height)

    num_frames = int(frames_override) if frames_override is not None else int(req.num_frames)
    steps = int(step_override) if step_override is not None else req.num_inference_steps
    fps = int(req.fps)

    style = (endpoint_style or "openai_videos").strip().lower()
    if style == "openai_chat":
        content: Any
        parts: list[dict[str, Any]] = []
        if req.prompt:
            parts.append({"type": "text", "text": req.prompt})
        for img in req.ref_images:
            parts.append({"type": "image_url", "image_url": {"url": img}})
        if req.first_frame_path:
            parts.append({"type": "image_url", "image_url": {"url": req.first_frame_path}})
        if req.ref_video:
            parts.append({"type": "video_url", "video_url": {"url": req.ref_video}})
        if req.ref_audio:
            parts.append({"type": "audio_url", "audio_url": {"url": req.ref_audio}})
        content = parts if len(parts) > 1 or (parts and parts[0].get("type") != "text") else req.prompt
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
        }
    elif style == "openai_images":
        payload = {
            "model": model,
            "prompt": req.prompt,
            "size": f"{width}x{height}",
            "width": width,
            "height": height,
            "response_format": "b64_json",
        }
    elif style in ("sglang_generate", "raw"):
        payload = {
            "model": model,
            "prompt": req.prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
        }
    else:
        # Default: OpenAI `/v1/videos` style (shared by vLLM-Omni & SGLang Diffusion)
        payload = {
            "model": model,
            "prompt": req.prompt,
            "size": f"{width}x{height}",
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
        }

    if req.task:
        payload["task"] = req.task
    if req.negative_prompt:
        payload["negative_prompt"] = req.negative_prompt
    if req.duration_s is not None:
        payload["duration_s"] = float(req.duration_s)
        if style == "openai_videos":
            payload["seconds"] = float(req.duration_s)
    if steps is not None:
        payload["num_inference_steps"] = int(steps)
    if req.guidance_scale is not None:
        payload["guidance_scale"] = float(req.guidance_scale)
    if req.seed is not None:
        payload["seed"] = int(req.seed)
    if req.first_frame_path is not None and style != "openai_chat":
        payload["first_frame_path"] = req.first_frame_path
    if req.last_frame_path is not None:
        payload["last_frame_path"] = req.last_frame_path
    if req.ref_images and style != "openai_chat":
        payload["ref_images"] = list(req.ref_images)
    if req.ref_video is not None and style != "openai_chat":
        payload["ref_video"] = req.ref_video
    if req.ref_audio is not None and style != "openai_chat":
        payload["ref_audio"] = req.ref_audio
    if skip_vae_decode:
        payload["skip_vae_decode"] = True
        payload["output_type"] = "latent"

    if req.extra:
        for k, v in req.extra.items():
            if v is not None and k not in payload:
                payload[k] = v
    if extra_payload:
        for k, v in extra_payload.items():
            if v is not None:
                payload[k] = v
    return payload


def _resolve_request_format(endpoint: str, request_format: str | None) -> str:
    """Resolve whether to submit as JSON or multipart/form-data."""
    if request_format is not None:
        norm = str(request_format).strip().lower()
        if norm in ("multipart", "form", "multipart/form-data"):
            return "multipart"
        if norm == "json":
            return "json"
        if norm and norm != "auto":
            raise ValueError(f"Unsupported request_format {request_format!r}; expected 'json', 'multipart', or 'auto'")
    ep = (endpoint or "").strip().lower().rstrip("/")
    if ep.endswith("/v1/videos/sync"):
        return "multipart"
    return "json"


def _format_positive_int_seconds(val: Any) -> str | None:
    """Format `seconds` for vLLM-Omni `SecondStr` (`^[1-9]\\d*$`); returns None for non-integers."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
    else:
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
    if not math.isfinite(f) or f < 1.0:
        return None
    rounded = int(round(f))
    if rounded >= 1 and abs(f - float(rounded)) <= 1e-6:
        return str(rounded)
    return None


def _infer_minimax_aspect_ratio(width: int, height: int) -> str | None:
    """Infer the closest MiniMax-H3 named aspect_ratio for a positive canvas."""
    if width <= 0 or height <= 0:
        return None
    target = float(width) / float(height)
    best_name, _ = min(
        _MINIMAX_H3_SUPPORTED_ASPECT_RATIOS,
        key=lambda item: abs(item[1] - target),
    )
    return best_name


def _format_form_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _read_local_upload(path_or_tuple: Any) -> tuple[str, bytes, str] | None:
    """Load a local file path (or pass through a `(filename, bytes, mime)` tuple) for multipart upload."""
    if isinstance(path_or_tuple, tuple) and len(path_or_tuple) == 3:
        fname, data, mime = path_or_tuple
        if isinstance(data, (bytes, bytearray, memoryview)):
            return (str(fname), bytes(data), str(mime or "application/octet-stream"))
        return None
    if not isinstance(path_or_tuple, (str, Path)):
        return None
    raw = str(path_or_tuple).strip()
    if not raw or raw.lower().startswith(_URL_PREFIXES):
        return None
    p = Path(raw)
    if not p.is_file():
        return None
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return (p.name, p.read_bytes(), mime)


def _is_url_ref(val: Any) -> bool:
    return isinstance(val, str) and val.strip().lower().startswith(_URL_PREFIXES)


def _merge_extra_params_into(dst: dict[str, Any], raw: Any) -> None:
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if v is not None:
                dst[str(k)] = v
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return
        if isinstance(parsed, Mapping):
            for k, v in parsed.items():
                if v is not None:
                    dst[str(k)] = v


def build_media_multipart(
    req: MediaRequest,
    *,
    model: str,
    step_override: int | None = None,
    resolution_override: Sequence[int] | None = None,
    frames_override: int | None = None,
    skip_vae_decode: bool = False,
    extra_payload: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], list[tuple[str, tuple[str, bytes, str]]]]:
    """Build vLLM-Omni `_parse_video_form` multipart fields and file uploads from a `MediaRequest`.

    Matches `vllm_omni/entrypoints/openai/protocol/videos.py` and MiniMax-H3 rules:
    - `seconds` is emitted ONLY when it is a positive integer matching `^[1-9]\\d*$`.
    - Fractional or exact `duration`, `task`, `audio_flow_shift`, and model-specific options
      are JSON-encoded inside the `extra_params` form field.
    - `flow_shift` and `aspect_ratio` are emitted as top-level form fields.
    - Local reference files (`input_reference`, `first_frame_path`, `last_frame_path`,
      `ref_images`, `ref_video`, `ref_audio`) are attached as multipart file uploads.
    """
    if resolution_override is not None:
        if len(resolution_override) != 2:
            raise ValueError("resolution_override must contain [width, height]")
        width, height = int(resolution_override[0]), int(resolution_override[1])
    else:
        width, height = int(req.width), int(req.height)

    num_frames = int(frames_override) if frames_override is not None else int(req.num_frames)
    steps = int(step_override) if step_override is not None else req.num_inference_steps
    fps = int(req.fps)

    eff_duration_s: float | None = None
    if frames_override is not None:
        if req.duration_s is not None and fps > 0:
            eff_duration_s = float(num_frames) / float(fps)
    elif req.duration_s is not None:
        eff_duration_s = float(req.duration_s)

    merged_extra: dict[str, Any] = {}
    extra_params: dict[str, Any] = {}
    if req.extra:
        for k, v in req.extra.items():
            if v is None:
                continue
            if k == "extra_params":
                _merge_extra_params_into(extra_params, v)
            else:
                merged_extra[str(k)] = v
    if extra_payload:
        for k, v in extra_payload.items():
            if v is None:
                continue
            if k == "extra_params":
                _merge_extra_params_into(extra_params, v)
            else:
                merged_extra[str(k)] = v

    form_fields: dict[str, str] = {"prompt": str(req.prompt)}
    if model:
        form_fields["model"] = str(model)
    if width > 0 and height > 0:
        form_fields["size"] = f"{width}x{height}"
        form_fields["width"] = str(width)
        form_fields["height"] = str(height)
    if num_frames > 0:
        form_fields["num_frames"] = str(num_frames)
    if fps > 0:
        form_fields["fps"] = str(fps)
    if req.negative_prompt:
        form_fields["negative_prompt"] = str(req.negative_prompt)
    if steps is not None:
        form_fields["num_inference_steps"] = str(int(steps))
    if req.guidance_scale is not None:
        form_fields["guidance_scale"] = str(float(req.guidance_scale))
    if req.seed is not None:
        form_fields["seed"] = str(int(req.seed))

    # Resolve task -> goes inside `extra_params.task` (not a top-level form field in `_parse_video_form`).
    eff_task: str | None = None
    if "task" in merged_extra and merged_extra["task"]:
        eff_task = str(merged_extra["task"])
    elif "task" in extra_params and extra_params["task"]:
        eff_task = str(extra_params["task"])
    elif req.task:
        eff_task = str(req.task)
    if eff_task:
        extra_params["task"] = eff_task

    # Resolve duration & integer-only `seconds` (`^[1-9]\d*$`).
    raw_seconds = merged_extra.get("seconds")
    raw_duration: Any = None
    for cand in (
        merged_extra.get("duration"),
        merged_extra.get("duration_s"),
        extra_params.get("duration"),
        eff_duration_s,
    ):
        if cand is not None:
            raw_duration = cand
            break

    if raw_duration is not None:
        dur_f = _coerce_finite_float(raw_duration)
        if dur_f is not None and dur_f > 0.0:
            extra_params["duration"] = dur_f
            sec_str = _format_positive_int_seconds(raw_seconds if raw_seconds is not None else dur_f)
            if sec_str is not None:
                form_fields["seconds"] = sec_str
    elif raw_seconds is not None:
        sec_str = _format_positive_int_seconds(raw_seconds)
        if sec_str is not None:
            form_fields["seconds"] = sec_str
        else:
            dur_f = _coerce_finite_float(raw_seconds)
            if dur_f is not None and dur_f > 0.0:
                extra_params["duration"] = dur_f

    if skip_vae_decode:
        extra_params.setdefault("skip_vae_decode", True)
        extra_params.setdefault("output_type", "latent")

    # Collect local reference uploads and remote URL references.
    upload_files: list[tuple[str, tuple[str, bytes, str]]] = []
    local_uploads: list[tuple[str, tuple[str, bytes, str]]] = []
    image_urls: list[dict[str, str]] = []
    video_urls: list[dict[str, str]] = []
    audio_urls: list[dict[str, str]] = []

    explicit_input_ref = merged_extra.get("input_reference")
    if explicit_input_ref is not None:
        up = _read_local_upload(explicit_input_ref)
        if up is not None:
            local_uploads.append(("input_reference", up))
        elif _is_url_ref(explicit_input_ref):
            image_urls.append({"image_url": str(explicit_input_ref).strip()})

    for ref_src, path_val in (
        ("first_frame", req.first_frame_path),
        ("last_frame", req.last_frame_path),
    ):
        if path_val is None:
            continue
        up = _read_local_upload(path_val)
        if up is not None:
            local_uploads.append((ref_src, up))
        elif _is_url_ref(path_val):
            image_urls.append({"image_url": str(path_val).strip()})

    for img_ref in req.ref_images:
        up = _read_local_upload(img_ref)
        if up is not None:
            local_uploads.append(("ref_image", up))
        elif _is_url_ref(img_ref):
            image_urls.append({"image_url": str(img_ref).strip()})

    if req.ref_video is not None:
        up = _read_local_upload(req.ref_video)
        if up is not None:
            local_uploads.append(("ref_video", up))
        elif _is_url_ref(req.ref_video):
            video_urls.append({"video_url": str(req.ref_video).strip()})

    if req.ref_audio is not None:
        up = _read_local_upload(req.ref_audio)
        if up is not None:
            local_uploads.append(("ref_audio", up))
        elif _is_url_ref(req.ref_audio):
            audio_urls.append({"audio_url": str(req.ref_audio).strip()})

    task_low = (eff_task or "").strip().lower()
    if len(local_uploads) == 1 and (
        local_uploads[0][0] in ("input_reference", "first_frame")
        or (local_uploads[0][0] == "ref_image" and task_low != "ref2va")
    ):
        upload_files.append(("input_reference", local_uploads[0][1]))
    elif local_uploads:
        for _, ftuple in local_uploads:
            upload_files.append(("input_references", ftuple))

    # Only emit JSON URL references if they do not conflict with `input_reference`/`input_references`.
    if not upload_files:
        if image_urls and "image_reference" not in merged_extra:
            form_fields["image_reference"] = json.dumps(
                image_urls[0] if len(image_urls) == 1 else image_urls,
                separators=(",", ":"),
            )
        if video_urls and "video_reference" not in merged_extra:
            form_fields["video_reference"] = json.dumps(
                video_urls[0] if len(video_urls) == 1 else video_urls,
                separators=(",", ":"),
            )
        if audio_urls and "audio_reference" not in merged_extra:
            form_fields["audio_reference"] = json.dumps(
                audio_urls[0] if len(audio_urls) == 1 else audio_urls,
                separators=(",", ":"),
            )

    # Route remaining extra keys: top-level `_parse_video_form` fields vs `extra_params`.
    _handled_keys = frozenset({"task", "duration", "duration_s", "seconds", "input_reference"})
    for k, v in merged_extra.items():
        if k in _handled_keys:
            continue
        if k in _VLLM_OMNI_TOP_LEVEL_FORM_FIELDS:
            form_fields[k] = _format_form_scalar(v)
        elif k in _VLLM_OMNI_JSON_FORM_FIELDS:
            form_fields[k] = v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
        else:
            extra_params[k] = v

    # Promote `aspect_ratio` & `flow_shift` from `extra_params` to top-level form fields if needed.
    if "aspect_ratio" not in form_fields and extra_params.get("aspect_ratio") is not None:
        form_fields["aspect_ratio"] = _format_form_scalar(extra_params.pop("aspect_ratio"))
    if "flow_shift" not in form_fields and extra_params.get("flow_shift") is not None:
        form_fields["flow_shift"] = _format_form_scalar(extra_params.pop("flow_shift"))

    # MiniMax-H3 `t2va` requires an explicit named `aspect_ratio` even when `width`/`height` are set.
    if "aspect_ratio" not in form_fields and task_low == "t2va" and not upload_files and not image_urls:
        inferred = _infer_minimax_aspect_ratio(width, height)
        if inferred is not None:
            form_fields["aspect_ratio"] = inferred

    if extra_params:
        form_fields["extra_params"] = json.dumps(extra_params, separators=(",", ":"))

    return form_fields, upload_files


def _get_header_ci(headers: Any, name: str) -> str:
    if not headers:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
    low = name.lower()
    items = headers.items() if hasattr(headers, "items") else ()
    for k, v in items:
        if str(k).lower() == low:
            return str(v)
    return ""


def _coerce_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _coerce_positive_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def _decode_b64_bytes(raw: Any) -> bytes | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.startswith("data:") and ";base64," in s:
        s = s.split(";base64,", 1)[1]
    try:
        return base64.b64decode(s, validate=False)
    except Exception:
        return None


def _parse_stage_durations_payload(parsed: Any, *, default_scale: float) -> dict[str, float]:
    """Normalize a stage-durations mapping or list of entries into milliseconds."""
    out: dict[str, float] = {}
    if isinstance(parsed, Mapping):
        for k, v in parsed.items():
            fv = _coerce_finite_float(v)
            if fv is not None and fv >= 0.0:
                out[str(k)] = fv * default_scale
        return out
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, Mapping):
                name = None
                for nk in ("stage", "name", "stage_name", "key", "id"):
                    raw_n = item.get(nk)
                    if isinstance(raw_n, str) and raw_n.strip():
                        name = raw_n.strip()
                        break
                if name is not None:
                    val: float | None = None
                    scale = default_scale
                    for mk in ("duration_ms", "elapsed_ms", "time_ms", "ms"):
                        if mk in item:
                            val = _coerce_finite_float(item.get(mk))
                            scale = 1.0
                            break
                    if val is None:
                        for sk in ("duration_s", "duration", "elapsed_s", "seconds", "time_s", "s", "value"):
                            if sk in item:
                                val = _coerce_finite_float(item.get(sk))
                                scale = default_scale
                                break
                    if val is not None and val >= 0.0:
                        out[name] = out.get(name, 0.0) + val * scale
                elif len(item) == 1:
                    k, v = next(iter(item.items()))
                    fv = _coerce_finite_float(v)
                    if fv is not None and fv >= 0.0:
                        out[str(k)] = out.get(str(k), 0.0) + fv * default_scale
            elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                fv = _coerce_finite_float(item[1])
                if fv is not None and fv >= 0.0:
                    out[item[0]] = out.get(item[0], 0.0) + fv * default_scale
    return out


def _extract_stage_ms(json_body: Mapping[str, Any] | None, headers: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    candidates: list[tuple[Any, float]] = []
    if isinstance(json_body, Mapping):
        for key in ("stage_ms", "stage_timings_ms", "timings_ms"):
            if json_body.get(key) is not None:
                candidates.append((json_body[key], 1.0))
        for key in ("stage_s", "stage_durations"):
            if json_body.get(key) is not None:
                candidates.append((json_body[key], 1000.0))
        for container_key in ("metrics", "usage", "metadata", "timings"):
            sub = json_body.get(container_key)
            if isinstance(sub, Mapping):
                for key in ("stage_ms", "stage_timings_ms", "timings_ms"):
                    if sub.get(key) is not None:
                        candidates.append((sub[key], 1.0))
                for key in ("stage_s", "stage_durations"):
                    if sub.get(key) is not None:
                        candidates.append((sub[key], 1000.0))

    hdr_stage = _get_header_ci(headers, "x-stage-ms")
    if hdr_stage:
        try:
            candidates.append((json.loads(hdr_stage), 1.0))
        except ValueError:
            pass

    hdr_stage_dur = _get_header_ci(headers, "x-stage-durations")
    if hdr_stage_dur:
        try:
            candidates.append((json.loads(hdr_stage_dur), 1000.0))
        except ValueError:
            pass

    for raw_payload, scale in candidates:
        parsed_map = _parse_stage_durations_payload(raw_payload, default_scale=scale)
        for k, v in parsed_map.items():
            out.setdefault(k, v)
    return out


def _extract_denoise_ms(stage_ms: Mapping[str, float]) -> float | None:
    """Find total denoise/diffuse stage milliseconds across canonical and vLLM-Omni profiler keys."""
    for exact in ("denoise", "diffuse"):
        if exact in stage_ms:
            return float(stage_ms[exact])
    for k, v in stage_ms.items():
        leaf = str(k).rsplit(".", 1)[-1].strip().lower()
        if leaf in ("denoise", "diffuse", "_denoise", "denoise_step"):
            return float(v)
    return None


def _extract_media_bytes_from_json(json_body: Mapping[str, Any]) -> bytes | None:
    search_dicts: list[Mapping[str, Any]] = [json_body]
    data = json_body.get("data")
    if isinstance(data, list) and data and isinstance(data[0], Mapping):
        search_dicts.append(data[0])
    for sub_key in ("output", "result", "media"):
        sub = json_body.get(sub_key)
        if isinstance(sub, Mapping):
            search_dicts.append(sub)

    for obj in search_dicts:
        for k in _B64_MEDIA_KEYS:
            if k in obj:
                decoded = _decode_b64_bytes(obj.get(k))
                if decoded is not None:
                    return decoded
    for obj in search_dicts:
        for k in _PATH_MEDIA_KEYS:
            raw_path = obj.get(k)
            if isinstance(raw_path, str) and raw_path.strip():
                p = Path(raw_path)
                if p.is_file():
                    try:
                        return p.read_bytes()
                    except OSError:
                        pass
    return None


def _decode_latent_entry(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, Mapping):
        if "npy_b64" in val:
            raw = _decode_b64_bytes(val["npy_b64"])
            if raw is not None:
                try:
                    return np.load(io.BytesIO(raw), allow_pickle=False)
                except Exception:
                    return val
        if "data" in val and "shape" in val:
            try:
                dtype = np.dtype(val.get("dtype", "float32"))
                arr = np.asarray(val["data"], dtype=dtype)
                return arr.reshape(tuple(int(d) for d in val["shape"]))
            except Exception:
                return val
    if isinstance(val, list):
        try:
            return np.asarray(val, dtype=np.float32)
        except Exception:
            return val
    return val


def _extract_latents_from_json(json_body: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = json_body.get("latents")
    if raw is None:
        data = json_body.get("data")
        if isinstance(data, list) and data and isinstance(data[0], Mapping):
            raw = data[0].get("latents")
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        if "npy_b64" in raw or ("data" in raw and "shape" in raw):
            return {"latent": _decode_latent_entry(raw)}
        return {str(k): _decode_latent_entry(v) for k, v in raw.items()}
    return {"latent": _decode_latent_entry(raw)}


def _extract_scalar_field(
    json_body: Mapping[str, Any] | None,
    keys: tuple[str, ...],
) -> Any:
    if not isinstance(json_body, Mapping):
        return None
    for k in keys:
        if k in json_body and json_body[k] is not None:
            return json_body[k]
    for container_key in ("metrics", "usage", "metadata", "timings", "controls"):
        sub = json_body.get(container_key)
        if isinstance(sub, Mapping):
            for k in keys:
                if k in sub and sub[k] is not None:
                    return sub[k]
    return None


def replay_media_request(
    http: Any,
    url: str,
    req: MediaRequest,
    *,
    model: str,
    endpoint: str = "/v1/videos",
    timeout_s: float | None = None,
    step_override: int | None = None,
    resolution_override: Sequence[int] | None = None,
    frames_override: int | None = None,
    skip_vae_decode: bool = False,
    extra_payload: Mapping[str, Any] | None = None,
    endpoint_style: str | None = None,
    request_format: str | None = None,
) -> dict[str, Any]:
    """Send one Diffusion/Omni media request via `http.post(...)` and normalize response telemetry.

    Supports JSON (`request_format="json"`) and `multipart/form-data` (`request_format="multipart"`,
    auto-enabled for `/v1/videos/sync`) submissions, and handles both JSON responses (containing
    base64 media, local file paths, `stage_ms`, `stage_durations`, `denoise_step_ms`, `latents`,
    `controls`) and raw binary media responses (`video/*`, `image/*`, `audio/*`,
    `application/octet-stream`) with `X-Stage-Durations`, `X-Inference-Time-S`, `X-Peak-Memory-MB`,
    and legacy `X-Stage-Ms` headers.
    """
    style = endpoint_style or _infer_endpoint_style(endpoint)
    req_fmt = _resolve_request_format(endpoint, request_format)

    clean_url = url.rstrip("/")
    clean_ep = endpoint.lstrip("/")
    target_url = f"{clean_url}/{clean_ep}" if clean_ep else clean_url

    if resolution_override is not None:
        if len(resolution_override) != 2:
            raise ValueError("resolution_override must contain [width, height]")
        eff_width, eff_height = int(resolution_override[0]), int(resolution_override[1])
    else:
        eff_width, eff_height = int(req.width), int(req.height)
    eff_num_frames = int(frames_override) if frames_override is not None else int(req.num_frames)
    eff_steps = int(step_override) if step_override is not None else req.num_inference_steps
    eff_fps = int(req.fps)

    post_kwargs: dict[str, Any] = {}
    if req_fmt == "multipart":
        form_fields, upload_files = build_media_multipart(
            req,
            model=model,
            step_override=step_override,
            resolution_override=resolution_override,
            frames_override=frames_override,
            skip_vae_decode=skip_vae_decode,
            extra_payload=extra_payload,
        )
        # Emit all fields via `files` tuples so httpx always encodes `multipart/form-data`
        # even when no reference file is attached.
        multipart_items: list[tuple[str, Any]] = [(k, (None, v)) for k, v in form_fields.items()]
        multipart_items.extend(upload_files)
        post_kwargs["files"] = multipart_items
        payload_steps = _coerce_positive_int(form_fields.get("num_inference_steps"))
    else:
        payload = build_media_payload(
            req,
            model=model,
            step_override=step_override,
            resolution_override=resolution_override,
            frames_override=frames_override,
            skip_vae_decode=skip_vae_decode,
            endpoint_style=style,
            extra_payload=extra_payload,
        )
        post_kwargs["json"] = payload
        payload_steps = _coerce_positive_int(payload.get("num_inference_steps"))

    if timeout_s is not None:
        post_kwargs["timeout"] = float(timeout_s)

    t0 = time.perf_counter()
    resp = http.post(target_url, **post_kwargs)
    latency_s = time.perf_counter() - t0

    status_code = int(getattr(resp, "status_code", 0))
    headers = getattr(resp, "headers", {}) or {}
    content_type = _get_header_ci(headers, "content-type").lower().split(";", 1)[0].strip()

    json_body: dict[str, Any] | None = None
    media_bytes: bytes | None = None

    is_binary_ct = content_type.startswith(_BINARY_MEDIA_PREFIXES) or content_type == "application/octet-stream"
    if is_binary_ct:
        raw_content = getattr(resp, "content", None)
        if raw_content:
            media_bytes = bytes(raw_content)
    else:
        parsed_json: Any = None
        if "json" in content_type or not content_type:
            try:
                parsed_json = resp.json()
            except Exception:
                parsed_json = None
        if isinstance(parsed_json, dict):
            json_body = parsed_json
            media_bytes = _extract_media_bytes_from_json(json_body)
        else:
            raw_content = getattr(resp, "content", None)
            if raw_content:
                media_bytes = bytes(raw_content)

    stage_ms = _extract_stage_ms(json_body, headers)

    inference_time_s = _coerce_finite_float(_get_header_ci(headers, "x-inference-time-s"))
    if inference_time_s is None:
        inference_time_s = _coerce_finite_float(
            _extract_scalar_field(json_body, ("inference_time_s",))
        )

    peak_memory_mb = _coerce_finite_float(_get_header_ci(headers, "x-peak-memory-mb"))
    if peak_memory_mb is None:
        peak_memory_mb = _coerce_finite_float(
            _extract_scalar_field(json_body, ("peak_memory_mb",))
        )

    num_steps = _coerce_positive_int(
        _extract_scalar_field(json_body, ("num_steps", "num_inference_steps", "steps"))
    )
    if num_steps is None:
        num_steps = _coerce_positive_int(_get_header_ci(headers, "x-num-steps"))
    if num_steps is None:
        num_steps = payload_steps if payload_steps is not None else _coerce_positive_int(eff_steps)

    denoise_step_ms = _coerce_finite_float(
        _extract_scalar_field(json_body, ("denoise_step_ms", "step_ms", "dit_step_ms"))
    )
    if denoise_step_ms is None:
        denoise_step_ms = _coerce_finite_float(_get_header_ci(headers, "x-denoise-step-ms"))
    if denoise_step_ms is None and num_steps is not None and num_steps > 0:
        denoise_ms = _extract_denoise_ms(stage_ms)
        if denoise_ms is not None:
            denoise_step_ms = denoise_ms / float(num_steps)

    latents = _extract_latents_from_json(json_body) if json_body is not None else None

    controls: dict[str, Any] | None = None
    if isinstance(json_body, Mapping) and isinstance(json_body.get("controls"), Mapping):
        controls = dict(json_body["controls"])
    else:
        controls = {
            "task": req.task,
            "width": eff_width,
            "height": eff_height,
            "num_frames": eff_num_frames,
            "fps": eff_fps,
        }
        if num_steps is not None:
            controls["steps"] = int(num_steps)
        if req.seed is not None:
            controls["seed"] = int(req.seed)

    return {
        "latency_s": float(latency_s),
        "status_code": status_code,
        "content_type": content_type,
        "stage_ms": stage_ms,
        "denoise_step_ms": denoise_step_ms,
        "num_steps": num_steps,
        "inference_time_s": inference_time_s,
        "peak_memory_mb": peak_memory_mb,
        "media_bytes": media_bytes,
        "json": json_body,
        "latents": latents,
        "controls": controls,
    }


__all__ = [
    "build_media_multipart",
    "build_media_payload",
    "replay_media_request",
]
