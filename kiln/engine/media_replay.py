"""Shared HTTP media replay client for Diffusion/Omni server backends (vLLM-Omni & SGLang Diffusion)."""
from __future__ import annotations

import base64
import io
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kiln.bench.traffic import MediaRequest

_BINARY_MEDIA_PREFIXES = ("video/", "image/", "audio/")
_B64_MEDIA_KEYS = ("b64_json", "video_b64", "image_b64", "audio_b64", "media_b64", "b64_mp4", "b64_png")
_PATH_MEDIA_KEYS = ("file_path", "media_path", "video_path", "output_path", "image_path", "audio_path")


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


def _extract_stage_ms(json_body: Mapping[str, Any] | None, headers: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    candidates: list[Any] = []
    if isinstance(json_body, Mapping):
        for key in ("stage_ms", "stage_timings_ms", "timings_ms"):
            if isinstance(json_body.get(key), Mapping):
                candidates.append((json_body[key], 1.0))
        for container_key in ("metrics", "usage", "metadata", "timings"):
            sub = json_body.get(container_key)
            if isinstance(sub, Mapping):
                for key in ("stage_ms", "stage_timings_ms", "timings_ms"):
                    if isinstance(sub.get(key), Mapping):
                        candidates.append((sub[key], 1.0))
                if isinstance(sub.get("stage_s"), Mapping):
                    candidates.append((sub["stage_s"], 1000.0))
        if isinstance(json_body.get("stage_s"), Mapping):
            candidates.append((json_body["stage_s"], 1000.0))

    hdr_stage = _get_header_ci(headers, "x-stage-ms")
    if hdr_stage:
        try:
            parsed = json.loads(hdr_stage)
            if isinstance(parsed, Mapping):
                candidates.append((parsed, 1.0))
        except ValueError:
            pass

    for mapping, scale in candidates:
        for k, v in mapping.items():
            fv = _coerce_finite_float(v)
            if fv is not None and fv >= 0.0:
                out.setdefault(str(k), fv * scale)
    return out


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
) -> dict[str, Any]:
    """Send one Diffusion/Omni media request via `http.post(...)` and normalize response telemetry.

    Supports both JSON responses (containing base64 media, local file paths, `stage_ms`,
    `denoise_step_ms`, `latents`, `controls`) and raw binary media responses (`video/*`,
    `image/*`, `audio/*`, `application/octet-stream`).
    """
    style = endpoint_style or _infer_endpoint_style(endpoint)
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

    clean_url = url.rstrip("/")
    clean_ep = endpoint.lstrip("/")
    target_url = f"{clean_url}/{clean_ep}" if clean_ep else clean_url

    post_kwargs: dict[str, Any] = {"json": payload}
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

    num_steps = _coerce_positive_int(
        _extract_scalar_field(json_body, ("num_steps", "num_inference_steps", "steps"))
    )
    if num_steps is None:
        num_steps = _coerce_positive_int(_get_header_ci(headers, "x-num-steps"))
    if num_steps is None:
        num_steps = _coerce_positive_int(payload.get("num_inference_steps"))

    denoise_step_ms = _coerce_finite_float(
        _extract_scalar_field(json_body, ("denoise_step_ms", "step_ms", "dit_step_ms"))
    )
    if denoise_step_ms is None:
        denoise_step_ms = _coerce_finite_float(_get_header_ci(headers, "x-denoise-step-ms"))
    if denoise_step_ms is None and "denoise" in stage_ms and num_steps is not None and num_steps > 0:
        denoise_step_ms = stage_ms["denoise"] / float(num_steps)

    latents = _extract_latents_from_json(json_body) if json_body is not None else None

    controls: dict[str, Any] | None = None
    if isinstance(json_body, Mapping) and isinstance(json_body.get("controls"), Mapping):
        controls = dict(json_body["controls"])
    else:
        controls = {
            "task": req.task,
            "width": int(payload["width"]),
            "height": int(payload["height"]),
            "num_frames": int(payload.get("num_frames", req.num_frames)),
            "fps": int(payload.get("fps", req.fps)),
        }
        if num_steps is not None:
            controls["steps"] = int(num_steps)
        if req.seed is not None:
            controls["seed"] = int(req.seed)

    return {
        "latency_s": float(latency_s),
        "status_code": status_code,
        "stage_ms": stage_ms,
        "denoise_step_ms": denoise_step_ms,
        "num_steps": num_steps,
        "media_bytes": media_bytes,
        "json": json_body,
        "latents": latents,
        "controls": controls,
    }


__all__ = [
    "build_media_payload",
    "replay_media_request",
]
