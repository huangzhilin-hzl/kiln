"""Focused tests for live vLLM-Omni MiniMax-H3 runtime compatibility fixes."""
from __future__ import annotations

import email.parser
import email.policy
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from kiln.bench.correctness import (
    MediaContract,
    evaluate_diffusion_correctness,
)
from kiln.bench.traffic import (
    MediaRequest,
    is_media_traffic_file,
    load_media_traffic,
)
from kiln.config import CorrectnessConfig, EngineConfig, RunConfig, TierConfig
from kiln.engine.media_replay import (
    build_media_multipart,
    replay_media_request,
)
from kiln.engine.vllm_omni_ext import OmniHotReloadExt
from kiln.engine.vllm_omni_server import (
    VLLMOmniOfflineEngine,
    VLLMOmniServerEngine,
    _coerce_media_requests,
    _decode_mp4_bytes,
    _flatten_rpc_results,
    _validate_rpc_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_SECOND_STR_RE = re.compile(r"^[1-9]\d*$")


def _parse_multipart_request(request: httpx.Request) -> tuple[dict[str, str], list[tuple[str, str, bytes, str]]]:
    """Parse an actual HTTP multipart/form-data request body into form fields & file uploads."""
    ct = request.headers.get("content-type", "")
    assert ct.lower().startswith("multipart/form-data;"), f"Expected multipart/form-data, got {ct!r}"
    raw_msg = f"Content-Type: {ct}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + request.content
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    uploads: list[tuple[str, str, bytes, str]] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            uploads.append((str(name), str(filename), payload, part.get_content_type()))
        else:
            fields[str(name)] = payload.decode("utf-8")
    return fields, uploads


def _synthesize_real_mp4(
    tmp_path: Path,
    name: str,
    *,
    width: int = 64,
    height: int = 48,
    fps: int = 24,
    num_frames: int = 12,
    freq_hz: float = 440.0,
    audio_amp: float = 0.4,
    invert_video: bool = False,
    with_audio: bool = True,
) -> bytes:
    """Create a real playable H.264/AAC MP4 with textured motion + sine-wave audio via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed in test environment")

    t_idx = np.arange(num_frames, dtype=np.float32)[:, None, None]
    y_idx = np.arange(height, dtype=np.float32)[None, :, None]
    x_idx = np.arange(width, dtype=np.float32)[None, None, :]
    r = 128.0 + 55.0 * np.sin(2.0 * np.pi * (x_idx - 3.0 * t_idx) / 16.0) + 25.0 * np.cos(2.0 * np.pi * y_idx / 12.0)
    g = 120.0 + 50.0 * np.cos(2.0 * np.pi * (y_idx + 2.0 * t_idx) / 14.0) + 20.0 * np.sin(2.0 * np.pi * x_idx / 10.0)
    b = 132.0 + 45.0 * np.sin(2.0 * np.pi * (x_idx + y_idx - 2.0 * t_idx) / 18.0)
    frames = np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)
    for ti in range(num_frames):
        x0 = (4 + 4 * ti) % max(width - 12, 1)
        y0 = (4 + 2 * ti) % max(height - 12, 1)
        frames[ti, y0 : y0 + 10, x0 : x0 + 10, :] = np.array([235, 35, 30], dtype=np.uint8)
    if invert_video:
        frames = 255 - frames

    raw_video_path = tmp_path / f"{name}.rgb"
    raw_video_path.write_bytes(frames.tobytes())
    out_mp4 = tmp_path / f"{name}.mp4"

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        str(raw_video_path),
    ]
    if with_audio:
        sr = 24000
        n_samples = int(round((num_frames / float(fps)) * sr))
        t_audio = np.arange(n_samples, dtype=np.float32) / float(sr)
        wave = (audio_amp * np.sin(2.0 * np.pi * freq_hz * t_audio)).astype(np.float32)
        raw_audio_path = tmp_path / f"{name}.f32"
        raw_audio_path.write_bytes(wave.tobytes())
        cmd += [
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            str(raw_audio_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(out_mp4),
        ]
    else:
        cmd += [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(out_mp4),
        ]

    proc = subprocess.run(cmd, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    return out_mp4.read_bytes()


# --------------------------------------------------------------------------- 1. media_replay multipart & headers
def test_media_replay_multipart_minimax_h3_fields_and_uploads(tmp_path: Path):
    # Integer duration (5.0s) -> emits integer `seconds="5"` AND `extra_params.duration=5.0`
    req_int = MediaRequest(
        task="t2va",
        prompt="rainy street neon",
        width=1344,
        height=768,
        num_frames=124,
        fps=24,
        duration_s=5.0,
        num_inference_steps=50,
        seed=42,
        extra={"aspect_ratio": "16:9", "flow_shift": 12, "audio_flow_shift": 3.0},
    )
    fields_int, uploads_int = build_media_multipart(req_int, model="MiniMaxAI/MiniMax-H3", step_override=8)
    assert uploads_int == []
    assert fields_int["seconds"] == "5"
    assert _SECOND_STR_RE.fullmatch(fields_int["seconds"])
    assert fields_int["aspect_ratio"] == "16:9"
    assert fields_int["flow_shift"] == "12"
    assert fields_int["size"] == "1344x768"
    assert fields_int["width"] == "1344" and fields_int["height"] == "768"
    assert fields_int["fps"] == "24"
    assert fields_int["num_frames"] == "124"
    assert fields_int["num_inference_steps"] == "8"
    assert fields_int["seed"] == "42"
    assert "task" not in fields_int
    assert "audio_flow_shift" not in fields_int
    ep_int = json.loads(fields_int["extra_params"])
    assert ep_int["task"] == "t2va"
    assert ep_int["duration"] == pytest.approx(5.0)
    assert ep_int["audio_flow_shift"] == pytest.approx(3.0)

    # Fractional duration (8.7s) -> MUST omit `seconds` (avoids 422), put 8.7 in `extra_params.duration`
    req_frac = MediaRequest(
        task="t2va",
        prompt="alpine ridge",
        width=1344,
        height=768,
        num_frames=209,
        fps=24,
        duration_s=8.7,
        num_inference_steps=50,
        seed=43,
        extra={"flow_shift": 12, "audio_flow_shift": 3.0},  # intentionally omit aspect_ratio to test inference
    )
    fields_frac, _ = build_media_multipart(req_frac, model="MiniMaxAI/MiniMax-H3")
    assert "seconds" not in fields_frac
    assert fields_frac["aspect_ratio"] == "16:9"  # auto-inferred from 1344x768 for t2va
    ep_frac = json.loads(fields_frac["extra_params"])
    assert ep_frac["duration"] == pytest.approx(8.7)
    assert ep_frac["task"] == "t2va"
    assert ep_frac["audio_flow_shift"] == pytest.approx(3.0)

    # Single local reference image -> attached as multipart `input_reference` upload
    img_path = tmp_path / "first_frame.png"
    png_bytes = b"\x89PNG\r\n\x1a\nFAKEIMAGE"
    img_path.write_bytes(png_bytes)
    req_fl2va = MediaRequest(
        task="fl2va",
        prompt="camera zooms in",
        width=1344,
        height=768,
        num_frames=124,
        fps=24,
        duration_s=5.0,
        first_frame_path=str(img_path),
        seed=44,
    )
    fields_fl2va, uploads_fl2va = build_media_multipart(req_fl2va, model="MiniMaxAI/MiniMax-H3")
    assert len(uploads_fl2va) == 1
    assert uploads_fl2va[0][0] == "input_reference"
    assert uploads_fl2va[0][1][0] == "first_frame.png"
    assert uploads_fl2va[0][1][1] == png_bytes
    assert uploads_fl2va[0][1][2] == "image/png"
    assert json.loads(fields_fl2va["extra_params"])["task"] == "fl2va"

    # Multiple local reference images -> attached as repeated `input_references` (never mixed with input_reference)
    last_path = tmp_path / "last_frame.jpg"
    last_path.write_bytes(b"\xff\xd8\xffFAKEJPG")
    req_multi = MediaRequest(
        task="fl2va",
        prompt="morph smoothly",
        width=1344,
        height=768,
        num_frames=124,
        fps=24,
        duration_s=5.0,
        first_frame_path=str(img_path),
        last_frame_path=str(last_path),
    )
    _, uploads_multi = build_media_multipart(req_multi, model="MiniMaxAI/MiniMax-H3")
    assert [u[0] for u in uploads_multi] == ["input_references", "input_references"]


def test_replay_media_request_multipart_wire_format_and_vllm_omni_headers(tmp_path: Path):
    mp4_stub = b"\x00\x00\x00\x18ftypmp42STUB"
    img_path = tmp_path / "ref.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nREF")

    seen: list[tuple[str, str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        ct = request.headers.get("content-type", "")
        if request.url.path == "/v1/videos/sync":
            fields, uploads = _parse_multipart_request(request)
            seen.append((request.url.path, ct, (fields, uploads)))
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "video/mp4",
                    "X-Inference-Time-S": "14.250",
                    "X-Peak-Memory-MB": "98304.500",
                    "X-Stage-Durations": json.dumps(
                        {
                            "MiniMaxH3Pipeline.encode_prompt": 0.45,
                            "MiniMaxH3Pipeline.diffuse": 12.0,
                            "MiniMaxH3Pipeline.decode": 1.8,
                        }
                    ),
                },
                content=mp4_stub,
            )
        if request.url.path == "/v1/videos/list_stages":
            fields, uploads = _parse_multipart_request(request)
            seen.append((request.url.path, ct, (fields, uploads)))
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "video/mp4",
                    "X-Stage-Durations": json.dumps(
                        [
                            {"stage": "encode_prompt", "duration_s": 0.5},
                            {"name": "diffuse", "duration": 8.0},
                            ["decode", 1.5],
                        ]
                    ),
                    "X-Inference-Time-S": "10.0",
                    "X-Peak-Memory-MB": "65536.0",
                },
                content=mp4_stub,
            )
        if request.url.path == "/v1/videos":
            # SGLang / generic default remains JSON
            assert ct.startswith("application/json")
            seen.append((request.url.path, ct, json.loads(request.content.decode("utf-8"))))
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "X-Stage-Ms": json.dumps({"denoise": 800.0})},
                json={"num_steps": 8},
            )
        raise AssertionError(f"Unexpected path {request.url.path}")

    req = MediaRequest(
        task="t2va",
        prompt="sunset waves",
        width=1344,
        height=768,
        num_frames=209,
        fps=24,
        duration_s=8.7,
        num_inference_steps=8,
        seed=42,
        extra={"aspect_ratio": "16:9", "flow_shift": 12, "audio_flow_shift": 3.0},
    )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        # 1. Auto-multipart on `/v1/videos/sync` + object `X-Stage-Durations`
        r_sync = replay_media_request(
            client,
            "http://127.0.0.1:8300",
            req,
            model="MiniMaxAI/MiniMax-H3",
            endpoint="/v1/videos/sync",
        )
        assert r_sync["status_code"] == 200
        assert r_sync["content_type"] == "video/mp4"
        assert r_sync["media_bytes"] == mp4_stub
        assert r_sync["inference_time_s"] == pytest.approx(14.25)
        assert r_sync["peak_memory_mb"] == pytest.approx(98304.5)
        assert r_sync["stage_ms"]["MiniMaxH3Pipeline.encode_prompt"] == pytest.approx(450.0)
        assert r_sync["stage_ms"]["MiniMaxH3Pipeline.diffuse"] == pytest.approx(12000.0)
        assert r_sync["stage_ms"]["MiniMaxH3Pipeline.decode"] == pytest.approx(1800.0)
        assert r_sync["denoise_step_ms"] == pytest.approx(1500.0)  # 12000ms / 8 steps

        fields_sent, uploads_sent = seen[0][2]
        assert "seconds" not in fields_sent
        assert fields_sent["aspect_ratio"] == "16:9"
        assert fields_sent["flow_shift"] == "12"
        assert json.loads(fields_sent["extra_params"])["duration"] == pytest.approx(8.7)
        assert uploads_sent == []

        # 2. Explicit `request_format="multipart"` + list `X-Stage-Durations` + file upload
        req_with_ref = MediaRequest(
            task="fl2va",
            prompt="camera pan",
            width=1344,
            height=768,
            num_frames=124,
            fps=24,
            duration_s=5.0,
            num_inference_steps=8,
            first_frame_path=str(img_path),
            seed=7,
        )
        r_list = replay_media_request(
            client,
            "http://127.0.0.1:8300",
            req_with_ref,
            model="MiniMaxAI/MiniMax-H3",
            endpoint="/v1/videos/list_stages",
            request_format="multipart",
        )
        assert r_list["stage_ms"]["encode_prompt"] == pytest.approx(500.0)
        assert r_list["stage_ms"]["diffuse"] == pytest.approx(8000.0)
        assert r_list["stage_ms"]["decode"] == pytest.approx(1500.0)
        assert r_list["denoise_step_ms"] == pytest.approx(1000.0)
        _, uploads_list = seen[1][2]
        assert len(uploads_list) == 1 and uploads_list[0][0] == "input_reference"

        # 3. Default `/v1/videos` without `request_format` preserves JSON for SGLang / generic tests
        r_json = replay_media_request(
            client,
            "http://127.0.0.1:8300",
            req,
            model="MiniMaxAI/MiniMax-H3",
            endpoint="/v1/videos",
        )
        assert r_json["stage_ms"] == {"denoise": 800.0}
        assert r_json["denoise_step_ms"] == pytest.approx(100.0)


# --------------------------------------------------------------------------- 2. Server defaults, RPC flattening & errors
def test_vllm_omni_server_launch_profiler_endpoint_defaults_and_rpc_validation(tmp_path: Path):
    cfg = EngineConfig(kind="vllm_omni_server", model="MiniMaxAI/MiniMax-H3", extra_args={"task_type": "fl2va"})
    tier = TierConfig(name="fast", port=8350, workload_kind="diffusion")
    eng = VLLMOmniServerEngine(cfg, tier)

    # `--enable-diffusion-pipeline-profiler` defaults to ON, and can be disabled explicitly
    cmd_default, _, _ = eng._build_launch_spec()
    assert "--enable-diffusion-pipeline-profiler" in cmd_default

    cfg_off = EngineConfig(
        kind="vllm_omni_server",
        model="MiniMaxAI/MiniMax-H3",
        extra_args={"enable_diffusion_pipeline_profiler": False},
    )
    cmd_off, _, _ = VLLMOmniServerEngine(cfg_off, tier)._build_launch_spec()
    assert "--enable-diffusion-pipeline-profiler" not in cmd_off
    assert "--no-enable-diffusion-pipeline-profiler" not in cmd_off

    # Default video endpoint is `/v1/videos/sync`; overrideable via `sync_video_endpoint: False`
    t2va_req = MediaRequest(task="t2va", prompt="test")
    assert eng._endpoint_for_request(t2va_req) == ("/v1/videos/sync", False)
    assert eng._request_format_for_endpoint("/v1/videos/sync") == "multipart"
    assert eng._request_format_for_endpoint("/v1/videos") == "multipart"
    assert eng._request_format_for_endpoint("/v1/images/generations") == "json"

    eng_async = VLLMOmniServerEngine(
        EngineConfig(
            kind="vllm_omni_server",
            model="MiniMaxAI/MiniMax-H3",
            extra_args={"sync_video_endpoint": False},
        ),
        tier,
    )
    assert eng_async._endpoint_for_request(t2va_req) == ("/v1/videos", False)

    # Default coerced MediaRequest uses valid MiniMax-H3 T2VA defaults
    coerced = _coerce_media_requests([])[0]
    assert coerced.task == "t2va"
    assert coerced.width == 1344 and coerced.height == 768
    assert coerced.num_frames == 124 and coerced.fps == 24
    assert coerced.duration_s == pytest.approx(5.0)
    assert coerced.extra["aspect_ratio"] == "16:9"
    assert coerced.extra["flow_shift"] == 12
    assert coerced.extra["audio_flow_shift"] == pytest.approx(3.0)

    # RPC flattening & failure inspection even on HTTP 200
    assert _flatten_rpc_results([[{"a": 1}, {"a": 2}]]) == [{"a": 1}, {"a": 2}]
    assert _validate_rpc_results("kiln_omni_probe", [[{"supported": False}]]) == [{"supported": False}]

    for method in (
        "kiln_hot_reload",
        "kiln_teardown",
        "kiln_omni_apply",
        "kiln_omni_revert",
        "kiln_omni_teardown",
    ):
        with pytest.raises(RuntimeError, match="worker exploded"):
            _validate_rpc_results(method, [[{"supported": False, "error": "worker exploded"}]])
        with pytest.raises(RuntimeError, match="unsupported or failed"):
            _validate_rpc_results(method, [[{"supported": False}]])
        with pytest.raises(RuntimeError, match="ok=False"):
            _validate_rpc_results(method, [[{"ok": False}]])

    # Even read-only `kiln_omni_probe` fails if an explicit `error` string is reported
    with pytest.raises(RuntimeError, match="probe crashed"):
        _validate_rpc_results("kiln_omni_probe", [[{"supported": False, "error": "probe crashed"}]])

    # End-to-end HTTP 200 RPC failure on VLLMOmniServerEngine raises RuntimeError!
    class _NestedRPCHTTP:
        def __init__(self):
            self.fail_reload = False
            self.lazy_valid = True
            self.snap_forms: list[dict[str, str]] = []

        def post(self, url: str, **kwargs):
            if url.endswith("/collective_rpc"):
                m = kwargs["json"]["method"]
                if m == "kiln_hot_reload" and self.fail_reload:
                    return SimpleNamespace(
                        status_code=200,
                        content=b"x",
                        raise_for_status=lambda: None,
                        json=lambda: {"results": [[{"supported": False, "error": "SyntaxError in cand"}]]},
                    )
                if m == "kiln_teardown_lazy":
                    return SimpleNamespace(
                        status_code=200,
                        content=b"x",
                        raise_for_status=lambda: None,
                        json=lambda: {
                            "results": [
                                [
                                    {"secs": 0.01, "baseline_graphs_valid": True},
                                    {"secs": 0.01, "baseline_graphs_valid": self.lazy_valid},
                                ]
                            ]
                        },
                    )
                if m == "kiln_enable_snapshot_capture":
                    return SimpleNamespace(
                        status_code=200,
                        content=b"x",
                        raise_for_status=lambda: None,
                        json=lambda: {
                            "results": [[{"rank": 0, "attached": []}, {"rank": 1, "skipped": True}]]
                        },
                    )
                if m == "kiln_finish_snapshot_capture":
                    return SimpleNamespace(
                        status_code=200,
                        content=b"x",
                        raise_for_status=lambda: None,
                        json=lambda: {
                            "results": [
                                [
                                    {"snapshots": []},
                                    {"snapshots": [{"id": "dit_block_M16384"}]},
                                ]
                            ]
                        },
                    )
                return SimpleNamespace(
                    status_code=200,
                    content=b"x",
                    raise_for_status=lambda: None,
                    json=lambda: {"results": [[0.02, 0.03]]},
                )
            if url.endswith("/v1/videos/sync"):
                fmap = {k: v[1] for k, v in kwargs["files"] if isinstance(v, tuple) and v[0] is None}
                self.snap_forms.append(fmap)
                return SimpleNamespace(
                    status_code=200,
                    content=b"\x00\x00\x00\x18ftypmp42OK",
                    headers={"content-type": "video/mp4"},
                    json=lambda: (_ for _ in ()).throw(ValueError("binary")),
                )
            raise AssertionError(f"Unexpected URL {url}")

    rpc_http = _NestedRPCHTTP()
    eng.http = rpc_http
    eng.proc = SimpleNamespace(poll=lambda: None)

    cand = tmp_path / "c.py"
    cand.write_text("def make_forward(m): return None\n", encoding="utf-8")

    # Mutating HTTP 200 failure raises RuntimeError
    rpc_http.fail_reload = True
    with pytest.raises(RuntimeError, match="SyntaxError in cand"):
        eng.hot_reload(str(cand))

    # Nested `[[rank0, rank1]]` teardown_candidate_lazy properly tracks `baseline_graphs_valid`
    rpc_http.fail_reload = False
    eng.hot_reload(str(cand))
    rpc_http.lazy_valid = True
    eng.teardown_candidate_lazy()
    assert eng.needs_baseline_rebuild() is False

    eng.hot_reload(str(cand))
    rpc_http.lazy_valid = False
    eng.teardown_candidate_lazy()
    assert eng.needs_baseline_rebuild() is True

    # capture_snapshots uses MiniMax-H3 T2VA defaults and unwraps nested USP rank results
    snap_manifest = eng.capture_snapshots(str(tmp_path / "snaps"))
    assert snap_manifest == {"snapshots": [{"id": "dit_block_M16384"}]}
    assert rpc_http.snap_forms
    sf = rpc_http.snap_forms[-1]
    assert sf["aspect_ratio"] == "16:9"
    assert sf["width"] == "1344" and sf["height"] == "768"
    assert sf["seconds"] == "5"
    assert sf["flow_shift"] == "12"
    snap_ep = json.loads(sf["extra_params"])
    assert snap_ep["task"] == "t2va"
    assert snap_ep["duration"] == pytest.approx(5.0)
    assert snap_ep["audio_flow_shift"] == pytest.approx(3.0)

    # Offline engine `_rpc` also flattens & rejects HTTP-equivalent error dicts
    off = VLLMOmniOfflineEngine(cfg, tier)
    off.omni = SimpleNamespace(
        collective_rpc=lambda method, args=(), timeout=None: [[{"supported": False, "error": "offline boom"}]]
    )
    with pytest.raises(RuntimeError, match="offline boom"):
        off.hot_reload(str(cand))


# --------------------------------------------------------------------------- 3. Real MP4 correctness gate
def test_diffusion_probe_decodes_real_mp4_video_audio_and_catches_corruption(tmp_path: Path):
    base_mp4 = _synthesize_real_mp4(tmp_path, "base", freq_hz=440.0, audio_amp=0.4, invert_video=False)
    bad_video_mp4 = _synthesize_real_mp4(tmp_path, "bad_vid", freq_hz=440.0, audio_amp=0.4, invert_video=True)
    bad_audio_mp4 = _synthesize_real_mp4(tmp_path, "bad_aud", freq_hz=880.0, audio_amp=0.0001, invert_video=False)
    bad_size_mp4 = _synthesize_real_mp4(
        tmp_path, "bad_size", width=48, height=48, freq_hz=440.0, audio_amp=0.4
    )

    cfg = EngineConfig(kind="vllm_omni_server", model="MiniMaxAI/MiniMax-H3")
    tier = TierConfig(name="fast", port=8360, workload_kind="diffusion")
    eng = VLLMOmniServerEngine(cfg, tier)
    eng.proc = SimpleNamespace(poll=lambda: None)

    current_response: dict[str, Any] = {"bytes": base_mp4, "ct": "video/mp4", "json": None}

    class _MP4HTTP:
        def post(self, url: str, **kwargs):
            if url.endswith("/collective_rpc"):
                # Real MiniMaxH3Pipeline has no direct probe callable -> returns nested supported=False
                return SimpleNamespace(
                    status_code=200,
                    content=b"x",
                    raise_for_status=lambda: None,
                    json=lambda: {"results": [[{"supported": False}]]},
                )
            if url.endswith("/v1/videos/sync"):
                if current_response["json"] is not None:
                    jb = current_response["json"]
                    return SimpleNamespace(
                        status_code=200,
                        content=json.dumps(jb).encode("utf-8"),
                        headers={"content-type": "application/json"},
                        json=lambda: jb,
                    )
                return SimpleNamespace(
                    status_code=200,
                    content=current_response["bytes"],
                    headers={
                        "content-type": current_response["ct"],
                        "X-Stage-Durations": json.dumps({"MiniMaxH3Pipeline.diffuse": 2.4}),
                    },
                    json=lambda: (_ for _ in ()).throw(ValueError("not json")),
                )
            raise AssertionError(f"Unexpected URL {url}")

    eng.http = _MP4HTTP()
    req = [
        MediaRequest(
            task="t2va",
            prompt="moving texture with tone",
            width=64,
            height=48,
            num_frames=12,
            fps=24,
            duration_s=5.0,
            num_inference_steps=8,
            seed=42,
            extra={"aspect_ratio": "4:3", "flow_shift": 12, "audio_flow_shift": 3.0},
        )
    ]

    # 1. Identical real MP4s -> decoded pixels + audio PCM + real ffprobe MediaContract -> PASS
    p_base = eng.diffusion_probe(req, seed=42, steps=8)
    p_same = eng.diffusion_probe(req, seed=42, steps=8)
    assert isinstance(p_base["video_frames"], np.ndarray)
    assert p_base["video_frames"].shape == (12, 48, 64, 3)
    assert isinstance(p_base["audio"], np.ndarray) and p_base["audio"].size > 0
    mc = p_base["media_contract"]
    assert isinstance(mc, MediaContract)
    assert (mc.width, mc.height, mc.frames) == (64, 48, 12)
    assert mc.fps == pytest.approx(24.0, abs=0.1)
    assert mc.audio_sample_rate == 24000
    assert mc.audio_channels == 1

    res_ok = evaluate_diffusion_correctness(p_base, p_same, CorrectnessConfig())
    assert res_ok.ok is True, res_ok.detail
    assert res_ok.ssim == pytest.approx(1.0, abs=1e-4)
    assert res_ok.audio_snr_db is not None and res_ok.audio_snr_db > 50.0

    # 2. Inverted/corrupted video pixels -> MUST FAIL correctness gate
    current_response["bytes"] = bad_video_mp4
    p_bad_vid = eng.diffusion_probe(req, seed=42, steps=8)
    res_bad_vid = evaluate_diffusion_correctness(p_base, p_bad_vid, CorrectnessConfig())
    assert res_bad_vid.ok is False, "Corrupted MP4 pixels must fail correctness gate"

    # 3. Collapsed/silent audio track -> MUST FAIL correctness gate
    current_response["bytes"] = bad_audio_mp4
    p_bad_aud = eng.diffusion_probe(req, seed=42, steps=8)
    res_bad_aud = evaluate_diffusion_correctness(p_base, p_bad_aud, CorrectnessConfig())
    assert res_bad_aud.ok is False, "Collapsed MP4 audio must fail correctness gate"

    # 4. Container resolution mismatch -> caught by real ffprobe MediaContract (NOT fabricated from request args!)
    current_response["bytes"] = bad_size_mp4
    p_bad_size = eng.diffusion_probe(req, seed=42, steps=8)
    assert p_bad_size["media_contract"].width == 48
    res_bad_size = evaluate_diffusion_correctness(p_base, p_bad_size, CorrectnessConfig())
    assert res_bad_size.ok is False and "media contract mismatch" in res_bad_size.detail

    # 5. Undecodable/corrupt MP4 bytes -> clear RuntimeError (NEVER silent rubber-stamp!)
    current_response["bytes"] = b"\x00\x00\x00\x18ftypmp42CORRUPTEDGARBAGEBYTES"
    with pytest.raises(RuntimeError, match="Failed to decode MP4"):
        eng.diffusion_probe(req, seed=42, steps=8)

    # 6. Async queued JSON response without video/audio/latents -> clear RuntimeError (NEVER rubber-stamp!)
    current_response["json"] = {"id": "video_gen_123", "object": "video", "status": "queued"}
    with pytest.raises(RuntimeError, match="no verifiable latents, video_frames, or audio"):
        eng.diffusion_probe(req, seed=42, steps=8)


def test_decode_mp4_bytes_pyav_fallback_and_missing_decoder_error(monkeypatch):
    # Hide ffmpeg/ffprobe so `_decode_mp4_bytes` falls back to PyAV (`av`)
    monkeypatch.setattr(shutil, "which", lambda name: None)

    fake_rgb = np.full((32, 48, 3), 120, dtype=np.uint8)
    fake_pcm = np.linspace(-0.25, 0.25, 480, dtype=np.float32)

    class _FakeAVFrame:
        def __init__(self, arr, is_audio=False):
            self._arr = arr
            self.format = SimpleNamespace(is_packed=False)
            self.layout = SimpleNamespace(nb_channels=1)

        def to_ndarray(self, format=None):
            return self._arr

    class _FakeContainer:
        def __init__(self):
            self.duration = 250_000
            self.streams = [
                SimpleNamespace(type="video", width=48, height=32, average_rate=24, base_rate=24),
                SimpleNamespace(type="audio", rate=24000, channels=1),
            ]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def decode(self, **kwargs):
            if "video" in kwargs:
                return [_FakeAVFrame(fake_rgb), _FakeAVFrame(fake_rgb)]
            if "audio" in kwargs:
                return [_FakeAVFrame(fake_pcm, is_audio=True)]
            return []

    fake_av = types.ModuleType("av")
    fake_av.open = lambda bio: _FakeContainer()
    monkeypatch.setitem(sys.modules, "av", fake_av)

    vf, au, mc = _decode_mp4_bytes(b"\x00\x00\x00\x18ftypmp42FAKE")
    assert vf.shape == (2, 32, 48, 3)
    assert au is not None and au.shape == (480,)
    assert (mc.width, mc.height, mc.frames, mc.fps) == (48, 32, 2, 24.0)
    assert mc.audio_sample_rate == 24000 and mc.audio_channels == 1

    # When neither ffmpeg/ffprobe nor PyAV is installed -> clear RuntimeError
    monkeypatch.delitem(sys.modules, "av", raising=False)
    real_import = __import__

    def _no_av_import(name, *args, **kwargs):
        if name == "av":
            raise ImportError("no av")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _no_av_import)
    with pytest.raises(RuntimeError, match="Failed to decode MP4"):
        _decode_mp4_bytes(b"\x00\x00\x00\x18ftypmp42FAKE")


# --------------------------------------------------------------------------- 4. OmniHotReloadExt graph.py & MiniMax-H3 discovery/resets
def test_omni_ext_graph_py_signatures_and_minimax_h3_discovery_resets(tmp_path: Path, monkeypatch):
    calls: list[tuple[str, Any]] = []

    class _FakeGraphedForward:
        def __init__(self, num_graphs: int = 2):
            self.name = "denoise_graph"
            self.num_graphs = num_graphs
            self.cleared = 0

        def clear(self):
            self.cleared += 1
            self.num_graphs = 0

    class _FakeAdaLNCache:
        def __init__(self):
            self.entries = {"k": "v"}
            self.clears = 0

        def clear(self):
            self.clears += 1
            self.entries.clear()

    class _FakeTransformer:
        def __init__(self, tag: str):
            self.tag = tag
            self.scale = 1.0
            self.adaln_cache = _FakeAdaLNCache()

        def named_modules(self, prefix: str = ""):
            yield prefix, self

        def forward(self, x):
            return x * self.scale

    class _FakeRequestScopedCacheDiTRuntime:
        def __init__(self):
            self._backend = SimpleNamespace(is_enabled=lambda: True)
            self._installation_key = "h3_default"
            self.disable_calls = 0

        @property
        def is_enabled(self) -> bool:
            return self._backend is not None

        def disable(self) -> None:
            self.disable_calls += 1
            self._backend = None
            self._installation_key = None

    class _FakePromptEmbedCache:
        def __init__(self):
            self._store = {"prompt1": [1, 2, 3]}
            self.clears = 0

        def clear(self):
            self.clears += 1
            self._store.clear()

    class _FakeOffloadBackend:
        def __init__(self):
            self.enabled = True
            self.disable_calls = 0

        def disable(self):
            self.disable_calls += 1
            self.enabled = False

    od_config = SimpleNamespace(diffusion_graph_release_after_denoise=True, enforce_eager=False)
    graph_runner = _FakeGraphedForward(num_graphs=2)
    tx_main = _FakeTransformer("fl2va")
    tx_ref = _FakeTransformer("ref2va")
    cache_dit_rt = _FakeRequestScopedCacheDiTRuntime()
    prompt_cache = _FakePromptEmbedCache()
    offload_backend = _FakeOffloadBackend()

    class _MiniMaxH3Pipeline:
        def __init__(self):
            self.od_config = od_config
            self.transformer = tx_main
            self.transformers_ref = tx_ref
            self.text_encoder = SimpleNamespace(forward=lambda x: x)
            self.video_vae = SimpleNamespace(forward=lambda x: x)
            self.audio_vae = SimpleNamespace(forward=lambda x: x)
            self._cache_dit_runtime = cache_dit_rt
            self._denoise_graph_runner = graph_runner
            self._adaln_clear_calls = 0

        def _clear_adaln_caches(self):
            self._adaln_clear_calls += 1
            self.transformer.adaln_cache.clear()
            self.transformers_ref.adaln_cache.clear()

    pipe = _MiniMaxH3Pipeline()
    runner_clear_calls = 0

    class _DiffusionModelRunner:
        def __init__(self):
            self.od_config = od_config
            self.pipeline = pipe
            self.offload_backend = offload_backend
            self.prompt_embed_cache = prompt_cache

        def clear_prompt_embed_cache(self):
            nonlocal runner_clear_calls
            runner_clear_calls += 1
            self.prompt_embed_cache.clear()

    runner = _DiffusionModelRunner()
    ext = OmniHotReloadExt()
    ext.rank = 0
    ext.model_runner = runner

    # Mock real `vllm_omni.diffusion.graph` signatures from `origin/main`
    graph_mod = types.ModuleType("vllm_omni.diffusion.graph")

    def invalidate_denoise_graphs(reason: str) -> None:
        assert isinstance(reason, str), f"Expected str reason, got {type(reason)}"
        calls.append(("invalidate", reason))

    def release_denoise_graphs_after_denoise(od_config_arg: Any, runner_arg: Any) -> None:
        assert od_config_arg is od_config, f"Expected od_config, got {od_config_arg!r}"
        assert runner_arg is not pipe, "Must NEVER pass pipeline as 2nd arg!"
        calls.append(("release", runner_arg))
        if runner_arg is None or not runner_arg.num_graphs:
            return
        if getattr(od_config_arg, "diffusion_graph_release_after_denoise", False):
            runner_arg.clear()

    # Use exact parameter names from upstream `vllm_omni/diffusion/graph.py`
    exec(
        "def release_denoise_graphs_after_denoise(od_config, runner):\n"
        "    return _impl(od_config, runner)\n",
        {"_impl": release_denoise_graphs_after_denoise},
        graph_mod.__dict__,
    )
    graph_mod.invalidate_denoise_graphs = invalidate_denoise_graphs
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", graph_mod)

    # Verify MiniMax-H3 discovery covers `transformers_ref`, `runner.offload_backend`, `pipeline._cache_dit_runtime`
    ctx = ext._kiln_build_omni_context()
    assert ctx.dit is tx_main
    assert ctx.dit_variants["transformers_ref"] is tx_ref
    assert ctx.offload_manager is offload_backend
    assert ctx.cache_backend is cache_dit_rt
    info = ext.kiln_info()
    assert info["has_offload_manager"] is True
    assert info["has_cache_backend"] is True
    assert "transformers_ref" in info["dit_variants"]
    assert info["num_graphs"] == 2

    cand = tmp_path / "h3_cand.py"
    cand.write_text(
        "def make_forward(model, omni_ctx):\n"
        "    model.scale = 2.0\n"
        "    omni_ctx.dit_variants['transformers_ref'].scale = 3.0\n"
        "    return lambda x: x * model.scale\n",
        encoding="utf-8",
    )
    ext.kiln_hot_reload(str(cand))
    assert ("invalidate", "kiln_hot_reload") in calls
    assert ("release", graph_runner) in calls
    assert graph_runner.cleared == 1
    assert cache_dit_rt.disable_calls == 1
    assert prompt_cache.clears >= 1 and prompt_cache._store == {}
    assert runner_clear_calls >= 1
    assert tx_main.adaln_cache.entries == {} and tx_ref.adaln_cache.entries == {}
    assert pipe._adaln_clear_calls >= 1
    # Offload backend must NEVER be disabled by hot-reload/reset!
    assert offload_backend.enabled is True and offload_backend.disable_calls == 0

    # Rollback restores BOTH transformer and transformers_ref
    ext.kiln_teardown()
    assert tx_main.scale == 1.0 and tx_ref.scale == 1.0

    # Case 2: MiniMax-H3 pipeline WITHOUT `_denoise_graph_runner` (runner has no `.num_graphs`) -> NO crash!
    pipe._denoise_graph_runner = None
    calls.clear()
    ext.kiln_hot_reload(str(cand))
    assert ("invalidate", "kiln_hot_reload") in calls
    assert ("release", None) in calls
    ext.kiln_teardown()

    # Case 3: Different/unknown signature in `graph.py` -> skipped safely without crashing!
    weird_graph_mod = types.ModuleType("vllm_omni.diffusion.graph")
    weird_graph_mod.invalidate_denoise_graphs = lambda unknown_a, unknown_b: (_ for _ in ()).throw(
        AssertionError("Should skip unrecognized signature")
    )
    weird_graph_mod.release_denoise_graphs_after_denoise = lambda x, y, z: (_ for _ in ()).throw(
        AssertionError("Should skip unrecognized 3-arg signature")
    )
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", weird_graph_mod)
    ext.kiln_hot_reload(str(cand))
    ext.kiln_teardown()

    # Case 4: `vllm_omni.diffusion.graph` absent -> hot-reload still works cleanly
    monkeypatch.delitem(sys.modules, "vllm_omni.diffusion.graph", raising=False)
    monkeypatch.setattr(ext, "_kiln_load_omni_graph_module", lambda: None)
    ext.kiln_hot_reload(str(cand))
    ext.kiln_teardown()

    # Case 5: Standalone Ref2VA pipeline (`transformers_ref` only, no `transformer`)
    ref_only_ext = OmniHotReloadExt()
    ref_only_ext.model_runner = SimpleNamespace(pipeline=SimpleNamespace(transformers_ref=tx_ref))
    ref_ctx = ref_only_ext._kiln_build_omni_context()
    assert ref_ctx.dit is tx_ref
    assert ref_ctx.dit_variants["transformers_ref"] is tx_ref


# --------------------------------------------------------------------------- 5. Traffic & MiniMax-H3 configs
def test_sample_diffusion_traffic_and_minimax_h3_vllm_omni_configs():
    traffic_path = REPO_ROOT / "traffic/sample_diffusion.jsonl"
    assert traffic_path.is_file()
    assert is_media_traffic_file(traffic_path) is True

    reqs = load_media_traffic(traffic_path)
    assert len(reqs) >= 6
    durations = set()
    for req in reqs:
        assert req.task == "t2va"
        assert req.prompt.strip()
        assert req.width == 1344 and req.height == 768
        assert req.width % 32 == 0 and req.height % 32 == 0
        assert req.fps == 24
        assert req.duration_s is not None and 4.0 <= req.duration_s <= 15.0
        assert req.num_frames % 17 == 5
        assert req.num_inference_steps == 50
        assert req.seed is not None
        assert req.extra["aspect_ratio"] == "16:9"
        assert req.extra["flow_shift"] == 12
        assert req.extra["audio_flow_shift"] == pytest.approx(3.0)
        durations.add(req.duration_s)

        form_fields, uploads = build_media_multipart(req, model="MiniMaxAI/MiniMax-H3")
        assert uploads == []
        assert form_fields["aspect_ratio"] == "16:9"
        assert form_fields["flow_shift"] == "12"
        if "seconds" in form_fields:
            assert _SECOND_STR_RE.fullmatch(form_fields["seconds"])
        ep = json.loads(form_fields["extra_params"])
        assert ep["task"] == "t2va"
        assert ep["duration"] == pytest.approx(req.duration_s)
        assert ep["audio_flow_shift"] == pytest.approx(3.0)

    assert 5.0 in durations and 8.7 in durations

    for cfg_name in (
        "configs/minimax_h3_h20_3e_vllm_omni.yaml",
        "configs/minimax_h3_b300_vllm_omni.yaml",
        "configs/minimax_h3_2gpu_vllm_omni.yaml",
        "configs/minimax_h3_vllm_omni.yaml",
    ):
        rc = RunConfig.load(REPO_ROOT / cfg_name)
        assert rc.traffic_file == "traffic/sample_diffusion.jsonl"
        assert rc.engine.extra_args.get("enable_diffusion_pipeline_profiler") is True
        assert rc.engine.extra_args.get("sync_video_endpoint") is True
        cc = rc.engine.extra_args.get("cache_config", {})
        assert "minimax_h3_adaln_cache_mb" not in cc
        assert cc.get("minimax_h3_adaln_cache") is True
        tier0 = rc.tiers[0]
        eng = VLLMOmniServerEngine(rc.engine, tier0)
        cmd, _, warnings = eng._build_launch_spec()
        assert warnings == []
        assert "--enable-diffusion-pipeline-profiler" in cmd
        assert "--sync-video-endpoint" not in cmd
        assert eng._endpoint_for_request(reqs[0]) == ("/v1/videos/sync", False)
