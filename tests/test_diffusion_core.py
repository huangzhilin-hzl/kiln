"""Unit tests for Commit 1: Diffusion/Omni config, media traffic, correctness gates, OmniContext, and MockEngine."""
from __future__ import annotations

import json
import textwrap
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


# --------------------------------------------------------------------------- 1. Config contracts
def test_config_diffusion_engine_kinds_metrics_and_tier_helpers():
    from kiln.config import (
        DIFFUSION_ENGINE_KINDS,
        LOWER_IS_BETTER_METRICS,
        CorrectnessConfig,
        EngineConfig,
        RunConfig,
        TierConfig,
        is_diffusion_engine_kind,
        is_lower_better_metric,
    )

    expected_kinds = {
        "vllm_omni_server",
        "vllm_omni_offline",
        "vllm_omni",
        "sglang_diffusion_server",
        "sglang_diffusion_offline",
        "sglang_diffusion",
    }
    assert DIFFUSION_ENGINE_KINDS == frozenset(expected_kinds)
    for k in expected_kinds:
        assert is_diffusion_engine_kind(k) is True
        ec = EngineConfig(kind=k)
        assert ec.kind == k
    for llm_k in ("mock", "vllm_offline", "vllm_server", "sglang_offline", "sglang_pd_server"):
        assert is_diffusion_engine_kind(llm_k) is False

    assert LOWER_IS_BETTER_METRICS == frozenset({"ttft", "e2e_latency_s", "denoise_step_ms", "rtf"})
    assert is_lower_better_metric("ttft") is True
    assert is_lower_better_metric("e2e_latency_s") is True
    assert is_lower_better_metric("denoise_step_ms") is True
    assert is_lower_better_metric("rtf") is True
    assert is_lower_better_metric("decode_tps") is False
    assert is_lower_better_metric("fps") is False
    assert is_lower_better_metric("throughput_rps") is False

    # Tier phases & metrics
    for ph in ("text_encode", "denoise", "vae_decode", "audio_vae"):
        t = TierConfig(name=f"t_{ph}", phase=ph)
        assert t.is_diffusion_for("mock") is True
        assert t.resolved_metric_for("mock") == "e2e_latency_s"
    for met in ("e2e_latency_s", "denoise_step_ms", "throughput_rps", "fps", "rtf"):
        t = TierConfig(name="t_met", metric=met)
        assert t.is_diffusion_for("mock") is True
        assert t.resolved_metric_for("mock") == met

    # Auto vs explicit workload_kind resolution
    auto_tier = TierConfig(name="fast")
    assert auto_tier.is_diffusion_for("mock") is False
    assert auto_tier.resolved_metric_for("mock") == "decode_tps"
    assert auto_tier.is_diffusion_for("vllm_omni_server") is True
    assert auto_tier.resolved_metric_for("vllm_omni_server") == "e2e_latency_s"

    prefill_tier = TierConfig(name="p", phase="prefill")
    assert prefill_tier.resolved_metric_for("vllm_offline") == "prefill_tps"

    forced_llm = TierConfig(name="llm_only", workload_kind="llm")
    assert forced_llm.is_diffusion_for("vllm_omni_server") is False
    assert forced_llm.resolved_metric_for("vllm_omni_server") == "decode_tps"

    forced_diff = TierConfig(
        name="diff_fast",
        workload_kind="diffusion",
        num_inference_steps_override=8,
        resolution_override=[768, 512],
        num_frames_override=25,
        skip_vae_decode=True,
        final_cold_retest=True,
    )
    assert forced_diff.is_diffusion_for("mock") is True
    assert forced_diff.resolved_metric == "e2e_latency_s"
    assert forced_diff.resolution_override == [768, 512]
    assert forced_diff.skip_vae_decode is True
    assert forced_diff.final_cold_retest is True

    # RunConfig.is_diffusion_run()
    assert RunConfig().is_diffusion_run() is False
    assert RunConfig(engine=EngineConfig(kind="sglang_diffusion_server")).is_diffusion_run() is True
    assert RunConfig(tiers=[forced_diff]).is_diffusion_run() is True

    # Validation failures on resolution_override / overrides / correctness bounds
    for bad_res in ([768], [768, 0], [-10, 512], [True, 512], [768, 512, 3]):
        with pytest.raises(ValueError):
            TierConfig(name="bad_res", resolution_override=bad_res)
    with pytest.raises(ValueError):
        TierConfig(name="bad_steps", num_inference_steps_override=0)
    with pytest.raises(ValueError):
        TierConfig(name="bad_frames", num_frames_override=0)

    cc = CorrectnessConfig()
    assert cc.diffusion_seed == 42
    assert cc.diffusion_probe_steps is None
    assert cc.min_latent_cosine == 0.995
    assert cc.max_latent_rmse == 0.05
    assert cc.max_latent_abs_diff == 0.25
    assert cc.min_psnr_db == 35.0
    assert cc.min_ssim == 0.98
    assert cc.lossy_min_ssim == 0.92
    assert cc.min_audio_snr_db == 20.0
    assert cc.max_audio_mel_l1 == 0.15
    assert cc.min_audio_rms == 1e-4
    assert cc.video_sharpness_ratio_bounds == (0.85, 1.20)
    assert cc.video_temporal_ratio_bounds == (0.80, 1.25)
    assert cc.video_luma_delta_bounds == (-8.0, 8.0)
    assert cc.allow_lossy_diffusion is False

    with pytest.raises(ValueError):
        CorrectnessConfig(video_luma_delta_bounds=(8.0, -8.0))


# --------------------------------------------------------------------------- 2. Media traffic
def test_media_traffic_synth_load_detect_and_bucket_labels(tmp_path: Path):
    from kiln.bench.traffic import (
        MediaRequest,
        is_media_traffic_file,
        load_media_traffic,
        load_traffic,
        media_request_bucket_label,
        synth_media_traffic,
        synth_traffic,
    )

    llm_file = tmp_path / "llm.jsonl"
    synth_traffic(llm_file, n=4, isl=64, osl=16, shared_prefix=16, seed=1)
    assert is_media_traffic_file(llm_file) is False
    assert len(load_traffic(llm_file)) == 4

    llm_text_file = tmp_path / "llm_text.jsonl"
    llm_text_file.write_text('{"prompt": "hello world", "output_len": 32}\n', encoding="utf-8")
    assert is_media_traffic_file(llm_text_file) is False
    assert is_media_traffic_file(tmp_path / "nonexistent.jsonl") is False

    media_file = tmp_path / "media.jsonl"
    synth_media_traffic(
        media_file, n=5, task="fl2va", width=768, height=512, num_frames=49, fps=24, steps=20, seed=42
    )
    assert is_media_traffic_file(media_file) is True
    reqs = load_media_traffic(media_file)
    assert len(reqs) == 5
    assert reqs[0].task == "fl2va"
    assert reqs[0].width == 768 and reqs[0].height == 512
    assert reqs[0].num_frames == 49 and reqs[0].fps == 24
    assert reqs[0].num_inference_steps == 20
    assert reqs[0].seed == 42 and reqs[1].seed == 43
    assert len(load_media_traffic(media_file, limit=2)) == 2

    # Custom JSONL with `steps` alias & extra unknown fields preserved
    custom_file = tmp_path / "custom_media.jsonl"
    custom_file.write_text(
        json.dumps(
            {
                "task": "i2v",
                "prompt": "ocean waves",
                "width": 1280,
                "height": 768,
                "num_frames": 121,
                "fps": 24,
                "steps": 50,
                "first_frame_path": "/tmp/first.png",
                "ref_images": ["/tmp/ref1.png"],
                "custom_flag": "audio_sync",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_media_traffic(custom_file)
    assert len(loaded) == 1
    assert loaded[0].num_inference_steps == 50
    assert loaded[0].first_frame_path == "/tmp/first.png"
    assert loaded[0].ref_images == ["/tmp/ref1.png"]
    assert loaded[0].extra["custom_flag"] == "audio_sync"

    assert media_request_bucket_label(MediaRequest(task="fl2va", width=768, height=512, num_frames=49)) == "fl2va_768x512_49f"
    assert media_request_bucket_label(MediaRequest(task="t2i", width=1024, height=1024, num_frames=1)) == "t2i_1024x1024"
    assert media_request_bucket_label(MediaRequest(task="t2a", width=0, height=0, num_frames=0, duration_s=5.0)) == "t2a_5s"


# --------------------------------------------------------------------------- 3. Correctness gates
def _make_textured_moving_video(t_len: int = 8, h: int = 32, w: int = 32) -> np.ndarray:
    t_idx = np.arange(t_len, dtype=np.float32)[:, None, None]
    y_idx = np.arange(h, dtype=np.float32)[None, :, None]
    x_idx = np.arange(w, dtype=np.float32)[None, None, :]
    r = 128.0 + 48.0 * np.sin(2.0 * np.pi * (x_idx - 2.0 * t_idx) / 10.0) + 30.0 * np.cos(2.0 * np.pi * y_idx / 12.0)
    g = 124.0 + 42.0 * np.cos(2.0 * np.pi * (x_idx - 1.5 * t_idx) / 10.0) + 34.0 * np.sin(2.0 * np.pi * (y_idx + t_idx) / 12.0)
    b = 132.0 + 38.0 * np.sin(2.0 * np.pi * (x_idx + y_idx - t_idx) / 12.0)
    vid = np.stack([r, g, b], axis=-1).astype(np.float32)
    for ti in range(t_len):
        x0 = (4 + 2 * ti) % (w - 8)
        y0 = (4 + ti) % (h - 8)
        vid[ti, y0 : y0 + 8, x0 : x0 + 8, :] = np.array([220.0, 55.0, 35.0], dtype=np.float32)
    return np.clip(vid, 0.0, 255.0)


def _make_test_audio(n: int = 4096, sr: int = 24000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (
        0.40 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t)
    ).astype(np.float32)


def test_latent_parity_lossless_lossy_and_collapse_guards():
    from kiln.bench.correctness import evaluate_latent_parity
    from kiln.config import CorrectnessConfig

    cfg = CorrectnessConfig()
    rng = np.random.default_rng(7)
    base = {
        "video": rng.standard_normal((1, 8, 4, 8, 8)).astype(np.float32),
        "audio": rng.standard_normal((1, 4, 32)).astype(np.float32),
    }

    # Exact & tiny lossless perturbation pass
    res_ok = evaluate_latent_parity(base, base, cfg)
    assert res_ok.ok is True
    assert res_ok.latent_cosine == pytest.approx(1.0, abs=1e-6)
    assert res_ok.latent_rmse == 0.0

    tiny = {k: v + 0.005 * rng.standard_normal(v.shape).astype(np.float32) for k, v in base.items()}
    assert evaluate_latent_parity(base, tiny, cfg).ok is True

    # Moderate lossy perturbation fails lossless, passes lossy
    mod = {k: v + 0.12 * rng.standard_normal(v.shape).astype(np.float32) for k, v in base.items()}
    assert evaluate_latent_parity(base, mod, cfg, allow_lossy=False).ok is False
    assert evaluate_latent_parity(base, mod, cfg, allow_lossy=True).ok is True

    # Flat/zero-variance collapse fails BOTH lossless and lossy
    collapsed = {"video": np.full_like(base["video"], 0.5), "audio": base["audio"]}
    assert evaluate_latent_parity(base, collapsed, cfg, allow_lossy=False).ok is False
    res_col_lossy = evaluate_latent_parity(base, collapsed, cfg, allow_lossy=True)
    assert res_col_lossy.ok is False
    assert "collapsed" in res_col_lossy.detail

    # NaN fails BOTH lossless and lossy
    nan_cand = {"video": base["video"].copy(), "audio": base["audio"].copy()}
    nan_cand["video"][0, 0, 0, 0, 0] = np.nan
    assert evaluate_latent_parity(base, nan_cand, cfg, allow_lossy=True).ok is False

    # Missing key & shape mismatch fail
    assert evaluate_latent_parity(base, {"video": base["video"]}, cfg).ok is False
    assert evaluate_latent_parity(base["video"], base["video"][:, :4], cfg).ok is False


def test_video_quality_lossless_lossy_cross_layout_and_silent_corruptions():
    from kiln.bench.correctness import evaluate_video_quality
    from kiln.config import CorrectnessConfig

    cfg = CorrectnessConfig()
    base = _make_textured_moving_video()
    base_ctrl = {"seed": 42, "steps": 20, "layout": "tp1_sp2"}

    # Exact match passes lossless (and works in [0, 1] float & channels-first NCHW too)
    res_exact = evaluate_video_quality(base, base, cfg, matched_controls=base_ctrl, candidate_controls=base_ctrl)
    assert res_exact.ok is True
    assert res_exact.mode == "lossless"
    assert res_exact.ssim == pytest.approx(1.0, abs=1e-5)
    assert res_exact.psnr_db == 100.0
    assert res_exact.sharpness_ratio == pytest.approx(1.0, abs=1e-5)
    assert res_exact.temporal_ratio == pytest.approx(1.0, abs=1e-5)
    assert res_exact.luma_delta == pytest.approx(0.0, abs=1e-5)

    res_01 = evaluate_video_quality(base / 255.0, base / 255.0, cfg)
    assert res_01.ok is True and res_01.diagnostics["scale"] == "float_0_1"
    res_nchw = evaluate_video_quality(np.transpose(base, (0, 3, 1, 2)), np.transpose(base, (0, 3, 1, 2)), cfg)
    assert res_nchw.ok is True

    # Smooth moderate drift: fails lossless PSNR/SSIM, passes lossy AND cross-layout trajectory!
    t_idx = np.arange(8, dtype=np.float32)[:, None, None]
    y_idx = np.arange(32, dtype=np.float32)[None, :, None]
    x_idx = np.arange(32, dtype=np.float32)[None, None, :]
    smooth_drift = 10.0 * np.sin(2.0 * np.pi * (x_idx + y_idx - t_idx) / 16.0)[..., None].astype(np.float32)
    cand_mod = np.clip(base + smooth_drift, 0.0, 255.0)

    r_ll = evaluate_video_quality(base, cand_mod, cfg, matched_controls=base_ctrl, candidate_controls=base_ctrl)
    assert r_ll.ok is False and r_ll.inconclusive is False
    assert r_ll.psnr_db is not None and r_ll.psnr_db < cfg.min_psnr_db

    r_lossy = evaluate_video_quality(
        base, cand_mod, cfg, matched_controls=base_ctrl, candidate_controls=base_ctrl, allow_lossy=True
    )
    assert r_lossy.ok is True and r_lossy.mode == "lossy"

    cross_ctrl = {"seed": 42, "steps": 20, "layout": "tp2_sp1"}
    r_cross = evaluate_video_quality(
        base, cand_mod, cfg, matched_controls=base_ctrl, candidate_controls=cross_ctrl, allow_lossy=False
    )
    assert r_cross.ok is True and r_cross.mode == "cross_layout"

    # Mismatched controls -> inconclusive=True, ok=False
    bad_ctrl = {"seed": 99, "steps": 20, "layout": "tp1_sp2"}
    r_mismatch = evaluate_video_quality(base, base, cfg, matched_controls=base_ctrl, candidate_controls=bad_ctrl)
    assert r_mismatch.ok is False and r_mismatch.inconclusive is True

    # Motionless reference -> inconclusive=True, ok=False
    static_vid = np.repeat(base[:1], 8, axis=0)
    r_static = evaluate_video_quality(static_vid, static_vid, cfg)
    assert r_static.ok is False and r_static.inconclusive is True

    # Single-image task (T=1) works without temporal motion
    r_img = evaluate_video_quality(base[0], base[0], cfg)
    assert r_img.ok is True and r_img.temporal_ratio is None

    # Silent-corruption cases rejected EVEN under allow_lossy=True:
    # 1. Frozen candidate (repeats frame 0)
    frozen_cand = np.repeat(base[:1], 8, axis=0)
    r_frozen = evaluate_video_quality(base, frozen_cand, cfg, allow_lossy=True)
    assert r_frozen.ok is False and r_frozen.inconclusive is False
    assert r_frozen.temporal_ratio == pytest.approx(0.0, abs=1e-6)

    # 2. Heavy spatial blur (3x3 average) drops sharpness_ratio below 0.85
    padded = np.pad(base, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    blurred = sum(
        padded[:, dy : dy + 32, dx : dx + 32, :] for dy in range(3) for dx in range(3)
    ) / 9.0
    r_blur = evaluate_video_quality(base, blurred, cfg, allow_lossy=True)
    assert r_blur.ok is False and r_blur.sharpness_ratio is not None and r_blur.sharpness_ratio < 0.85

    # 3. Exposure/luma shift outside [-8, 8]
    dark = np.clip(base - 25.0, 0.0, 255.0)
    r_dark = evaluate_video_quality(base, dark, cfg, allow_lossy=True)
    assert r_dark.ok is False and r_dark.luma_delta is not None and r_dark.luma_delta < -8.0

    # 4. Frame-count mismatch & NaN
    assert evaluate_video_quality(base, base[:4], cfg, allow_lossy=True).ok is False
    nan_vid = base.copy()
    nan_vid[0, 0, 0, 0] = np.nan
    assert evaluate_video_quality(base, nan_vid, cfg, allow_lossy=True).ok is False


def test_audio_quality_unified_dispatcher_and_ffprobe(monkeypatch, tmp_path: Path):
    from kiln.bench.correctness import (
        MediaContract,
        evaluate_audio_quality,
        evaluate_diffusion_correctness,
        inspect_media_file,
    )
    from kiln.config import CorrectnessConfig

    cfg = CorrectnessConfig()
    audio = _make_test_audio()

    # Audio exact & stereo
    assert evaluate_audio_quality(audio, audio, cfg).ok is True
    stereo = np.stack([audio, audio * 0.8], axis=0)
    assert evaluate_audio_quality(stereo, stereo, cfg).ok is True

    # Audio truncation (length mismatch) & silence collapse
    assert evaluate_audio_quality(audio, audio[:2048], cfg, allow_lossy=True).ok is False
    r_silent = evaluate_audio_quality(audio, np.zeros_like(audio), cfg, allow_lossy=True)
    assert r_silent.ok is False and r_silent.inconclusive is False

    # Silent baseline is inconclusive
    r_base_silent = evaluate_audio_quality(np.zeros_like(audio), np.zeros_like(audio), cfg)
    assert r_base_silent.ok is False and r_base_silent.inconclusive is True

    # Mild harmonic drift fails lossless SNR, passes lossy
    t = np.arange(len(audio), dtype=np.float32) / 24000.0
    audio_lossy = audio + 0.068 * np.sin(2.0 * np.pi * 660.0 * t).astype(np.float32)
    assert evaluate_audio_quality(audio, audio_lossy, cfg, allow_lossy=False).ok is False
    assert evaluate_audio_quality(audio, audio_lossy, cfg, allow_lossy=True).ok is True

    # Unified dispatcher with contract + all modalities
    rng = np.random.default_rng(11)
    lat = {"video": rng.standard_normal((1, 4, 4, 4)).astype(np.float32)}
    vid = _make_textured_moving_video()
    contract = MediaContract(width=768, height=512, fps=24.0, frames=49, audio_sample_rate=24000, audio_channels=1)
    controls = {"seed": 42, "steps": 20}

    base_probe = {
        "latents": lat,
        "video_frames": vid,
        "audio": audio,
        "media_contract": contract,
        "controls": controls,
    }
    res_all = evaluate_diffusion_correctness(base_probe, base_probe, cfg)
    assert res_all.ok is True
    assert res_all.latent_cosine == pytest.approx(1.0, abs=1e-6)
    assert res_all.ssim == pytest.approx(1.0, abs=1e-5)
    assert res_all.audio_snr_db == 100.0

    # Contract mismatch fails immediately
    bad_contract = MediaContract(width=512, height=512, fps=24.0, frames=49, audio_sample_rate=24000, audio_channels=1)
    r_cm = evaluate_diffusion_correctness(base_probe, {**base_probe, "media_contract": bad_contract}, cfg)
    assert r_cm.ok is False and "media contract mismatch" in r_cm.detail

    # Empty probe is inconclusive
    r_empty = evaluate_diffusion_correctness({}, {}, cfg)
    assert r_empty.ok is False and r_empty.inconclusive is True

    # inspect_media_file with nonexistent file and mocked ffprobe display matrix output
    assert inspect_media_file(tmp_path / "missing.mp4") is None

    dummy_mp4 = tmp_path / "clip.mp4"
    dummy_mp4.write_bytes(b"fake")
    fake_json = json.dumps(
        {
            "format": {"format_name": "mov,mp4,m4a", "duration": "2.041667", "size": "123456"},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 768,
                    "height": 512,
                    "avg_frame_rate": "24/1",
                    "nb_frames": "49",
                    "side_data_list": [
                        {"side_data_type": "Display Matrix", "displaymatrix": "00000000: 65536", "rotation": -90}
                    ],
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "24000",
                    "channels": 2,
                    "duration": "2.04",
                },
            ],
        }
    )
    monkeypatch.setattr("kiln.bench.correctness.shutil.which", lambda _: "/usr/bin/ffprobe")
    monkeypatch.setattr(
        "kiln.bench.correctness.subprocess.run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=fake_json, stderr=""),
    )
    meta = inspect_media_file(dummy_mp4)
    assert meta is not None
    assert meta["width"] == 768 and meta["height"] == 512
    assert meta["fps"] == pytest.approx(24.0)
    assert meta["frames"] == 49
    assert meta["rotation"] == -90.0
    assert meta["display_matrix"] is not None
    assert meta["audio_sample_rate"] == 24000 and meta["audio_channels"] == 2


# --------------------------------------------------------------------------- 4. OmniContext & patches
def test_omni_context_offload_safe_snapshot_and_restore():
    from kiln.engine.patching import (
        OmniContext,
        attach_omni_context,
        detach_omni_context,
        is_offload_placeholder_tensor,
        restore_omni_bindings,
        snapshot_omni_bindings,
    )
    from kiln.patches import current_omni_context

    # Offload placeholder detection
    class _ZeroStorage:
        def nbytes(self):
            return 0

    class _ResidentStorage:
        def nbytes(self):
            return 1024

    class _PoisonedOffloadParam:
        shape = (4096, 4096)
        device = SimpleNamespace(type="cuda")
        is_meta = False

        def numel(self):
            return 4096 * 4096

        def untyped_storage(self):
            return _ZeroStorage()

        @property
        def data(self):
            raise AssertionError("offloaded weight must NEVER be dereferenced!")

        def cpu(self):
            raise AssertionError("offloaded weight must NEVER be moved!")

    class _MetaTensor:
        is_meta = True
        device = SimpleNamespace(type="meta")
        shape = (128, 128)

    class _ResidentTensor:
        is_meta = False
        device = SimpleNamespace(type="cuda")
        shape = (16, 16)

        def numel(self):
            return 256

        def untyped_storage(self):
            return _ResidentStorage()

    poison_param = _PoisonedOffloadParam()
    assert is_offload_placeholder_tensor(poison_param) is True
    assert is_offload_placeholder_tensor(_MetaTensor()) is True
    assert is_offload_placeholder_tensor(_ResidentTensor()) is False
    assert is_offload_placeholder_tensor(np.zeros((4, 4))) is False
    assert is_offload_placeholder_tensor(42) is False

    # Build mock Omni pipeline with offload hooks & poisoned parameters
    pre_hook = lambda mod, inp: None
    post_hook = lambda mod, inp, out: None

    class _DiTBlock:
        def __init__(self):
            self._parameters = {"weight": poison_param}
            self._buffers = {}
            self._modules = {}
            self._forward_pre_hooks = OrderedDict({1: pre_hook})
            self._forward_hooks = OrderedDict({2: post_hook})
            self.weight = poison_param
            self.use_sparse = False

        def attn_step(self, x):
            return x + 1

        def forward(self, x):
            return self.attn_step(x)

    class _DiTModel:
        def __init__(self):
            self.block0 = _DiTBlock()
            self._modules = {"block0": self.block0}

        def named_modules(self):
            yield "", self
            yield "block0", self.block0

        def forward(self, x):
            return self.block0.forward(x)

    class _CacheBackend:
        def __init__(self):
            self.threshold = 0.15

        def should_skip(self, step):
            return False

    class _Scheduler:
        def __init__(self):
            self.order = 2

        def step(self, x):
            return x * 2

    dit = _DiTModel()
    dit_hi = _DiTModel()
    cache = _CacheBackend()
    sched = _Scheduler()
    pipeline = SimpleNamespace(name="h3_pipe", cfg_scale=5.0)
    omni_ctx = OmniContext(
        engine="vllm_omni",
        pipeline=pipeline,
        dit=dit,
        dit_variants={"high_noise": dit_hi},
        scheduler=sched,
        cache_backend=cache,
        stage_id=1,
        model_role="denoise",
    )

    attach_omni_context(dit, omni_ctx)
    assert current_omni_context(dit) is omni_ctx

    orig_pre_hooks_ref = dit.block0._forward_pre_hooks
    orig_post_hooks_ref = dit.block0._forward_hooks

    snap = snapshot_omni_bindings(omni_ctx)

    # Candidate mutates forwards, class methods, scalar knobs across DiT, variant, cache, scheduler, pipeline
    dit.block0.forward = lambda x: x + 999
    dit.block0.use_sparse = True
    dit.block0.temp_cand_flag = "injected"
    type(dit.block0).attn_step = lambda self, x: x + 500
    dit_hi.block0.use_sparse = True
    cache.threshold = 0.42
    type(cache).should_skip = lambda self, step: True
    sched.order = 1
    type(sched).step = lambda self, x: x * 10
    pipeline.cfg_scale = 1.0

    assert dit.forward(1) == 1000
    assert cache.should_skip(0) is True
    assert sched.step(2) == 20

    # Restore WITHOUT candidate restore()
    restore_omni_bindings(snap)
    assert dit.forward(1) == 2
    assert dit.block0.use_sparse is False
    assert not hasattr(dit.block0, "temp_cand_flag")
    assert dit_hi.block0.use_sparse is False
    assert cache.threshold == 0.15
    assert cache.should_skip(0) is False
    assert sched.order == 2
    assert sched.step(2) == 4
    assert pipeline.cfg_scale == 5.0

    # Offload hooks and poisoned parameters MUST remain completely untouched!
    assert dit.block0._forward_pre_hooks is orig_pre_hooks_ref
    assert dit.block0._forward_hooks is orig_post_hooks_ref
    assert dit.block0._forward_pre_hooks[1] is pre_hook
    assert dit.block0._forward_hooks[2] is post_hook
    assert dit.block0._parameters["weight"] is poison_param

    detach_omni_context(dit)
    assert current_omni_context(dit) is None


def test_diffusion_patches_context_dispatch_stages_tags_and_conflicts():
    from kiln.engine.patching import OmniContext, attach_omni_context
    from kiln.patches import (
        DIFFUSION_PATCH_PHASES,
        VALID_PATCH_PHASES,
        PatchConflictError,
        PatchSpec,
        compose_candidates,
        inspect_candidate_source,
        invoke_with_optional_context,
        invoke_with_optional_spec,
        kiln_patch,
        make_composite_forward,
        patch_matches_stage,
    )

    for ph in ("text_encode", "denoise", "dit_attn", "vae_decode", "audio_vae", "cache_policy", "offload_policy"):
        assert ph in VALID_PATCH_PHASES
        assert ph in DIFFUSION_PATCH_PHASES

    # Stage matching
    assert patch_matches_stage(PatchSpec("a", phase="dit_attn"), "denoise") is True
    assert patch_matches_stage(PatchSpec("a", phase="cache_policy"), "denoise") is True
    assert patch_matches_stage(PatchSpec("a", phase="offload_policy"), "denoise") is True
    assert patch_matches_stage(PatchSpec("a", phase="vae_decode"), "denoise") is False
    assert patch_matches_stage(PatchSpec("a", phase="vae_decode"), "vae_decode") is True
    assert patch_matches_stage(PatchSpec("a", phase="text_encode"), "text_encode") is True
    assert patch_matches_stage(PatchSpec("a", phase="audio_vae"), "audio_vae") is True
    assert patch_matches_stage(PatchSpec("a", phase="all"), "vae_decode") is True
    assert patch_matches_stage(PatchSpec("a", phase="dit_attn"), "all") is True

    # Context invocation signatures
    ctx = OmniContext(engine="sglang_diffusion", model_role="denoise")
    assert invoke_with_optional_context(lambda m: ("1arg", m), "M", ctx) == ("1arg", "M")
    assert invoke_with_optional_context(lambda m, c: ("2arg", m, c), "M", ctx) == ("2arg", "M", ctx)
    assert invoke_with_optional_context(lambda m, *, omni_ctx=None: ("kw_omni", omni_ctx), "M", ctx) == ("kw_omni", ctx)
    assert invoke_with_optional_context(lambda m, *, spec_ctx=None: ("kw_spec", spec_ctx), "M", ctx) == ("kw_spec", ctx)
    assert invoke_with_optional_context(lambda m, *, ctx=None: ("kw_ctx", ctx), "M", ctx) == ("kw_ctx", ctx)
    assert invoke_with_optional_spec(lambda m, s: (m, s), "M", ctx) == ("M", ctx)

    # Composite forward filters by stage from OmniContext and executes LIFO rollback
    log: list[str] = []

    @kiln_patch("p_denoise", phase="dit_attn", targets=["DiTAttn"])
    def _p_denoise(model, omni_ctx):
        log.append(f"apply_denoise:{omni_ctx.engine}")
        return lambda m, c: log.append(f"undo_denoise:{c.engine}")

    @kiln_patch("p_vae", phase="vae_decode", targets=["VideoVAE"])
    def _p_vae(model, omni_ctx):
        log.append("apply_vae")
        return lambda m, c: log.append("undo_vae")

    model = SimpleNamespace(forward=lambda x: x)
    attach_omni_context(model, ctx)
    mk, rst = make_composite_forward([_p_denoise, _p_vae])
    mk(model)
    assert log == ["apply_denoise:sglang_diffusion"]
    rst(model)
    assert log == ["apply_denoise:sglang_diffusion", "undo_denoise:sglang_diffusion"]

    # AST inspection: diffusion tags, no false-positive "dit" on "audit/edit", allows_lossy_diffusion
    lossless_src = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("h3_fused_adaln_rope3d", phase="dit_attn", targets=["MiniMaxDiTBlock", "AdaLNModulation"])
        def patch_subblock_rainfusion_ulysses(model, omni_ctx):
            pass

        make_forward, restore = make_composite_forward(globals())
    """)
    info_ll = inspect_candidate_source(lossless_src)
    assert info_ll["syntax_ok"] is True
    assert info_ll["effective_phase"] == "dit_attn"
    assert info_ll["allows_lossy_diffusion"] is False
    assert {"dit", "adaln", "rope_3d", "subblock", "rainfusion", "ulysses_sp"} <= set(info_ll["tags"])

    cache_src = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("teacache_skip", phase="cache_policy", targets=["TeaCacheBackend"])
        def patch_teacache_ring_attn_offload(model, omni_ctx):
            pass

        make_forward, restore = make_composite_forward(globals())
    """)
    info_cache = inspect_candidate_source(cache_src)
    assert info_cache["effective_phase"] == "cache_policy"
    assert info_cache["allows_lossy_diffusion"] is True
    assert {"teacache", "ring_attn", "offload"} <= set(info_cache["tags"])

    explicit_lossy = textwrap.dedent("""\
        KILN_ALLOW_LOSSY = True
        def patch_conv3d_video_vae_audio_vae_qwen_vl_sparse_attn_cache_dit(model):
            pass
    """)
    info_exp = inspect_candidate_source(explicit_lossy)
    assert info_exp["allows_lossy_diffusion"] is True
    assert {"conv3d", "video_vae", "audio_vae", "qwen_vl", "sparse_attn", "cache_dit"} <= set(info_exp["tags"])

    # Ensure "dit" and "ring_attn" do NOT falsely trigger on ordinary English substrings
    llm_only = "def audit_edit_additional_string_ordering(model):\n    return model.forward\n"
    llm_tags = inspect_candidate_source(llm_only)["tags"]
    assert "dit" not in llm_tags and "ring_attn" not in llm_tags

    # Orthogonal composition succeeds & propagates KILN_ALLOW_LOSSY; overlapping targets raise PatchConflictError
    merged = compose_candidates([("j1", lossless_src), ("j2", cache_src)])
    merged_info = inspect_candidate_source(merged["source"])
    assert merged_info["allows_lossy_diffusion"] is True
    with pytest.raises(PatchConflictError):
        compose_candidates([("j1", lossless_src), ("j3", lossless_src)])


# --------------------------------------------------------------------------- 5. Base Engine & MockEngine
def test_base_engine_measure_result_and_mock_diffusion_mode(tmp_path: Path):
    from kiln.bench.correctness import evaluate_diffusion_correctness
    from kiln.bench.traffic import MediaRequest, Request
    from kiln.config import CorrectnessConfig, TierConfig
    from kiln.engine.base import MeasureResult, bucket_latencies_for_media
    from kiln.engine.mock import MockEngine

    # MeasureResult backward compatibility + runs_latency_s variance_pct
    m_llm = MeasureResult(1000.0, 20000.0, 0.05)
    assert m_llm.decode_tps == 1000.0
    assert m_llm.e2e_latency_s == 0.0
    assert m_llm.variance_pct == 0.0

    m_diff = MeasureResult(0.0, 0.0, 0.0, e2e_latency_s=10.0, runs_latency_s=[9.5, 10.5])
    assert m_diff.variance_pct == pytest.approx(10.0, abs=1e-6)

    reqs = [MediaRequest(task="fl2va", width=768, height=512, num_frames=49, fps=24, num_inference_steps=20)]
    bl = bucket_latencies_for_media(reqs, 6.1, 250.0)
    assert bl == {"fl2va_768x512_49f": 6.1, "denoise_step_ms": 250.0}

    # LLM MockEngine stays non-diffusion
    llm_eng = MockEngine(TierConfig(name="fast"))
    assert llm_eng.is_diffusion is False
    assert llm_eng.health_probe() is True
    r_llm = llm_eng.measure([Request(prompt_ids=[1, 2, 3], output_len=16)], repeats=2, trace=False)
    assert r_llm.decode_tps > 0 and r_llm.e2e_latency_s == 0.0

    # Diffusion MockEngine via workload_kind="diffusion"
    diff_tier = TierConfig(name="fast_diff", workload_kind="diffusion")
    eng = MockEngine(diff_tier)
    eng.start()
    assert eng.is_diffusion is True
    assert eng.health_probe() is True

    base_m = eng.measure(reqs, repeats=3, trace=True)
    assert base_m.e2e_latency_s > 0
    assert base_m.denoise_step_ms == pytest.approx(250.0)
    assert base_m.fps > 0
    assert base_m.rtf > 0
    assert base_m.throughput_rps == pytest.approx(1.0 / base_m.e2e_latency_s)
    assert len(base_m.runs_latency_s) == 3
    assert set(base_m.stage_ms.keys()) == {"text_encode", "denoise", "vae_decode", "audio_vae"}
    assert "fl2va_768x512_49f" in base_m.extra["bucket_latencies"]
    assert base_m.kernel_report is not None and base_m.trace_analysis is not None

    base_probe = eng.diffusion_probe(reqs, seed=42)
    assert set(base_probe.keys()) >= {"latents", "video_frames", "audio", "controls", "media_contract"}
    # Determinism check
    base_probe_2 = eng.diffusion_probe(reqs, seed=42)
    assert np.array_equal(base_probe["latents"]["video"], base_probe_2["latents"]["video"])
    assert np.array_equal(base_probe["video_frames"], base_probe_2["video_frames"])

    cfg = CorrectnessConfig()

    # Candidate with STAGE_SPEEDUPS + clean parity
    c_fast = tmp_path / "cand_fast.py"
    c_fast.write_text('STAGE_SPEEDUPS = {"denoise": 2.0, "vae_decode": 1.6}\n', encoding="utf-8")
    eng.hot_reload(str(c_fast))
    fast_m = eng.measure(reqs, repeats=2, trace=False)
    assert fast_m.denoise_step_ms == pytest.approx(125.0)
    assert fast_m.stage_ms["vae_decode"] == pytest.approx(500.0)
    assert fast_m.e2e_latency_s < base_m.e2e_latency_s
    assert evaluate_diffusion_correctness(base_probe, eng.diffusion_probe(reqs, seed=42), cfg).ok is True

    # Candidate with LOSSY_DRIFT: fails lossless, passes lossy
    c_lossy = tmp_path / "cand_lossy.py"
    c_lossy.write_text("SPEEDUP = 1.5\nLOSSY_DRIFT = True\n", encoding="utf-8")
    eng.hot_reload(str(c_lossy))
    lossy_probe = eng.diffusion_probe(reqs, seed=42)
    assert evaluate_diffusion_correctness(base_probe, lossy_probe, cfg, allow_lossy=False).ok is False
    assert evaluate_diffusion_correctness(base_probe, lossy_probe, cfg, allow_lossy=True).ok is True

    # Candidate with LATENT_DRIFT fails lossless
    c_drift = tmp_path / "cand_drift.py"
    c_drift.write_text("LATENT_DRIFT = 0.15\n", encoding="utf-8")
    eng.hot_reload(str(c_drift))
    assert evaluate_diffusion_correctness(base_probe, eng.diffusion_probe(reqs, seed=42), cfg, allow_lossy=False).ok is False

    # Candidate with CORRUPT fails BOTH lossless and lossy
    c_corrupt = tmp_path / "cand_corrupt.py"
    c_corrupt.write_text("CORRUPT = True\n", encoding="utf-8")
    eng.hot_reload(str(c_corrupt))
    corrupt_probe = eng.diffusion_probe(reqs, seed=42)
    assert evaluate_diffusion_correctness(base_probe, corrupt_probe, cfg, allow_lossy=False).ok is False
    assert evaluate_diffusion_correctness(base_probe, corrupt_probe, cfg, allow_lossy=True).ok is False

    # Teardown restores baseline completely
    eng.teardown_candidate()
    assert evaluate_diffusion_correctness(base_probe, eng.diffusion_probe(reqs, seed=42), cfg).ok is True

    eng.shutdown()
    assert eng.health_probe() is False


# --------------------------------------------------------------------------- 6. Shared HTTP media replay
def test_media_replay_payload_and_http_responses(tmp_path: Path):
    import base64
    import io

    import httpx

    from kiln.bench.traffic import MediaRequest
    from kiln.engine.media_replay import build_media_payload, replay_media_request

    req = MediaRequest(
        task="fl2va",
        prompt="a neon dragon soaring over misty hills",
        negative_prompt="blurry",
        width=768,
        height=512,
        num_frames=49,
        fps=24,
        duration_s=2.0,
        num_inference_steps=20,
        guidance_scale=5.0,
        seed=42,
        first_frame_path="/tmp/f0.png",
        ref_images=["/tmp/ref.png"],
        extra={"custom_opt": "abc"},
    )

    # build_media_payload styles & overrides
    p_vid = build_media_payload(
        req,
        model="minimax-h3",
        step_override=8,
        resolution_override=[512, 320],
        frames_override=25,
        skip_vae_decode=True,
        endpoint_style="openai_videos",
    )
    assert p_vid["model"] == "minimax-h3"
    assert p_vid["width"] == 512 and p_vid["height"] == 320 and p_vid["size"] == "512x320"
    assert p_vid["num_frames"] == 25 and p_vid["num_inference_steps"] == 8
    assert p_vid["skip_vae_decode"] is True and p_vid["output_type"] == "latent"
    assert p_vid["seconds"] == 2.0 and p_vid["custom_opt"] == "abc"

    p_img = build_media_payload(req, model="h3-img", endpoint_style="openai_images")
    assert p_img["response_format"] == "b64_json" and p_img["size"] == "768x512"

    p_chat = build_media_payload(req, model="h3-omni", endpoint_style="openai_chat")
    assert isinstance(p_chat["messages"], list) and p_chat["messages"][0]["role"] == "user"
    assert any(part.get("type") == "image_url" for part in p_chat["messages"][0]["content"])

    # Prepare numpy .npy base64 latent & local media file for replay tests
    lat_arr = np.arange(8, dtype=np.float32).reshape(2, 4)
    buf = io.BytesIO()
    np.save(buf, lat_arr)
    lat_npy_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    mp4_bytes = b"\x00\x00\x00\x18ftypmp42FAKEVIDEO"
    png_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
    disk_mp4 = tmp_path / "out.mp4"
    disk_mp4.write_bytes(mp4_bytes)

    captured: list[tuple[str, dict]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, body))
        if request.url.path == "/v1/videos":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "data": [
                        {"b64_json": "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode("ascii")}
                    ],
                    "stage_ms": {"text_encode": 100.0, "denoise": 1600.0, "vae_decode": 300.0},
                    "num_inference_steps": 8,
                    "latents": {"video": {"npy_b64": lat_npy_b64}, "audio": [[1.0, 2.0]]},
                    "controls": {"seed": 42, "steps": 8, "layout": "sp2"},
                },
            )
        if request.url.path == "/v1/videos/path":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"video_path": str(disk_mp4), "denoise_step_ms": 175.5},
            )
        if request.url.path == "/v1/videos/raw":
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "video/mp4",
                    "X-Stage-Ms": json.dumps({"denoise": 1000.0}),
                    "X-Num-Steps": "10",
                },
                content=mp4_bytes,
            )
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                headers={"content-type": "image/png"},
                content=png_bytes,
            )
        return httpx.Response(
            500,
            headers={"content-type": "application/json"},
            json={"error": "oom"},
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        # 1. JSON with b64 media, stage_ms, npy_b64 latents, controls
        r1 = replay_media_request(
            client,
            "http://127.0.0.1:8000",
            req,
            model="minimax-h3",
            endpoint="/v1/videos",
            timeout_s=30.0,
            step_override=8,
            extra_payload={"return_latents": True},
        )
        assert r1["status_code"] == 200
        assert r1["latency_s"] >= 0.0
        assert r1["stage_ms"] == {"text_encode": 100.0, "denoise": 1600.0, "vae_decode": 300.0}
        assert r1["num_steps"] == 8
        assert r1["denoise_step_ms"] == pytest.approx(200.0)
        assert r1["media_bytes"] == mp4_bytes
        assert isinstance(r1["json"], dict)
        assert np.array_equal(r1["latents"]["video"], lat_arr)
        assert r1["latents"]["audio"].shape == (1, 2)
        assert r1["controls"] == {"seed": 42, "steps": 8, "layout": "sp2"}
        assert captured[0][1]["return_latents"] is True

        # 2. JSON with local disk file path
        r2 = replay_media_request(
            client,
            "http://127.0.0.1:8000",
            req,
            model="minimax-h3",
            endpoint="/v1/videos/path",
        )
        assert r2["status_code"] == 200
        assert r2["media_bytes"] == mp4_bytes
        assert r2["denoise_step_ms"] == pytest.approx(175.5)
        assert r2["controls"]["seed"] == 42

        # 3. Raw binary MP4 with timing headers
        r3 = replay_media_request(
            client,
            "http://127.0.0.1:8000/",
            req,
            model="minimax-h3",
            endpoint="/v1/videos/raw",
        )
        assert r3["status_code"] == 200
        assert r3["media_bytes"] == mp4_bytes
        assert r3["json"] is None and r3["latents"] is None
        assert r3["stage_ms"] == {"denoise": 1000.0}
        assert r3["num_steps"] == 10
        assert r3["denoise_step_ms"] == pytest.approx(100.0)
        assert r3["controls"]["steps"] == 10

        # 4. Raw binary PNG on /v1/images/generations
        r4 = replay_media_request(
            client,
            "http://127.0.0.1:8000",
            req,
            model="h3-img",
            endpoint="/v1/images/generations",
        )
        assert r4["status_code"] == 200
        assert r4["media_bytes"] == png_bytes
        assert r4["json"] is None

        # 5. Error status returns status_code + JSON body without raising
        r5 = replay_media_request(
            client,
            "http://127.0.0.1:8000",
            req,
            model="minimax-h3",
            endpoint="/v1/videos/fail",
        )
        assert r5["status_code"] == 500
        assert r5["json"] == {"error": "oom"}
        assert r5["media_bytes"] is None
