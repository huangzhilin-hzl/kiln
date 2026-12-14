"""CPU-only mock engine so the whole loop runs on a laptop.

A candidate file may define `SPEEDUP = 1.07` (pretend speedup), `PREFILL_SPEEDUP`,
`BUCKET_SPEEDUPS = {"decode_small": 1.2, ...}`, `MOCK_TRACE_EVENTS`, and `CORRUPT = True`.
For Diffusion/Omni tiers, candidates may also define `LATENT_DRIFT`, `LOSSY_DRIFT`,
and `STAGE_SPEEDUPS = {"text_encode": 1.1, "denoise": 1.4, "vae_decode": 1.2, "audio_vae": 1.0}`.
"""
from __future__ import annotations

import os
import random
import runpy
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from kiln.bench.correctness import MediaContract
from kiln.bench.traffic import MediaRequest, Request
from kiln.config import TierConfig

from .base import Engine, MeasureResult, bucket_latencies_for_media
from .vllm_profiler import analyze_trace_events, format_trace_report

BASE_DECODE_TPS = 1000.0
BASE_PREFILL_TPS = 20_000.0
BASE_TEXT_ENCODE_MS = 120.0
BASE_DENOISE_STEP_MS = 250.0
BASE_VAE_DECODE_MS = 800.0
BASE_AUDIO_VAE_MS = 180.0


class MockEngine(Engine):
    def __init__(self, tier: TierConfig):
        self.tier = tier
        self.speedup = 1.0
        self.prefill_speedup = 1.0
        self.bucket_speedups: dict[str, float] = {}
        self.stage_speedups: dict[str, float] = {}
        self.mock_trace_events: list[dict] | None = None
        self.corrupt = False
        self.logit_diff = 0.0
        self.latent_drift = 0.0
        self.lossy_drift = 0.0
        self._healthy = True
        self._diffusion_mode = tier.is_diffusion_for("mock")
        ov = tier.engine_overrides or {}
        self._spec_enabled = bool(ov.get("speculative_algorithm") or ov.get("speculative_config"))
        self._base_spec_accept_length: float | None = (
            float(ov.get("mock_baseline_spec_accept_length", 3.6))
            if self._spec_enabled
            else None
        )
        self.spec_accept_length: float | None = self._base_spec_accept_length

    @property
    def is_diffusion(self) -> bool:
        return self._diffusion_mode

    def health_probe(self) -> bool:
        return bool(self._healthy and self.is_alive())

    def start(self) -> None:
        self._healthy = True
        time.sleep(0.05)

    def hot_reload(self, candidate_path: str) -> None:
        had_env = "KILN_PD_ROLE" in os.environ
        prev_env = os.environ.get("KILN_PD_ROLE")
        os.environ["KILN_PD_ROLE"] = self.assessment_phase
        try:
            ns = runpy.run_path(candidate_path)
        finally:
            if had_env and prev_env is not None:
                os.environ["KILN_PD_ROLE"] = prev_env
            else:
                os.environ.pop("KILN_PD_ROLE", None)
        if ns.get("CRASH"):
            raise RuntimeError("illegal memory access (mock)")
        self.speedup = float(ns.get("SPEEDUP", 1.0))
        self.prefill_speedup = float(ns.get("PREFILL_SPEEDUP", self.speedup))
        raw_buckets = ns.get("BUCKET_SPEEDUPS")
        self.bucket_speedups = (
            {str(k): float(v) for k, v in raw_buckets.items()}
            if isinstance(raw_buckets, dict)
            else {}
        )
        raw_stages = ns.get("STAGE_SPEEDUPS")
        self.stage_speedups = (
            {str(k): float(v) for k, v in raw_stages.items()}
            if isinstance(raw_stages, dict)
            else {}
        )
        raw_trace = ns.get("MOCK_TRACE_EVENTS")
        self.mock_trace_events = list(raw_trace) if isinstance(raw_trace, list) else None
        self.corrupt = bool(ns.get("CORRUPT", False))
        self.logit_diff = float(ns.get("LOGIT_DIFF", 0.0))
        raw_latent_drift = ns.get("LATENT_DRIFT", 0.0)
        self.latent_drift = float(raw_latent_drift) if raw_latent_drift else 0.0
        raw_lossy = ns.get("LOSSY_DRIFT", 0.0)
        if isinstance(raw_lossy, bool):
            self.lossy_drift = 0.08 if raw_lossy else 0.0
        else:
            self.lossy_drift = float(raw_lossy) if raw_lossy else 0.0
        if "SPEC_ACCEPT_LENGTH" in ns and ns["SPEC_ACCEPT_LENGTH"] is not None:
            self.spec_accept_length = float(ns["SPEC_ACCEPT_LENGTH"])
        else:
            self.spec_accept_length = self._base_spec_accept_length

    def teardown_candidate(self) -> None:
        self.speedup = 1.0
        self.prefill_speedup = 1.0
        self.bucket_speedups = {}
        self.stage_speedups = {}
        self.mock_trace_events = None
        self.corrupt = False
        self.logit_diff = 0.0
        self.latent_drift = 0.0
        self.lossy_drift = 0.0
        self.spec_accept_length = self._base_spec_accept_length

    def _trace_events(self, *, diffusion: bool = False) -> list[dict]:
        if self.mock_trace_events is not None:
            return self.mock_trace_events
        if diffusion:
            denoise_inv = 1.0 / max(self.stage_speedups.get("denoise", self.speedup), 0.05)
            vae_inv = 1.0 / max(self.stage_speedups.get("vae_decode", self.speedup), 0.05)
            return [
                {"cat": "kernel", "name": "mock_dit_gemm", "ts": 0.0, "dur": 520.0 * denoise_inv, "args": {"stream": 7}},
                {"cat": "kernel", "name": "mock_dit_attn", "ts": 530.0 * denoise_inv, "dur": 410.0 * denoise_inv, "args": {"stream": 7}},
                {"cat": "kernel", "name": "mock_vae_conv3d", "ts": 950.0 * denoise_inv, "dur": 160.0 * vae_inv, "args": {"stream": 7}},
            ]
        inv = 1.0 / max(self.speedup, 0.05)
        return [
            {"cat": "kernel", "name": "mock_gemm", "ts": 0.0, "dur": 410.0 * inv, "args": {"stream": 7}},
            {"cat": "kernel", "name": "mock_attn", "ts": 430.0 * inv, "dur": 330.0 * inv, "args": {"stream": 7}},
            {"cat": "kernel", "name": "mock_allreduce", "ts": 760.0 * inv, "dur": 120.0 * inv, "args": {"stream": 8}},
        ]

    def _resolve_media_shape(
        self, requests: Sequence[Any], steps_override: int | None = None
    ) -> tuple[MediaRequest, int, int, int, int, int]:
        req0 = next((r for r in requests if isinstance(r, MediaRequest)), None) or MediaRequest()
        if self.tier.resolution_override is not None:
            width, height = int(self.tier.resolution_override[0]), int(self.tier.resolution_override[1])
        else:
            width, height = int(req0.width), int(req0.height)
        num_frames = (
            int(self.tier.num_frames_override)
            if self.tier.num_frames_override is not None
            else int(req0.num_frames)
        )
        if steps_override is not None:
            steps = int(steps_override)
        elif self.tier.num_inference_steps_override is not None:
            steps = int(self.tier.num_inference_steps_override)
        elif req0.num_inference_steps is not None:
            steps = int(req0.num_inference_steps)
        else:
            steps = 20
        fps = int(req0.fps) if req0.fps > 0 else 24
        return req0, width, height, num_frames, fps, max(1, steps)

    def _measure_diffusion(
        self, requests: Sequence[Any], repeats: int, trace: bool
    ) -> MeasureResult:
        noise = 0.002 if self.tier.name == "slow" else 0.005
        req0, width, height, num_frames, fps, steps = self._resolve_media_shape(requests)
        media_reqs = [r for r in requests if isinstance(r, MediaRequest)]
        if not media_reqs:
            media_reqs = [
                MediaRequest(
                    task=req0.task,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    fps=fps,
                    num_inference_steps=steps,
                )
            ]

        def _stage_sp(name: str) -> float:
            if name in self.stage_speedups:
                return max(float(self.stage_speedups[name]), 1e-4)
            return max(float(self.speedup), 1e-4)

        stage_ms: dict[str, float] = {
            "text_encode": BASE_TEXT_ENCODE_MS / _stage_sp("text_encode"),
            "denoise": (BASE_DENOISE_STEP_MS * float(steps)) / _stage_sp("denoise"),
            "vae_decode": 0.0 if self.tier.skip_vae_decode else (BASE_VAE_DECODE_MS / _stage_sp("vae_decode")),
            "audio_vae": 0.0 if self.tier.skip_vae_decode else (BASE_AUDIO_VAE_MS / _stage_sp("audio_vae")),
        }
        denoise_step_ms = stage_ms["denoise"] / float(steps)
        base_e2e_s = sum(stage_ms.values()) / 1000.0
        runs_latency_s = (
            [max(1e-6, base_e2e_s * (1.0 + random.gauss(0, noise))) for _ in range(repeats)]
            if repeats > 0
            else []
        )
        e2e_latency_s = sum(runs_latency_s) / len(runs_latency_s) if runs_latency_s else base_e2e_s
        throughput_rps = (1.0 / e2e_latency_s) if e2e_latency_s > 0 else 0.0
        gen_fps = (float(num_frames) / e2e_latency_s) if (e2e_latency_s > 0 and num_frames > 0) else 0.0
        media_dur_s = (float(num_frames) / float(fps)) if (fps > 0 and num_frames > 0) else 0.0
        rtf = (e2e_latency_s / media_dur_s) if media_dur_s > 0 else 0.0

        kernel_report = None
        trace_analysis = None
        if trace:
            ana = analyze_trace_events(self._trace_events(diffusion=True), trace_path="mock://diffusion_trace")
            if ana is not None:
                trace_analysis = ana.to_dict()
                kernel_report = format_trace_report(ana)

        extra: dict[str, Any] = {
            "bucket_latencies": bucket_latencies_for_media(media_reqs, e2e_latency_s, denoise_step_ms),
            "stage_ms": dict(stage_ms),
        }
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
            fps=gen_fps,
            rtf=rtf,
            runs_latency_s=runs_latency_s,
            stage_ms=stage_ms,
        )

    def measure(
        self, requests: list[Request] | Sequence[MediaRequest], repeats: int, trace: bool, *, skip_prefill: bool = False
    ) -> MeasureResult:
        if self._diffusion_mode or (requests and isinstance(requests[0], MediaRequest)):
            return self._measure_diffusion(requests, repeats, trace)

        noise = 0.002 if self.tier.name == "slow" else 0.005
        p_mult = self.bucket_speedups.get("prefill_large", self.prefill_speedup)
        if self.assessment_phase == "prefill":
            runs_prefill = (
                [BASE_PREFILL_TPS * p_mult * (1 + random.gauss(0, noise)) for _ in range(repeats)]
                if repeats > 0
                else []
            )
            prefill_tps = sum(runs_prefill) / len(runs_prefill) if runs_prefill else 0.0
            decode_tps = 0.0
            runs_decode: list[float] = []
        elif self.assessment_phase == "decode":
            runs_decode = (
                [BASE_DECODE_TPS * self.speedup * (1 + random.gauss(0, noise)) for _ in range(repeats)]
                if repeats > 0
                else []
            )
            decode_tps = sum(runs_decode) / len(runs_decode) if runs_decode else 0.0
            prefill_tps = 0.0
            runs_prefill = []
        else:
            runs_decode = (
                [BASE_DECODE_TPS * self.speedup * (1 + random.gauss(0, noise)) for _ in range(repeats)]
                if repeats > 0
                else []
            )
            decode_tps = sum(runs_decode) / len(runs_decode) if runs_decode else 0.0
            prefill_tps = 0.0 if skip_prefill else BASE_PREFILL_TPS * p_mult
            runs_prefill = []
        bucket_tps: dict[str, float] = {}
        if decode_tps > 0:
            bucket_tps["decode_small"] = BASE_DECODE_TPS * self.bucket_speedups.get("decode_small", self.speedup)
            bucket_tps["decode_mid"] = BASE_DECODE_TPS * self.bucket_speedups.get("decode_mid", self.speedup)
        if prefill_tps > 0:
            bucket_tps["prefill_large"] = prefill_tps
        kernel_report = None
        trace_analysis = None
        if trace:
            ana = analyze_trace_events(self._trace_events(), trace_path="mock://trace")
            if ana is not None:
                trace_analysis = ana.to_dict()
                kernel_report = format_trace_report(ana)
        extra: dict = {}
        if bucket_tps:
            extra["bucket_tps"] = bucket_tps
        if self.spec_accept_length is not None:
            extra["spec_accept_length"] = self.spec_accept_length
        return MeasureResult(
            decode_tps=decode_tps,
            prefill_tps=prefill_tps,
            ttft_s=0.05 / max(p_mult, 1e-6) if prefill_tps > 0 else 0.0,
            runs_decode_tps=runs_decode,
            runs_prefill_tps=runs_prefill,
            kernel_report=kernel_report,
            trace_analysis=trace_analysis,
            extra=extra,
        )

    def measure_more(self, requests: list[Request] | Sequence[MediaRequest], repeats: int, trace: bool) -> MeasureResult:
        return self.measure(requests, repeats, trace, skip_prefill=True)

    def diffusion_probe(
        self,
        requests: Sequence[MediaRequest],
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        """Return deterministic synthetic latents, video_frames, audio, contract, and controls."""
        req0, width, height, num_frames, fps, eff_steps = self._resolve_media_shape(requests, steps)
        eff_seed = int(seed)
        rng = np.random.default_rng(eff_seed)
        drift_rng = np.random.default_rng(eff_seed + 1009)

        video_lat = rng.standard_normal((1, 8, 4, 8, 8)).astype(np.float32)
        audio_lat = rng.standard_normal((1, 4, 32)).astype(np.float32)

        # Moving textured RGB frames (T=8, H=32, W=32, C=3) in [0, 255] with crisp edges & motion.
        t_len, h, w = 8, 32, 32
        t_idx = np.arange(t_len, dtype=np.float32)[:, None, None]
        y_idx = np.arange(h, dtype=np.float32)[None, :, None]
        x_idx = np.arange(w, dtype=np.float32)[None, None, :]
        phase_x = 2.0 * np.pi * (x_idx - 2.0 * t_idx) / 10.0
        phase_y = 2.0 * np.pi * (y_idx + 1.5 * t_idx) / 12.0
        r_ch = 128.0 + 48.0 * np.sin(phase_x) + 32.0 * np.cos(phase_y)
        g_ch = 124.0 + 42.0 * np.cos(phase_x + 0.5) + 36.0 * np.sin(phase_y)
        b_ch = 132.0 + 38.0 * np.sin(phase_x - phase_y) + 28.0 * np.cos(phase_x)
        frames = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.float32)
        # Add a crisp moving foreground rectangle so 4-neighbor Laplacian sharpness is strong.
        for ti in range(t_len):
            x0 = (4 + 2 * ti) % (w - 8)
            y0 = (4 + ti) % (h - 8)
            frames[ti, y0 : y0 + 8, x0 : x0 + 8, :] = np.array([220.0, 60.0, 40.0], dtype=np.float32)
        frames = np.clip(frames, 0.0, 255.0)

        # Rich multi-harmonic synthetic audio waveform at 24 kHz (4096 samples).
        sr = 24000
        t_aud = np.arange(4096, dtype=np.float32) / float(sr)
        audio = (
            0.40 * np.sin(2.0 * np.pi * 440.0 * t_aud)
            + 0.25 * np.sin(2.0 * np.pi * 880.0 * t_aud)
            + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t_aud)
        ).astype(np.float32)

        if self.corrupt:
            video_lat = np.zeros_like(video_lat)
            audio_lat = np.zeros_like(audio_lat)
            frames = np.zeros_like(frames)
            audio = np.zeros_like(audio)
        else:
            if self.latent_drift != 0.0:
                d = float(self.latent_drift)
                video_lat = video_lat + (d * drift_rng.standard_normal(video_lat.shape)).astype(np.float32)
                audio_lat = audio_lat + (d * drift_rng.standard_normal(audio_lat.shape)).astype(np.float32)
                frames = np.clip(
                    frames + (d * 90.0 * drift_rng.standard_normal(frames.shape)).astype(np.float32),
                    0.0,
                    255.0,
                )
                audio = audio + (d * 0.6 * drift_rng.standard_normal(audio.shape)).astype(np.float32)
            if self.lossy_drift != 0.0:
                ld = float(self.lossy_drift)
                # Moderate trajectory drift: fails lossless thresholds while staying faithful under lossy gates.
                lat_scale = ld * 1.5
                video_lat = video_lat + (lat_scale * drift_rng.standard_normal(video_lat.shape)).astype(np.float32)
                audio_lat = audio_lat + (lat_scale * drift_rng.standard_normal(audio_lat.shape)).astype(np.float32)
                # Smooth spatial-temporal pixel perturbation preserves sharpness/temporal/luma while lowering PSNR/SSIM.
                smooth_wave = np.sin(2.0 * np.pi * (x_idx + y_idx - t_idx) / 16.0)[..., None].astype(np.float32)
                frames = np.clip(frames + (ld * 125.0) * smooth_wave, 0.0, 255.0)
                audio = audio + (
                    (ld * 0.85) * np.sin(2.0 * np.pi * 660.0 * t_aud)
                ).astype(np.float32)

        controls: dict[str, Any] = {
            "task": req0.task,
            "seed": eff_seed,
            "steps": eff_steps,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
        }
        contract = MediaContract(
            width=width,
            height=height,
            fps=float(fps),
            frames=num_frames,
            audio_sample_rate=sr,
            audio_channels=1,
        )
        out: dict[str, Any] = {
            "latents": {"video": video_lat, "audio": audio_lat},
            "controls": controls,
            "media_contract": contract,
        }
        if not self.tier.skip_vae_decode:
            out["video_frames"] = frames
            out["audio"] = audio
        return out

    def capture_snapshots(self, snapshot_dir: str, m_buckets: list[int]) -> dict | None:
        from kiln.micro.snapshots import write_mock_snapshots

        return write_mock_snapshots(snapshot_dir, m_buckets)

    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        out = []
        for p in prompts:
            seq = [(sum(p) + i) % 32000 for i in range(max_new_tokens)]
            if self.corrupt:
                seq = [(t + 7) % 32000 if i % 3 == 0 else t for i, t in enumerate(seq)]
            out.append(seq)
        return out

    def greedy_probe(
        self, prompts: list[list[int]], max_new_tokens: int
    ) -> tuple[list[list[int]], list[list[dict[int, float]]] | None]:
        tokens = self.greedy_outputs(prompts, max_new_tokens)
        logprobs = [[{tok: -0.1 - self.logit_diff} for tok in seq] for seq in tokens]
        return tokens, logprobs

    def shutdown(self) -> None:
        self._healthy = False
