"""Diffusion/Omni GPU smoke test for vLLM-Omni (`vllm_omni_server` / `vllm_omni_offline`).

Run this FIRST on the target box before `kiln serve`:

    python -m scripts.smoke_vllm_omni -c configs/minimax_h3_vllm_omni.yaml --tier fast
    python -m scripts.smoke_vllm_omni -c configs/mock_diffusion.yaml --tier fast

Checks, in order:
  1. Engine boots with `OmniHotReloadExt` and passes `health_probe()`.
  2. Baseline `diffusion_probe()` + 1-repeat latency measurement.
  3. Hot reload `candidates/baseline_diffusion_forward.py` -> `evaluate_diffusion_correctness(...).ok`
     and latency speedup ~1.00.
  4. Teardown -> `health_probe()` is healthy and post-teardown `diffusion_probe()` matches baseline.
  5. Optional `--check-broken` -> corrupted candidate is rejected by `evaluate_diffusion_correctness`.
"""
from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path
from typing import Sequence

from kiln.bench.correctness import evaluate_diffusion_correctness
from kiln.bench.traffic import MediaRequest, load_media_traffic
from kiln.config import RunConfig

DEFAULT_CANDIDATE = "candidates/baseline_diffusion_forward.py"

BROKEN_DIFFUSION = '''
CORRUPT = True

def make_forward(model, omni_ctx=None):
    target = getattr(omni_ctx, "dit", None) or model
    orig = target.forward

    def broken_forward(*args, **kwargs):
        out = orig(*args, **kwargs)
        try:
            import torch
            if isinstance(out, torch.Tensor):
                return torch.zeros_like(out)
            if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor):
                return (torch.zeros_like(out[0]), *out[1:])
        except Exception:
            pass
        return out

    if target is not model:
        target.forward = broken_forward
        return None
    return broken_forward

def restore(model, omni_ctx=None):
    return None
'''


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=description or "Smoke-test vLLM-Omni hot reload, probe parity, and teardown."
    )
    ap.add_argument("-c", "--config", required=True, help="Path to RunConfig YAML")
    ap.add_argument("--tier", default="fast", help="Tier name to smoke-test (default: fast)")
    ap.add_argument("--rounds", type=int, default=1, help="Hot-reload/teardown rounds (default: 1)")
    ap.add_argument("--repeats", type=int, default=1, help="Measurement repeats per round (default: 1)")
    ap.add_argument(
        "--candidate",
        default=DEFAULT_CANDIDATE,
        help=f"Baseline diffusion candidate path (default: {DEFAULT_CANDIDATE})",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional denoising step override for `diffusion_probe()`",
    )
    ap.add_argument(
        "--check-broken",
        action="store_true",
        help="Also verify a deliberately corrupted candidate is rejected by correctness gating",
    )
    return ap


def parse_args(argv: Sequence[str] | None = None, *, description: str | None = None) -> argparse.Namespace:
    ap = build_parser(description=description)
    args = ap.parse_args(argv)
    if args.rounds < 1:
        ap.error("--rounds must be at least 1")
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")
    if args.steps is not None and args.steps < 1:
        ap.error("--steps must be at least 1")
    return args


def _load_smoke_requests(run: RunConfig, tier) -> list[MediaRequest]:
    traffic_path = Path(run.traffic_file)
    if traffic_path.is_file():
        reqs = load_media_traffic(traffic_path, limit=tier.max_requests)
        if reqs:
            return reqs
    task = str(
        run.engine.extra_args.get("task_type")
        or run.engine.extra_args.get("model_variant")
        or "fl2va"
    )
    steps = tier.num_inference_steps_override or run.correctness.diffusion_probe_steps or 8
    return [
        MediaRequest(
            task=task,
            prompt="A cinematic dolly shot through a neon-lit rain alleyway with gentle street ambience",
            width=768,
            height=512,
            num_frames=49,
            fps=24,
            num_inference_steps=steps,
            seed=run.correctness.diffusion_seed,
        )
    ]


def run_checks(
    eng,
    probe_reqs: Sequence[MediaRequest],
    reqs: Sequence[MediaRequest],
    cc,
    *,
    repeats: int = 1,
    rounds: int = 1,
    candidate: str = DEFAULT_CANDIDATE,
    steps: int | None = None,
    check_broken: bool = False,
) -> dict:
    if not eng.health_probe():
        raise RuntimeError("Engine health_probe() returned False right after start()")

    eff_steps = steps if steps is not None else cc.diffusion_probe_steps
    base_probe = eng.diffusion_probe(probe_reqs, seed=cc.diffusion_seed, steps=eff_steps)
    if not isinstance(base_probe, dict) or not base_probe:
        raise RuntimeError("Baseline diffusion_probe() returned an empty payload")

    base = eng.measure(reqs, repeats, trace=False)
    print(
        f"[2] baseline e2e={base.e2e_latency_s:.3f}s "
        f"(step={base.denoise_step_ms:.1f}ms, fps={base.fps:.2f}, rtf={base.rtf:.2f}, "
        f"variance={base.variance_pct:.2f}%)"
    )

    speedups: list[float] = []
    for i in range(rounds):
        t0 = time.time()
        eng.hot_reload(candidate)
        reload_s = time.time() - t0
        cand_probe = eng.diffusion_probe(probe_reqs, seed=cc.diffusion_seed, steps=eff_steps)
        corr = evaluate_diffusion_correctness(base_probe, cand_probe, cc)
        if not corr.ok:
            raise RuntimeError(f"Baseline diffusion candidate failed correctness: {corr.detail}")
        m = eng.measure(reqs, repeats, trace=False)
        sp = (
            (base.e2e_latency_s / m.e2e_latency_s)
            if (base.e2e_latency_s > 0.0 and m.e2e_latency_s > 0.0)
            else 1.0
        )
        speedups.append(sp)
        print(
            f"[3.{i}] reload {reload_s:.2f}s | {corr.detail} | "
            f"e2e={m.e2e_latency_s:.3f}s | speedup={sp:.4f}"
        )

        eng.teardown_candidate()
        if not eng.health_probe():
            raise RuntimeError("Engine health_probe() failed after teardown_candidate()")
        post_probe = eng.diffusion_probe(probe_reqs, seed=cc.diffusion_seed, steps=eff_steps)
        post_corr = evaluate_diffusion_correctness(base_probe, post_probe, cc)
        if not post_corr.ok:
            raise RuntimeError(f"Teardown did not restore baseline probe parity: {post_corr.detail}")
    print("[4] teardown health_probe & probe parity: OK")

    if check_broken:
        with tempfile.TemporaryDirectory() as directory:
            broken_path = Path(directory) / "broken_diffusion.py"
            broken_path.write_text(BROKEN_DIFFUSION, encoding="utf-8")
            eng.hot_reload(str(broken_path))
            try:
                bad_probe = eng.diffusion_probe(probe_reqs, seed=cc.diffusion_seed, steps=eff_steps)
                bad_corr = evaluate_diffusion_correctness(base_probe, bad_probe, cc)
                if bad_corr.ok:
                    raise RuntimeError("Broken diffusion candidate passed correctness gate")
                print(f"[5] broken candidate rejected: {bad_corr.detail}")
            finally:
                eng.teardown_candidate()
                if not eng.health_probe():
                    raise RuntimeError("Engine health_probe() failed after broken candidate teardown")

    spread = 0.0
    if len(speedups) >= 2:
        spread = 100.0 * (max(speedups) - min(speedups)) / statistics.mean(speedups)
        print(f"[6] noise floor across reloads: {spread:.2f}% (gains below this are not real)")

    return {
        "baseline_e2e_s": base.e2e_latency_s,
        "speedups": speedups,
        "spread_pct": spread,
    }


def main(argv: Sequence[str] | None = None, *, description: str | None = None) -> None:
    a = parse_args(argv, description=description)
    run = RunConfig.load(a.config)
    tier = next((t for t in run.tiers if t.name == a.tier), None)
    if tier is None:
        available = ", ".join(t.name for t in run.tiers)
        raise SystemExit(f"Tier {a.tier!r} not found in {a.config} (available: {available})")

    reqs = _load_smoke_requests(run, tier)
    cc = run.correctness
    probe_reqs = reqs[: max(1, min(cc.num_prompts, len(reqs)))]

    # Import engine factory lazily so importing this script never pulls GPU dependencies.
    from kiln.engine import make_engine

    t0 = time.time()
    eng = make_engine(run.engine, tier)
    try:
        eng.start()
        print(f"[1] boot OK in {time.time() - t0:.1f}s")
        run_checks(
            eng,
            probe_reqs,
            reqs,
            cc,
            repeats=a.repeats,
            rounds=a.rounds,
            candidate=a.candidate,
            steps=a.steps,
            check_broken=a.check_broken,
        )
    finally:
        eng.shutdown()


if __name__ == "__main__":
    main()
