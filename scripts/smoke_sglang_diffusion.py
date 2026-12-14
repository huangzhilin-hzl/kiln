"""Diffusion/Omni GPU smoke test for SGLang Diffusion (`sglang_diffusion_server` / `sglang_diffusion_offline`).

Run this FIRST on the target box before `kiln serve`:

    python -m scripts.smoke_sglang_diffusion -c configs/minimax_h3_sglang_diffusion.yaml --tier fast
    python -m scripts.smoke_sglang_diffusion -c configs/mock_diffusion.yaml --tier fast

Runs the same verification loop as `scripts/smoke_vllm_omni.py`:
  1. Engine boots with SGLang Diffusion hot-reload hooks and passes `health_probe()`.
  2. Baseline `diffusion_probe()` + 1-repeat latency measurement.
  3. Hot reload `candidates/baseline_diffusion_forward.py` -> `evaluate_diffusion_correctness(...).ok`
     and latency speedup ~1.00.
  4. Teardown -> `health_probe()` is healthy and post-teardown `diffusion_probe()` matches baseline.
  5. Optional `--check-broken` -> corrupted candidate is rejected by `evaluate_diffusion_correctness`.
"""
from __future__ import annotations

from typing import Sequence

try:
    from scripts.smoke_vllm_omni import (
        BROKEN_DIFFUSION,
        DEFAULT_CANDIDATE,
        build_parser as _base_build_parser,
        main as _base_main,
        parse_args as _base_parse_args,
        run_checks,
    )
except ModuleNotFoundError:  # pragma: no cover - direct `python scripts/...` invocation
    from smoke_vllm_omni import (  # type: ignore[no-redef]
        BROKEN_DIFFUSION,
        DEFAULT_CANDIDATE,
        build_parser as _base_build_parser,
        main as _base_main,
        parse_args as _base_parse_args,
        run_checks,
    )

_DESCRIPTION = "Smoke-test SGLang Diffusion hot reload, probe parity, and teardown."


def build_parser():
    return _base_build_parser(description=_DESCRIPTION)


def parse_args(argv: Sequence[str] | None = None):
    return _base_parse_args(argv, description=_DESCRIPTION)


def main(argv: Sequence[str] | None = None) -> None:
    _base_main(argv, description=_DESCRIPTION)


__all__ = [
    "BROKEN_DIFFUSION",
    "DEFAULT_CANDIDATE",
    "build_parser",
    "main",
    "parse_args",
    "run_checks",
]

if __name__ == "__main__":
    main()
