"""CPU-only mock engine so the whole loop runs on a laptop.

A candidate file may define `SPEEDUP = 1.07` (pretend speedup), `PREFILL_SPEEDUP`,
`BUCKET_SPEEDUPS = {"decode_small": 1.2, ...}`, `MOCK_TRACE_EVENTS`, and `CORRUPT = True`.
"""
from __future__ import annotations

import os
import random
import runpy
import time

from kiln.bench.traffic import Request
from kiln.config import TierConfig

from .base import Engine, MeasureResult
from .vllm_profiler import analyze_trace_events, format_trace_report

BASE_DECODE_TPS = 1000.0
BASE_PREFILL_TPS = 20_000.0


class MockEngine(Engine):
    def __init__(self, tier: TierConfig):
        self.tier = tier
        self.speedup = 1.0
        self.prefill_speedup = 1.0
        self.bucket_speedups: dict[str, float] = {}
        self.mock_trace_events: list[dict] | None = None
        self.corrupt = False
        self.logit_diff = 0.0
        ov = tier.engine_overrides or {}
        self._spec_enabled = bool(ov.get("speculative_algorithm") or ov.get("speculative_config"))
        self._base_spec_accept_length: float | None = (
            float(ov.get("mock_baseline_spec_accept_length", 3.6))
            if self._spec_enabled
            else None
        )
        self.spec_accept_length: float | None = self._base_spec_accept_length

    def start(self) -> None:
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
        raw_trace = ns.get("MOCK_TRACE_EVENTS")
        self.mock_trace_events = list(raw_trace) if isinstance(raw_trace, list) else None
        self.corrupt = bool(ns.get("CORRUPT", False))
        self.logit_diff = float(ns.get("LOGIT_DIFF", 0.0))
        if "SPEC_ACCEPT_LENGTH" in ns and ns["SPEC_ACCEPT_LENGTH"] is not None:
            self.spec_accept_length = float(ns["SPEC_ACCEPT_LENGTH"])
        else:
            self.spec_accept_length = self._base_spec_accept_length

    def teardown_candidate(self) -> None:
        self.speedup = 1.0
        self.prefill_speedup = 1.0
        self.bucket_speedups = {}
        self.mock_trace_events = None
        self.corrupt = False
        self.logit_diff = 0.0
        self.spec_accept_length = self._base_spec_accept_length

    def _trace_events(self) -> list[dict]:
        if self.mock_trace_events is not None:
            return self.mock_trace_events
        inv = 1.0 / max(self.speedup, 0.05)
        return [
            {"cat": "kernel", "name": "mock_gemm", "ts": 0.0, "dur": 410.0 * inv, "args": {"stream": 7}},
            {"cat": "kernel", "name": "mock_attn", "ts": 430.0 * inv, "dur": 330.0 * inv, "args": {"stream": 7}},
            {"cat": "kernel", "name": "mock_allreduce", "ts": 760.0 * inv, "dur": 120.0 * inv, "args": {"stream": 8}},
        ]

    def measure(
        self, requests: list[Request], repeats: int, trace: bool, *, skip_prefill: bool = False
    ) -> MeasureResult:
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

    def measure_more(self, requests: list[Request], repeats: int, trace: bool) -> MeasureResult:
        return self.measure(requests, repeats, trace, skip_prefill=True)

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
        pass
