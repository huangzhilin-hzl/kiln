"""Persistent engine interface.

Paper idea (TKCC §4.2): engine start-up (weights, KV sizing, autotune, graph capture)
is decoupled from the forward pass. We start the engine ONCE, then hot-reload
agent-written forward passes into it and measure.
"""
from __future__ import annotations

import abc
import math
import os
import signal
import statistics
import subprocess
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from kiln.bench.traffic import MediaRequest, Request, media_request_bucket_label
from kiln.config import TierPhase


def reap_zombies() -> int:
    """Reap any finished child processes without blocking; return count reaped."""
    reaped = 0
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid <= 0:
            break
        reaped += 1
    return reaped


def shutdown_process_group(proc: subprocess.Popen | None, timeout: float = 120.0) -> None:
    """Terminate a process group cleanly, escalate to SIGKILL if needed, wait, and reap zombies."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            try:
                proc.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                pass
    reap_zombies()


class InvalidBenchmark(ValueError):
    """A completed measurement that cannot be scored."""

    def __init__(self, message: str, extra: dict):
        super().__init__(message)
        self.extra = extra


@dataclass
class MeasureResult:
    decode_tps: float                  # output tokens / s during pure-decode phase
    prefill_tps: float                 # input tokens / s during pure-prefill phase
    ttft_s: float                      # mean time-to-first-token
    runs_decode_tps: list[float] = field(default_factory=list)
    runs_prefill_tps: list[float] = field(default_factory=list)
    kernel_report: str | None = None
    trace_analysis: dict | None = None
    extra: dict = field(default_factory=dict)   # e.g. AgentX P90 interactivity, export path

    itl_samples_ms: list[float] = field(default_factory=list)
    e2e_latency_s: float = 0.0
    denoise_step_ms: float = 0.0
    throughput_rps: float = 0.0
    fps: float = 0.0
    rtf: float = 0.0
    runs_latency_s: list[float] = field(default_factory=list)
    stage_ms: dict[str, float] = field(default_factory=dict)

    @property
    def variance_pct(self) -> float:
        r = (
            self.runs_decode_tps
            if self.runs_decode_tps
            else (self.runs_prefill_tps if self.runs_prefill_tps else self.runs_latency_s)
        )
        if len(r) < 2:
            return 0.0
        mean = sum(r) / len(r)
        if mean == 0.0:
            return 0.0
        return 100.0 * (max(r) - min(r)) / mean


def split_warmup_steady_runs(runs: list[float]) -> dict[str, float]:
    """Separate repeat-0 cold/JIT throughput from steady-state median (`runs[1:]`)."""
    vals = [float(v) for v in runs if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
    if not vals:
        return {}
    out: dict[str, float] = {"cold_repeat_tps": round(vals[0], 4)}
    if len(vals) >= 2:
        steady = float(statistics.median(vals[1:]))
        out["steady_decode_tps"] = round(steady, 4)
        if steady > 0:
            out["warmup_gap_pct"] = round(100.0 * (steady - vals[0]) / steady, 2)
    return out


def bucket_tps_for_requests(
    requests: list[Request],
    decode_tps: float,
    prefill_tps: float,
    *,
    spec_tokens_per_req: int = 1,
) -> dict[str, float]:
    """Classify replay measurement into effective M-regime buckets (`decode_small`, `decode_mid`, `decode_verify_65_128`, `prefill_large`)."""
    out: dict[str, float] = {}
    eff_tokens = len(requests) * max(1, int(spec_tokens_per_req))
    if decode_tps > 0:
        if eff_tokens <= 48:
            out["decode_small"] = decode_tps
        elif eff_tokens <= 256:
            out["decode_mid"] = decode_tps
        if 65 <= eff_tokens <= 128:
            out["decode_verify_65_128"] = decode_tps
    if prefill_tps > 0:
        out["prefill_large"] = prefill_tps
    return out


def bucket_latencies_for_media(
    requests: Sequence[MediaRequest],
    e2e_latency_s: float,
    denoise_step_ms: float = 0.0,
) -> dict[str, float]:
    """Classify Diffusion/Omni media measurements into canonical shape/task latency buckets."""
    out: dict[str, float] = {}
    labels: list[str] = []
    seen: set[str] = set()
    for req in requests:
        if isinstance(req, MediaRequest):
            lbl = media_request_bucket_label(req)
            if lbl not in seen:
                seen.add(lbl)
                labels.append(lbl)
    if not labels and (e2e_latency_s > 0 or denoise_step_ms > 0):
        labels = ["media_default"]
    if e2e_latency_s > 0 and math.isfinite(e2e_latency_s):
        for lbl in labels:
            out[lbl] = float(e2e_latency_s)
    if denoise_step_ms > 0 and math.isfinite(denoise_step_ms):
        out["denoise_step_ms"] = float(denoise_step_ms)
    return out


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile (`p` in `[0, 1]`) over finite numeric samples."""
    xs = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not xs:
        return None
    pos = max(0.0, min(1.0, float(p))) * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _iter_prometheus_samples(text: str, metric_names: tuple[str, ...]) -> list[float]:
    """Extract all finite Prometheus sample values matching any metric name in `metric_names`."""
    vals: list[float] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:
            brace = line.rfind("}")
            if brace < 0:
                continue
            name_part = line.split("{", 1)[0].strip()
            rest = line[brace + 1 :].strip().split()
            if not rest:
                continue
            val_tok = rest[0]
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            name_part, val_tok = parts[0], parts[1]
        if name_part in metric_names:
            try:
                val = float(val_tok)
            except ValueError:
                continue
            if math.isfinite(val):
                vals.append(val)
    return vals


def parse_prometheus_metric(text: str, metric_names: tuple[str, ...]) -> float | None:
    """Return the first finite Prometheus sample matching any metric name in `metric_names`."""
    vals = _iter_prometheus_samples(text, metric_names)
    return vals[0] if vals else None


def sum_prometheus_metric(text: str, metric_names: tuple[str, ...]) -> float | None:
    """Sum all finite Prometheus samples matching `metric_names` across labels (e.g. DP ranks)."""
    vals = _iter_prometheus_samples(text, metric_names)
    return sum(vals) if vals else None


def mean_positive_prometheus_metric(text: str, metric_names: tuple[str, ...]) -> float | None:
    """Average finite samples `> 0` across labels so idle DP ranks do not dilute active gauges."""
    vals = _iter_prometheus_samples(text, metric_names)
    if not vals:
        return None
    pos = [v for v in vals if v > 0.0]
    return (sum(pos) / len(pos)) if pos else 0.0


def compute_sglang_spec_metrics_delta(
    before_texts: Sequence[str],
    after_texts: Sequence[str],
    gamma: int | None = None,
) -> dict[str, float]:
    """Compute window-exact SGLang speculative metrics across 1+ Decode nodes and DP ranks.

    Prefers monotonic counter deltas (`spec_generated_tokens_total`, `spec_verify_steps_total`,
    `spec_accepted_draft_tokens_total`, `spec_proposed_draft_tokens_total`) summed across all
    ranks/nodes, and falls back to averaging positive `spec_accept_length`/`spec_accept_rate`
    gauges when counters are unavailable.
    """
    out: dict[str, float] = {}
    after_nonempty = [t for t in after_texts if t]
    if not after_nonempty:
        return out

    def _sum_all(texts: Sequence[str], names: tuple[str, ...]) -> float | None:
        total = 0.0
        found = False
        for t in texts:
            if not t:
                continue
            s = sum_prometheus_metric(t, names)
            if s is not None:
                total += s
                found = True
        return total if found else None

    def _delta(names: tuple[str, ...]) -> float | None:
        if not before_texts or len(before_texts) != len(after_texts) or not any(before_texts):
            return None
        a = _sum_all(after_texts, names)
        b = _sum_all(before_texts, names)
        if a is None or b is None:
            return None
        d = a - b
        return d if d >= 0.0 else None

    # Check verify_steps_total first; only fall back to verify_calls_total when absent so both are
    # never double-summed when exported simultaneously.
    d_steps = _delta(("sglang:spec_verify_steps_total", "spec_verify_steps_total"))
    if d_steps is None and _sum_all(after_texts, ("sglang:spec_verify_steps_total", "spec_verify_steps_total")) is None:
        d_steps = _delta(("sglang:spec_verify_calls_total", "spec_verify_calls_total"))
    d_gen = _delta(("sglang:spec_generated_tokens_total", "spec_generated_tokens_total"))
    d_acc = _delta(("sglang:spec_accepted_draft_tokens_total", "spec_accepted_draft_tokens_total"))
    d_prop = _delta(("sglang:spec_proposed_draft_tokens_total", "spec_proposed_draft_tokens_total"))

    if d_steps is not None and d_steps > 0.0:
        if d_gen is not None and d_gen > 0.0:
            out["spec_accept_length"] = d_gen / d_steps
        elif d_acc is not None and d_acc >= 0.0:
            out["spec_accept_length"] = 1.0 + d_acc / d_steps

    if d_prop is not None and d_prop > 0.0 and d_acc is not None and d_acc >= 0.0:
        out["spec_accept_rate"] = max(0.0, min(1.0, d_acc / d_prop))

    if "spec_accept_length" not in out:
        vals = [
            v
            for t in after_nonempty
            if (v := mean_positive_prometheus_metric(t, ("sglang:spec_accept_length", "spec_accept_length")))
            is not None
        ]
        pos = [v for v in vals if v > 0.0]
        if pos:
            out["spec_accept_length"] = sum(pos) / len(pos)
        elif vals:
            out["spec_accept_length"] = 0.0

    if "spec_accept_rate" not in out:
        vals = [
            v
            for t in after_nonempty
            if (v := mean_positive_prometheus_metric(t, ("sglang:spec_accept_rate", "spec_accept_rate")))
            is not None
        ]
        pos = [v for v in vals if v > 0.0]
        if pos:
            out["spec_accept_rate"] = max(0.0, min(1.0, sum(pos) / len(pos)))
        elif "spec_accept_length" in out and gamma is not None and gamma >= 1:
            out["spec_accept_rate"] = max(0.0, min(1.0, (out["spec_accept_length"] - 1.0) / float(gamma)))
        elif vals:
            out["spec_accept_rate"] = 0.0

    return out


def read_prometheus_metrics(
    http, url: str, key_to_metric_names: dict[str, tuple[str, ...]], timeout_s: float = 3.0
) -> dict[str, float]:
    """Best-effort GET `{url}/metrics` and extract finite Prometheus samples."""
    out: dict[str, float] = {}
    try:
        r = http.get(f"{url.rstrip('/')}/metrics", timeout=timeout_s)
        if r.status_code != 200 or not r.text:
            return out
        for out_key, names in key_to_metric_names.items():
            val = parse_prometheus_metric(r.text, names)
            if val is not None:
                out[out_key] = val
    except Exception:
        pass
    return out


def replay_itl_metrics(itl_samples_ms: list[float]) -> dict:
    extra = {}
    p50 = percentile(itl_samples_ms, 0.50)
    p90 = percentile(itl_samples_ms, 0.90)
    if p50 is not None:
        extra["itl_p50_ms"] = p50
    if p90 is not None:
        extra["itl_p90_ms"] = p90
        if p90 > 0:
            extra["interactivity_p90"] = 1000.0 / p90
    return extra


def build_server_replay_extra(
    requests: list[Request],
    decode_tps: float,
    prefill_tps: float,
    itl_samples_ms: list[float],
    spec_metrics: dict[str, float] | None = None,
    *,
    spec_tokens_per_req: int = 1,
) -> dict:
    """Assemble standardized replay telemetry (`bucket_tps`, `output_tput`, ITL, spec acceptance)."""
    extra: dict = {}
    eff_spec = max(1, int(spec_tokens_per_req))
    buckets = bucket_tps_for_requests(requests, decode_tps, prefill_tps, spec_tokens_per_req=eff_spec)
    if buckets:
        extra["bucket_tps"] = buckets
    if requests:
        extra["effective_batch_tokens"] = len(requests) * eff_spec
    if decode_tps > 0 and math.isfinite(decode_tps):
        extra["output_tput"] = decode_tps
    extra.update(replay_itl_metrics(itl_samples_ms))
    if spec_metrics:
        for k in (
            "spec_accept_length",
            "spec_accept_rate",
            "spec_decode_acc_per_draft",
            "spec_decode_accepted_tokens",
            "spec_decode_num_drafts",
        ):
            v = spec_metrics.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                extra[k] = float(v)
    return extra


_borrower_phase: ContextVar[TierPhase | None] = ContextVar("kiln_borrower_phase", default=None)


@contextmanager
def evaluating_phase(phase: TierPhase):
    """Select a borrower's phase for one engine call, including calls on watchdog threads."""
    token = _borrower_phase.set(phase)
    try:
        yield
    finally:
        _borrower_phase.reset(token)


class Engine(abc.ABC):
    """One persistent engine == one measurement tier."""

    @property
    def assessment_phase(self) -> TierPhase:
        return _borrower_phase.get() or self.tier.phase

    @property
    def is_diffusion(self) -> bool:
        """Return True when this engine serves a Diffusion/Omni workload."""
        return False

    @abc.abstractmethod
    def start(self) -> None: ...

    @abc.abstractmethod
    def hot_reload(self, candidate_path: str) -> None:
        """Swap the model forward for the candidate in `candidate_path`, re-capture graphs."""

    @abc.abstractmethod
    def teardown_candidate(self) -> None:
        """Restore the baseline forward."""

    def teardown_candidate_lazy(self) -> None:
        """Restore baseline `.forward` without recapturing baseline CUDA graphs immediately."""
        self.teardown_candidate()

    def ensure_baseline(self) -> None:
        """Rebuild baseline CUDA graphs if a previous lazy teardown left them uncaptured."""
        return None

    def needs_baseline_rebuild(self) -> bool:
        """Return True when baseline `.forward` is restored but baseline CUDA graphs need recapture."""
        return False

    @abc.abstractmethod
    def measure(self, requests: list[Request], repeats: int, trace: bool) -> MeasureResult: ...

    def measure_more(self, requests: list[Request], repeats: int, trace: bool) -> MeasureResult:
        """Run additional decode repeats and/or kernel trace on an already-warmed candidate."""
        return self.measure(requests, repeats, trace)

    @abc.abstractmethod
    def greedy_outputs(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        """Greedy token ids, used for correctness checks."""

    def greedy_probe(
        self, prompts: list[list[int]], max_new_tokens: int
    ) -> tuple[list[list[int]], list[list[dict[int, float]]] | None]:
        """Return `(token_ids, per_step_logprobs)` when supported by the backend."""
        return self.greedy_outputs(prompts, max_new_tokens), None

    def extra_correctness_probe(
        self,
        prompts: list[list[int]],
        *,
        check_single_token: bool = True,
        check_sampled_speculative: bool = True,
        baseline_meta: dict | None = None,
        spec_probe_seed: int = 42,
    ) -> tuple[bool, str, dict]:
        """Optional backend-specific edge probes (e.g. T=1 single-token & sampled speculative smoke)."""
        return True, "", {}

    def is_alive(self) -> bool:
        """Return whether the backing engine/worker processes are healthy and alive."""
        return True

    def health_probe(self) -> bool:
        """Lightweight liveness/readiness health probe (defaults to `is_alive()`)."""
        return self.is_alive()

    def diffusion_probe(
        self,
        requests: Sequence[MediaRequest],
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic Diffusion/Omni correctness probe returning latents/frames/audio/controls."""
        return {}

    def capture_snapshots(self, snapshot_dir: str, m_buckets: list[int]) -> dict | None:
        """Optionally capture representative submodule tensor snapshots for `kiln micro`."""
        return None

    @abc.abstractmethod
    def shutdown(self) -> None: ...
