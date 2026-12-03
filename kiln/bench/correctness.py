"""Correctness gate: candidate greedy outputs + optional logprob diff + speculative acceptance gate."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from kiln.config import CorrectnessConfig


@dataclass
class CorrectnessResult:
    ok: bool
    token_match: float
    detail: str
    max_logit_abs_diff: float | None = None


@dataclass
class SpecAcceptanceGateResult:
    ok: bool
    ratio: float | None = None
    baseline_accept_length: float | None = None
    candidate_accept_length: float | None = None
    min_ratio: float | None = None
    policy_exempt: bool = False
    detail: str = ""


def extract_spec_accept_length(extra: Mapping[str, Any] | None) -> float | None:
    """Extract mean accepted tokens per verify step (`tau >= 1.0`) from replay telemetry."""
    if not isinstance(extra, Mapping):
        return None
    val = extra.get("spec_accept_length")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) >= 1.0:
        return float(val)
    acc = extra.get("spec_decode_acc_per_draft")
    if isinstance(acc, (int, float)) and not isinstance(acc, bool) and math.isfinite(acc) and float(acc) >= 0.0:
        return 1.0 + float(acc)
    return None


def evaluate_spec_acceptance_gate(
    baseline_extra: Mapping[str, Any] | None,
    candidate_extra: Mapping[str, Any] | None,
    cfg: CorrectnessConfig,
    *,
    allow_spec_drop: bool = False,
) -> SpecAcceptanceGateResult:
    """Gate speculative acceptance length on fast/replay tiers to prevent silent drafter degradation.

    No-op when speculation is inactive on the baseline (`baseline_accept_length <= 1.05` or absent).
    Pure kernel/engine patches must preserve acceptance within `cfg.min_spec_accept_ratio` (default 0.90),
    whereas explicit `spec_policy` / `KILN_ALLOW_SPEC_DROP=True` candidates are bounded by the collapse
    floor `cfg.spec_policy_min_accept_ratio` (default 0.35).
    """
    base_len = extract_spec_accept_length(baseline_extra)
    cand_len = extract_spec_accept_length(candidate_extra)
    if base_len is None or cand_len is None or base_len <= 1.05:
        return SpecAcceptanceGateResult(
            ok=True,
            ratio=None,
            baseline_accept_length=base_len,
            candidate_accept_length=cand_len,
            min_ratio=None,
            policy_exempt=bool(allow_spec_drop),
            detail="",
        )
    min_ratio = float(cfg.spec_policy_min_accept_ratio if allow_spec_drop else cfg.min_spec_accept_ratio)
    ratio = cand_len / base_len
    collapsed_to_ar = base_len > 1.15 and cand_len <= 1.01
    if collapsed_to_ar or ratio < min_ratio:
        if allow_spec_drop:
            detail = (
                f"Speculative policy collapsed acceptance below floor: "
                f"accept_length={cand_len:.3f} vs baseline {base_len:.3f} "
                f"(ratio {ratio:.3f} < floor {min_ratio:.3f})"
            )
        else:
            detail = (
                f"Speculative acceptance degraded: accept_length={cand_len:.3f} "
                f"vs baseline {base_len:.3f} (ratio {ratio:.3f} < min {min_ratio:.3f}; "
                f"declare phase='spec_policy' or KILN_ALLOW_SPEC_DROP=True if intentional)"
            )
        return SpecAcceptanceGateResult(
            ok=False,
            ratio=ratio,
            baseline_accept_length=base_len,
            candidate_accept_length=cand_len,
            min_ratio=min_ratio,
            policy_exempt=bool(allow_spec_drop),
            detail=detail,
        )
    return SpecAcceptanceGateResult(
        ok=True,
        ratio=ratio,
        baseline_accept_length=base_len,
        candidate_accept_length=cand_len,
        min_ratio=min_ratio,
        policy_exempt=bool(allow_spec_drop),
        detail=f"spec accept_length {cand_len:.3f} vs baseline {base_len:.3f} (ratio {ratio:.3f})",
    )


def compare_tokens(baseline: list[list[int]], candidate: list[list[int]],
                   cfg: CorrectnessConfig) -> CorrectnessResult:
    if len(candidate) != len(baseline):
        return CorrectnessResult(False, 0.0,
                                 f"expected {len(baseline)} outputs, received {len(candidate)}")
    total = match = 0
    for b, c in zip(baseline, candidate):
        n = min(len(b), len(c))
        total += max(len(b), len(c))
        match += sum(1 for i in range(n) if b[i] == c[i])
    frac = match / total if total else 0.0
    ok = total > 0 and frac >= cfg.min_token_match
    return CorrectnessResult(ok=ok, token_match=frac,
                             detail=f"token match {frac:.4f} (min {cfg.min_token_match})")


def collect_probe_logprobs(
    sequences: list[list[dict[int, float]] | None],
) -> list[list[dict[int, float]]] | None:
    """Preserve missing sequences when the backend supplied logprobs for any prompt."""
    if all(seq is None for seq in sequences):
        return None
    return [seq if seq is not None else [] for seq in sequences]


def logprob_value(value) -> float:
    """Keep malformed engine values visible to the correctness gate."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def validate_probe_logprobs(
    tokens: list[list[int]], logprobs: list[list[dict[int, float]]] | None,
) -> str:
    if logprobs is None:
        return ""
    if len(tokens) != len(logprobs):
        return "logprob sequence count differs from the generated outputs"
    for seq, steps in zip(tokens, logprobs):
        if len(seq) != len(steps):
            return "logprob step count differs from the generated tokens"
        for token, step in zip(seq, steps):
            if token not in step:
                return "logprob missing for generated token"
            if any(not math.isfinite(logprob_value(v)) for v in step.values()):
                return "non-finite or non-numeric logprob detected"
    return ""


def compare_logprobs(
    baseline_logprobs: list[list[dict[int, float]]] | None,
    candidate_logprobs: list[list[dict[int, float]]] | None,
    cfg: CorrectnessConfig,
) -> tuple[bool, float | None, str]:
    """Compare per-step `{token_id: logprob}` dicts on matching tokens against `max_logit_abs_diff`."""
    if baseline_logprobs is None:
        return True, None, ""
    if candidate_logprobs is None:
        return False, None, "candidate omitted logprobs supplied by the baseline"
    if len(baseline_logprobs) != len(candidate_logprobs):
        return (
            False,
            None,
            f"logprob sequence count mismatch: {len(candidate_logprobs)} vs {len(baseline_logprobs)}",
        )

    max_diff = 0.0
    compared = 0
    for b_seq, c_seq in zip(baseline_logprobs, candidate_logprobs):
        if len(b_seq) != len(c_seq):
            return False, None, "logprob step count mismatch"
        for b_step, c_step in zip(b_seq, c_seq):
            if not b_step or not c_step:
                return False, None, "empty logprob step"
            for tid, b_val in b_step.items():
                if tid not in c_step:
                    continue
                try:
                    fb = float(b_val)
                    fc = float(c_step[tid])
                except (TypeError, ValueError):
                    return False, None, "non-numeric logprob detected"
                if not (math.isfinite(fb) and math.isfinite(fc)):
                    return False, None, "non-finite logprob detected"
                diff = abs(fb - fc)
                if diff > max_diff:
                    max_diff = diff
                compared += 1

    if compared == 0:
        return False, None, "no overlapping logprob values"
    ok = max_diff <= cfg.max_logit_abs_diff
    return ok, max_diff, f"max logit abs diff {max_diff:.4f} (max {cfg.max_logit_abs_diff})"


def evaluate_correctness(
    baseline_tokens: list[list[int]],
    candidate_tokens: list[list[int]],
    cfg: CorrectnessConfig,
    baseline_logprobs: list[list[dict[int, float]]] | None = None,
    candidate_logprobs: list[list[dict[int, float]]] | None = None,
) -> CorrectnessResult:
    """Evaluate greedy token overlap and, when available, per-step logprob magnitude drift."""
    tok = compare_tokens(baseline_tokens, candidate_tokens, cfg)
    for name, tokens, logprobs in (
        ("baseline", baseline_tokens, baseline_logprobs),
        ("candidate", candidate_tokens, candidate_logprobs),
    ):
        error = validate_probe_logprobs(tokens, logprobs)
        if error:
            return CorrectnessResult(False, tok.token_match, f"{tok.detail}; {name}: {error}")
    lp_ok, max_diff, lp_detail = compare_logprobs(baseline_logprobs, candidate_logprobs, cfg)
    ok = tok.ok and lp_ok
    detail = tok.detail if not lp_detail else f"{tok.detail}; {lp_detail}"
    return CorrectnessResult(
        ok=ok,
        token_match=tok.token_match,
        detail=detail,
        max_logit_abs_diff=max_diff,
    )
