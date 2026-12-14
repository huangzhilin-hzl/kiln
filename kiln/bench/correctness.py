"""Correctness gate: LLM token/logprob/spec gates + Diffusion/Omni latent/video/audio gates."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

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


# --------------------------------------------------------------------------- Diffusion / Omni gates
_LAYOUT_CONTROL_KEYS: frozenset[str] = frozenset(
    {
        "layout",
        "parallel_layout",
        "sp_layout",
        "trajectory_layout",
        "tp",
        "tp_size",
        "sp",
        "sp_size",
        "ulysses_sp",
        "ring_sp",
        "cfg_p",
        "dp",
        "dp_size",
        "vae_tp",
        "offload_mode",
        "cross_layout",
        "engine",
        "backend",
    }
)


@dataclass
class MediaContract:
    """Expected structural metadata contract for generated video/audio media."""

    width: int
    height: int
    fps: float
    frames: int
    audio_sample_rate: int | None = None
    audio_channels: int | None = None


@dataclass
class DiffusionCorrectnessResult:
    """Structured result from Diffusion/Omni latent, video, and audio correctness gates."""

    ok: bool
    detail: str
    inconclusive: bool = False
    mode: str = "lossless"
    latent_cosine: float | None = None
    latent_rmse: float | None = None
    max_latent_abs_diff: float | None = None
    psnr_db: float | None = None
    ssim: float | None = None
    sharpness_ratio: float | None = None
    temporal_ratio: float | None = None
    luma_delta: float | None = None
    audio_snr_db: float | None = None
    audio_mel_l1: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _to_numpy_array(val: Any) -> np.ndarray:
    """Convert numpy arrays, Python sequences, or torch-like tensors to a NumPy ndarray."""
    if isinstance(val, np.ndarray):
        return val
    detach = getattr(val, "detach", None)
    if callable(detach):
        t = detach()
        cpu = getattr(t, "cpu", None)
        if callable(cpu):
            t = cpu()
        to_float = getattr(t, "float", None)
        if callable(to_float):
            try:
                t = to_float()
            except Exception:
                pass
        to_np = getattr(t, "numpy", None)
        if callable(to_np):
            return np.asarray(to_np())
    return np.asarray(val)


def _compare_controls(
    baseline_controls: Mapping[str, Any] | None,
    candidate_controls: Mapping[str, Any] | None,
) -> tuple[bool, bool, str, dict[str, Any]]:
    """Compare generation controls; returns `(matched, is_cross_layout, detail, diagnostics)`."""
    if baseline_controls is None and candidate_controls is None:
        return True, False, "", {}
    if baseline_controls is None or candidate_controls is None:
        return (
            False,
            False,
            "inconclusive: controls provided for only one side of comparison",
            {"control_mismatches": {"controls": (baseline_controls, candidate_controls)}},
        )

    mismatches: dict[str, tuple[Any, Any]] = {}
    layout_diffs: dict[str, tuple[Any, Any]] = {}
    is_cross_layout = bool(
        baseline_controls.get("cross_layout") or candidate_controls.get("cross_layout")
    )

    all_keys = sorted(set(baseline_controls.keys()) | set(candidate_controls.keys()))
    for key in all_keys:
        if key == "cross_layout":
            continue
        in_b = key in baseline_controls
        in_c = key in candidate_controls
        vb = baseline_controls.get(key)
        vc = candidate_controls.get(key)
        if key in _LAYOUT_CONTROL_KEYS:
            if in_b and in_c and vb != vc:
                is_cross_layout = True
                layout_diffs[key] = (vb, vc)
            continue
        if in_b != in_c:
            mismatches[key] = (vb, vc)
            continue
        if isinstance(vb, (int, float)) and isinstance(vc, (int, float)) and not isinstance(vb, bool) and not isinstance(vc, bool):
            if not math.isclose(float(vb), float(vc), rel_tol=1e-6, abs_tol=1e-6):
                mismatches[key] = (vb, vc)
        elif vb != vc:
            mismatches[key] = (vb, vc)

    diag: dict[str, Any] = {}
    if layout_diffs:
        diag["layout_diffs"] = layout_diffs
    if mismatches:
        diag["control_mismatches"] = mismatches
        summary = ", ".join(f"{k}: {v[1]!r} != {v[0]!r}" for k, v in mismatches.items())
        return False, is_cross_layout, f"inconclusive: mismatched controls ({summary})", diag
    return True, is_cross_layout, "", diag


def _coerce_media_contract(obj: MediaContract | Mapping[str, Any]) -> MediaContract:
    if isinstance(obj, MediaContract):
        return obj
    return MediaContract(
        width=int(obj["width"]),
        height=int(obj["height"]),
        fps=float(obj["fps"]),
        frames=int(obj["frames"]),
        audio_sample_rate=(
            int(obj["audio_sample_rate"]) if obj.get("audio_sample_rate") is not None else None
        ),
        audio_channels=(
            int(obj["audio_channels"]) if obj.get("audio_channels") is not None else None
        ),
    )


def _compare_media_contracts(
    baseline_contract: MediaContract | Mapping[str, Any] | None,
    candidate_contract: MediaContract | Mapping[str, Any] | None,
) -> tuple[bool, str, dict[str, Any]]:
    if baseline_contract is None:
        return True, "", {}
    if candidate_contract is None:
        return False, "media contract missing in candidate probe", {"contract_missing": True}
    try:
        bc = _coerce_media_contract(baseline_contract)
        cc = _coerce_media_contract(candidate_contract)
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"invalid media contract: {exc}", {}

    diffs: dict[str, tuple[Any, Any]] = {}
    for attr in ("width", "height", "frames", "audio_sample_rate", "audio_channels"):
        bv, cv = getattr(bc, attr), getattr(cc, attr)
        if bv != cv:
            diffs[attr] = (bv, cv)
    if not math.isclose(float(bc.fps), float(cc.fps), rel_tol=1e-3, abs_tol=1e-3):
        diffs["fps"] = (bc.fps, cc.fps)

    if diffs:
        summary = ", ".join(f"{k}: {v[1]} != {v[0]}" for k, v in diffs.items())
        return False, f"media contract mismatch ({summary})", {"contract_mismatches": diffs}
    return True, "", {}


def evaluate_latent_parity(
    baseline_latents: Any,
    candidate_latents: Any,
    cfg: CorrectnessConfig,
    *,
    allow_lossy: bool = False,
) -> DiffusionCorrectnessResult:
    """Compare baseline vs candidate diffusion latents (array or dict of named arrays).

    Guards against NaN/Inf, shape mismatches, and flat/zero-variance collapse in both
    lossless and lossy modes.
    """
    mode = "lossy" if allow_lossy else "lossless"
    if isinstance(baseline_latents, Mapping) != isinstance(candidate_latents, Mapping):
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail="latent structure mismatch (mapping vs array)",
        )

    if isinstance(baseline_latents, Mapping):
        base_map: dict[str, Any] = dict(baseline_latents)
        cand_map: dict[str, Any] = dict(candidate_latents)
        missing = sorted(set(base_map.keys()) - set(cand_map.keys()))
        if missing:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail=f"candidate missing latent key(s): {', '.join(missing)}",
                diagnostics={"missing_keys": missing},
            )
    else:
        base_map = {"latent": baseline_latents}
        cand_map = {"latent": candidate_latents}

    if not base_map:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail="inconclusive: empty latent map",
        )

    worst_cos = 1.0
    worst_rmse = 0.0
    worst_abs = 0.0
    per_key: dict[str, dict[str, float]] = {}
    failures: list[str] = []

    lossy_min_cos = min(float(cfg.min_latent_cosine), 0.85)

    for key in sorted(base_map.keys()):
        b_arr = _to_numpy_array(base_map[key]).astype(np.float64, copy=False)
        c_arr = _to_numpy_array(cand_map[key]).astype(np.float64, copy=False)
        if b_arr.size == 0 or c_arr.size == 0:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail=f"empty latent tensor for '{key}'",
            )
        if b_arr.shape != c_arr.shape:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail=f"latent shape mismatch for '{key}': {c_arr.shape} vs {b_arr.shape}",
            )
        if not np.all(np.isfinite(b_arr)):
            return DiffusionCorrectnessResult(
                ok=False,
                inconclusive=True,
                mode=mode,
                detail=f"inconclusive: baseline latent '{key}' contains NaN/Inf",
            )
        if not np.all(np.isfinite(c_arr)):
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail=f"candidate latent '{key}' contains NaN/Inf",
            )

        b_flat = b_arr.ravel()
        c_flat = c_arr.ravel()
        b_std = float(np.std(b_flat))
        c_std = float(np.std(c_flat))
        b_norm = float(np.linalg.norm(b_flat))
        c_norm = float(np.linalg.norm(c_flat))

        diff = c_flat - b_flat
        rmse = float(np.sqrt(np.mean(diff * diff)))
        max_abs = float(np.max(np.abs(diff)))

        if b_std >= 1e-6 and (c_std < 1e-7 or (c_std / b_std) < 1e-3):
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                latent_cosine=0.0,
                latent_rmse=rmse,
                max_latent_abs_diff=max_abs,
                detail=(
                    f"candidate latent '{key}' collapsed to near-constant / zero variance "
                    f"(std={c_std:.3e} vs baseline {b_std:.3e})"
                ),
                diagnostics={"collapsed_key": key, "baseline_std": b_std, "candidate_std": c_std},
            )

        if b_norm < 1e-12 and c_norm < 1e-12:
            cos = 1.0
        elif b_norm < 1e-12 or c_norm < 1e-12:
            cos = 0.0
        else:
            cos = float(np.clip(float(np.dot(b_flat, c_flat)) / (b_norm * c_norm), -1.0, 1.0))

        per_key[key] = {"cosine": cos, "rmse": rmse, "max_abs_diff": max_abs}
        worst_cos = min(worst_cos, cos)
        worst_rmse = max(worst_rmse, rmse)
        worst_abs = max(worst_abs, max_abs)

        if allow_lossy:
            if cos < lossy_min_cos:
                failures.append(f"{key} cosine {cos:.5f} < lossy floor {lossy_min_cos:.4f}")
        else:
            if cos < cfg.min_latent_cosine:
                failures.append(f"{key} cosine {cos:.5f} < min {cfg.min_latent_cosine}")
            if rmse > cfg.max_latent_rmse:
                failures.append(f"{key} rmse {rmse:.5f} > max {cfg.max_latent_rmse}")
            if max_abs > cfg.max_latent_abs_diff:
                failures.append(f"{key} max_abs {max_abs:.5f} > max {cfg.max_latent_abs_diff}")

    ok = len(failures) == 0
    summary = (
        f"latent cosine={worst_cos:.5f}, rmse={worst_rmse:.5f}, max_abs={worst_abs:.5f} ({mode})"
    )
    detail = summary if ok else f"{summary}; failed: {'; '.join(failures)}"
    return DiffusionCorrectnessResult(
        ok=ok,
        mode=mode,
        latent_cosine=worst_cos,
        latent_rmse=worst_rmse,
        max_latent_abs_diff=worst_abs,
        detail=detail,
        diagnostics={"per_key": per_key},
    )


def _normalize_video_frames_to_thwc(arr: np.ndarray) -> np.ndarray:
    """Normalize 2D/3D/4D/5D frame arrays into 4D `(T, H, W, C)` layout."""
    if arr.ndim == 2:
        return arr[None, :, :, None]
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            return arr[None, :, :, :]
        return arr[:, :, :, None]
    if arr.ndim == 4:
        if arr.shape[-1] in (1, 3, 4):
            return arr
        if arr.shape[1] in (1, 3, 4):
            return np.transpose(arr, (0, 2, 3, 1))
        return arr
    if arr.ndim == 5:
        if arr.shape[-1] in (1, 3, 4):
            b, t, h, w, c = arr.shape
            return arr.reshape(b * t, h, w, c)
        if arr.shape[1] in (1, 3, 4):
            trans = np.transpose(arr, (0, 2, 3, 4, 1))
            b, t, h, w, c = trans.shape
            return trans.reshape(b * t, h, w, c)
        if arr.shape[2] in (1, 3, 4):
            trans = np.transpose(arr, (0, 1, 3, 4, 2))
            b, t, h, w, c = trans.shape
            return trans.reshape(b * t, h, w, c)
        b, t, h, w, c = arr.shape
        return arr.reshape(b * t, h, w, c)
    raise ValueError(f"Unsupported video frame rank {arr.ndim}; expected 2D..5D")


def _scale_frames_to_255(
    b_raw: np.ndarray, c_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str]:
    """Scale both baseline and candidate frames onto `[0, 255]` based on baseline range."""
    b = b_raw.astype(np.float64, copy=False)
    c = c_raw.astype(np.float64, copy=False)
    if np.issubdtype(b_raw.dtype, np.floating):
        b_min = float(np.min(b))
        b_max = float(np.max(b))
        if b_min >= -1e-4 and b_max <= 1.0 + 1e-4:
            return b * 255.0, c * 255.0, "float_0_1"
        if b_min >= -1.0 - 1e-4 and b_max <= 1.0 + 1e-4 and b_min < -1e-4:
            return (b + 1.0) * 127.5, (c + 1.0) * 127.5, "float_m1_1"
        return b, c, "float_0_255"
    return b, c, "int_0_255"


def _frames_to_luma(frames_thwc_255: np.ndarray) -> np.ndarray:
    """Convert `(T, H, W, C)` in `[0, 255]` to ITU-R BT.709 luma `(T, H, W)`."""
    if frames_thwc_255.shape[-1] >= 3:
        return (
            0.2126 * frames_thwc_255[..., 0]
            + 0.7152 * frames_thwc_255[..., 1]
            + 0.0722 * frames_thwc_255[..., 2]
        )
    return frames_thwc_255[..., 0]


def _laplacian4_sharpness(luma_thw: np.ndarray) -> float:
    """Compute RMS 4-neighbor spatial Laplacian magnitude on decoded luma `(T, H, W)`."""
    _, h, w = luma_thw.shape
    if h < 3 or w < 3:
        return 0.0
    lap = (
        luma_thw[:, :-2, 1:-1]
        + luma_thw[:, 2:, 1:-1]
        + luma_thw[:, 1:-1, :-2]
        + luma_thw[:, 1:-1, 2:]
        - 4.0 * luma_thw[:, 1:-1, 1:-1]
    )
    return float(np.sqrt(np.mean(lap * lap)))


def _box_mean_2d(img_thw: np.ndarray, win: int) -> np.ndarray:
    """Exact separable box-filter mean over `(win, win)` windows on `(T, H, W)` via cumsum."""
    # Pad one zero row/col on the leading side of H and W for exact integral sums.
    t, h, w = img_thw.shape
    cs = np.zeros((t, h + 1, w + 1), dtype=np.float64)
    cs[:, 1:, 1:] = np.cumsum(np.cumsum(img_thw, axis=1), axis=2)
    sums = cs[:, win:, win:] - cs[:, :-win, win:] - cs[:, win:, :-win] + cs[:, :-win, :-win]
    return sums / float(win * win)


def _compute_ssim_luma(b_y: np.ndarray, c_y: np.ndarray, win_size: int = 7) -> float:
    """Compute pure-NumPy windowed (or global fallback) SSIM on `(T, H, W)` luma in `[0, 255]`."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    _, h, w = b_y.shape
    win = min(int(win_size), h, w)
    if win < 3:
        mu_x = np.mean(b_y, axis=(1, 2))
        mu_y = np.mean(c_y, axis=(1, 2))
        dx = b_y - mu_x[:, None, None]
        dy = c_y - mu_y[:, None, None]
        var_x = np.mean(dx * dx, axis=(1, 2))
        var_y = np.mean(dy * dy, axis=(1, 2))
        cov_xy = np.mean(dx * dy, axis=(1, 2))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
        return float(np.mean(num / den))

    mu_x = _box_mean_2d(b_y, win)
    mu_y = _box_mean_2d(c_y, win)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    var_x = np.maximum(_box_mean_2d(b_y * b_y, win) - mu_x2, 0.0)
    var_y = np.maximum(_box_mean_2d(c_y * c_y, win) - mu_y2, 0.0)
    cov_xy = _box_mean_2d(b_y * c_y, win) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * cov_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / den))


def evaluate_video_quality(
    baseline_frames: Any,
    candidate_frames: Any,
    cfg: CorrectnessConfig,
    *,
    matched_controls: Mapping[str, Any] | None = None,
    candidate_controls: Mapping[str, Any] | None = None,
    allow_lossy: bool = False,
) -> DiffusionCorrectnessResult:
    """Evaluate decoded video/image quality using pure-NumPy luma Laplacian, temporal, SSIM, and PSNR.

    - Lossless mode enforces SSIM (`min_ssim`), PSNR (`min_psnr_db`), and two-sided sharpness,
      temporal, and luma bounds.
    - Lossy (`allow_lossy=True`) or cross-layout trajectories enforce two-sided sharpness,
      temporal, and luma bounds plus `lossy_min_ssim` (PSNR is diagnostic only).
    - Mismatched controls or motionless/degenerate baseline references return
      `inconclusive=True, ok=False`.
    """
    ctrl_ok, is_cross_layout, ctrl_detail, ctrl_diag = _compare_controls(
        matched_controls, candidate_controls
    )
    mode = "lossy" if allow_lossy else ("cross_layout" if is_cross_layout else "lossless")
    if not ctrl_ok:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail=ctrl_detail,
            diagnostics=ctrl_diag,
        )

    b_raw = _to_numpy_array(baseline_frames)
    c_raw = _to_numpy_array(candidate_frames)
    if b_raw.size == 0 or c_raw.size == 0:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail="empty video frames array",
            diagnostics=ctrl_diag,
        )
    if b_raw.shape != c_raw.shape:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail=f"video frame shape/count mismatch: {c_raw.shape} vs {b_raw.shape}",
            diagnostics=ctrl_diag,
        )

    try:
        b_thwc = _normalize_video_frames_to_thwc(b_raw)
        c_thwc = _normalize_video_frames_to_thwc(c_raw)
    except ValueError as exc:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail=str(exc),
            diagnostics=ctrl_diag,
        )

    if not np.all(np.isfinite(b_thwc.astype(np.float64, copy=False))):
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail="inconclusive: baseline video frames contain NaN/Inf",
            diagnostics=ctrl_diag,
        )
    if not np.all(np.isfinite(c_thwc.astype(np.float64, copy=False))):
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail="candidate video frames contain NaN/Inf",
            diagnostics=ctrl_diag,
        )

    b_255, c_255, scale_tag = _scale_frames_to_255(b_thwc, c_thwc)
    b_y = _frames_to_luma(b_255)
    c_y = _frames_to_luma(c_255)
    num_frames, height, width = b_y.shape

    mse = float(np.mean((c_255 - b_255) ** 2))
    if mse <= (255.0 ** 2) / 1e10:
        psnr_db = 100.0
    else:
        psnr_db = min(100.0, 10.0 * math.log10((255.0 ** 2) / mse))

    ssim = _compute_ssim_luma(b_y, c_y)
    luma_delta = float(np.mean(c_y) - np.mean(b_y))

    b_sharp = _laplacian4_sharpness(b_y)
    c_sharp = _laplacian4_sharpness(c_y)

    b_temp: float | None = None
    c_temp: float | None = None
    temporal_ratio: float | None = None
    if num_frames >= 2:
        b_temp = float(np.mean(np.abs(np.diff(b_y, axis=0))))
        c_temp = float(np.mean(np.abs(np.diff(c_y, axis=0))))

    diag: dict[str, Any] = {
        **ctrl_diag,
        "scale": scale_tag,
        "frames": int(num_frames),
        "height": int(height),
        "width": int(width),
        "baseline_sharpness": b_sharp,
        "candidate_sharpness": c_sharp,
    }
    if b_temp is not None and c_temp is not None:
        diag["baseline_temporal"] = b_temp
        diag["candidate_temporal"] = c_temp

    if num_frames >= 2 and b_temp is not None and b_temp < 1e-3:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            psnr_db=psnr_db,
            ssim=ssim,
            sharpness_ratio=(c_sharp / b_sharp) if b_sharp >= 1e-4 else None,
            temporal_ratio=None,
            luma_delta=luma_delta,
            detail=f"inconclusive: motionless baseline reference (mean temporal delta {b_temp:.6f})",
            diagnostics=diag,
        )

    if height >= 3 and width >= 3 and b_sharp < 1e-4:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            psnr_db=psnr_db,
            ssim=ssim,
            sharpness_ratio=None,
            temporal_ratio=(c_temp / b_temp) if (b_temp is not None and b_temp >= 1e-3) else None,
            luma_delta=luma_delta,
            detail=f"inconclusive: flat/featureless baseline reference (sharpness {b_sharp:.6f})",
            diagnostics=diag,
        )

    sharpness_ratio = (c_sharp / b_sharp) if b_sharp >= 1e-4 else None
    if b_temp is not None and c_temp is not None and b_temp >= 1e-3:
        temporal_ratio = c_temp / b_temp

    failures: list[str] = []
    relaxed_mode = allow_lossy or is_cross_layout
    ssim_floor = float(cfg.lossy_min_ssim if relaxed_mode else cfg.min_ssim)
    if ssim < ssim_floor:
        failures.append(f"ssim {ssim:.4f} < min {ssim_floor:.4f}")
    if not relaxed_mode and psnr_db < cfg.min_psnr_db:
        failures.append(f"psnr {psnr_db:.2f}dB < min {cfg.min_psnr_db:.2f}dB")

    sharp_lo, sharp_hi = cfg.video_sharpness_ratio_bounds
    if sharpness_ratio is not None and not (sharp_lo <= sharpness_ratio <= sharp_hi):
        failures.append(
            f"sharpness_ratio {sharpness_ratio:.4f} outside [{sharp_lo}, {sharp_hi}]"
        )

    temp_lo, temp_hi = cfg.video_temporal_ratio_bounds
    if temporal_ratio is not None and not (temp_lo <= temporal_ratio <= temp_hi):
        failures.append(
            f"temporal_ratio {temporal_ratio:.4f} outside [{temp_lo}, {temp_hi}]"
        )

    luma_lo, luma_hi = cfg.video_luma_delta_bounds
    if not (luma_lo <= luma_delta <= luma_hi):
        failures.append(f"luma_delta {luma_delta:+.3f} outside [{luma_lo}, {luma_hi}]")

    ok = len(failures) == 0
    parts = [f"ssim={ssim:.4f}", f"psnr={psnr_db:.2f}dB", f"luma_delta={luma_delta:+.2f}"]
    if sharpness_ratio is not None:
        parts.append(f"sharpness_ratio={sharpness_ratio:.3f}")
    if temporal_ratio is not None:
        parts.append(f"temporal_ratio={temporal_ratio:.3f}")
    summary = f"video({mode}): {', '.join(parts)}"
    detail = summary if ok else f"{summary}; failed: {'; '.join(failures)}"
    return DiffusionCorrectnessResult(
        ok=ok,
        inconclusive=False,
        mode=mode,
        psnr_db=psnr_db,
        ssim=ssim,
        sharpness_ratio=sharpness_ratio,
        temporal_ratio=temporal_ratio,
        luma_delta=luma_delta,
        detail=detail,
        diagnostics=diag,
    )


def _mel_filterbank(n_fft: int, sample_rate: float, n_mels: int) -> np.ndarray:
    """Build a triangular Mel filterbank `(n_mels, n_fft // 2 + 1)` in pure NumPy."""
    n_bins = n_fft // 2 + 1
    fmin = 0.0
    fmax = sample_rate * 0.5
    mel_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    freqs = np.linspace(0.0, fmax, n_bins)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if right <= left:
            continue
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        weights = np.maximum(0.0, np.minimum(up, down))
        wsum = float(np.sum(weights))
        if wsum > 0.0:
            fb[m] = weights / wsum
        else:
            idx = int(np.argmin(np.abs(freqs - center)))
            fb[m, idx] = 1.0
    return fb


def _log_spectral_mel_l1(b_cn: np.ndarray, c_cn: np.ndarray, sample_rate: float = 24000.0) -> float:
    """Compute scale-invariant FFT-based framed log-Mel spectral L1 distance on `(C, N)` waveforms."""
    n_samples = b_cn.shape[1]
    if n_samples < 16:
        b_mag = np.abs(np.fft.rfft(b_cn, axis=-1))
        c_mag = np.abs(np.fft.rfft(c_cn, axis=-1))
        eps = 0.02 * max(float(np.max(b_mag)), 1e-6)
        return float(np.mean(np.abs(np.log(c_mag + eps) - np.log(b_mag + eps))))

    n_fft = 1024
    while n_fft > n_samples and n_fft > 32:
        n_fft //= 2
    n_fft = min(n_fft, n_samples)
    hop = max(1, n_fft // 4)
    window = np.hanning(n_fft).astype(np.float64)
    win_norm = max(0.5 * float(np.sum(window)), 1e-12)

    starts = range(0, n_samples - n_fft + 1, hop)
    b_frames = np.stack([b_cn[:, s : s + n_fft] * window for s in starts], axis=1)
    c_frames = np.stack([c_cn[:, s : s + n_fft] * window for s in starts], axis=1)

    b_mag = np.abs(np.fft.rfft(b_frames, axis=-1)) / win_norm
    c_mag = np.abs(np.fft.rfft(c_frames, axis=-1)) / win_norm

    n_bins = b_mag.shape[-1]
    if n_bins >= 16:
        n_mels = min(64, max(8, n_bins // 4))
        fb = _mel_filterbank(n_fft, sample_rate, n_mels)
        b_spec = np.matmul(b_mag, fb.T)
        c_spec = np.matmul(c_mag, fb.T)
    else:
        b_spec, c_spec = b_mag, c_mag

    eps = 0.02 * max(float(np.max(b_spec)), 1e-6)
    return float(np.mean(np.abs(np.log(c_spec + eps) - np.log(b_spec + eps))))


def evaluate_audio_quality(
    baseline_audio: Any,
    candidate_audio: Any,
    cfg: CorrectnessConfig,
    *,
    allow_lossy: bool = False,
    sample_rate: int | float = 24000,
) -> DiffusionCorrectnessResult:
    """Evaluate baseline vs candidate audio waveform parity, RMS floor, SNR (dB), and log-Mel L1."""
    mode = "lossy" if allow_lossy else "lossless"
    b_arr = _to_numpy_array(baseline_audio).astype(np.float64, copy=False)
    c_arr = _to_numpy_array(candidate_audio).astype(np.float64, copy=False)

    if b_arr.size == 0 or c_arr.size == 0:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail="empty audio waveform",
        )
    if b_arr.shape != c_arr.shape:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail=f"audio length/shape mismatch (possible truncation): {c_arr.shape} vs {b_arr.shape}",
        )
    if not np.all(np.isfinite(b_arr)):
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail="inconclusive: baseline audio contains NaN/Inf",
        )
    if not np.all(np.isfinite(c_arr)):
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            detail="candidate audio contains NaN/Inf",
        )

    b_rms = float(np.sqrt(np.mean(b_arr * b_arr)))
    c_rms = float(np.sqrt(np.mean(c_arr * c_arr)))
    diag = {"baseline_rms": b_rms, "candidate_rms": c_rms, "samples": int(b_arr.size)}

    if b_rms < cfg.min_audio_rms:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail=f"inconclusive: silent baseline audio (rms={b_rms:.3e} < {cfg.min_audio_rms:.3e})",
            diagnostics=diag,
        )
    if c_rms < cfg.min_audio_rms:
        return DiffusionCorrectnessResult(
            ok=False,
            mode=mode,
            audio_snr_db=None,
            detail=f"candidate audio collapsed to silence (rms={c_rms:.3e} < min {cfg.min_audio_rms:.3e})",
            diagnostics=diag,
        )

    sig_power = float(np.mean(b_arr * b_arr))
    noise_power = float(np.mean((c_arr - b_arr) ** 2))
    if noise_power <= sig_power * 1e-10:
        snr_db = 100.0
    else:
        snr_db = min(100.0, 10.0 * math.log10(sig_power / noise_power))

    if b_arr.ndim == 1:
        b_cn = b_arr[None, :]
        c_cn = c_arr[None, :]
    elif b_arr.ndim == 2:
        if b_arr.shape[0] > b_arr.shape[1]:
            b_cn, c_cn = b_arr.T, c_arr.T
        else:
            b_cn, c_cn = b_arr, c_arr
    else:
        b_cn = b_arr.reshape(-1, b_arr.shape[-1])
        c_cn = c_arr.reshape(-1, c_arr.shape[-1])

    mel_l1 = _log_spectral_mel_l1(b_cn, c_cn, sample_rate=float(sample_rate))

    min_snr = float(min(cfg.min_audio_snr_db, 10.0) if allow_lossy else cfg.min_audio_snr_db)
    max_mel = float(max(cfg.max_audio_mel_l1 * 2.0, 0.30) if allow_lossy else cfg.max_audio_mel_l1)

    failures: list[str] = []
    if snr_db < min_snr:
        failures.append(f"snr {snr_db:.2f}dB < min {min_snr:.2f}dB")
    if mel_l1 > max_mel:
        failures.append(f"mel_l1 {mel_l1:.4f} > max {max_mel:.4f}")

    ok = len(failures) == 0
    summary = f"audio({mode}): snr={snr_db:.2f}dB, mel_l1={mel_l1:.4f}, rms={c_rms:.4f}"
    detail = summary if ok else f"{summary}; failed: {'; '.join(failures)}"
    return DiffusionCorrectnessResult(
        ok=ok,
        mode=mode,
        audio_snr_db=snr_db,
        audio_mel_l1=mel_l1,
        detail=detail,
        diagnostics=diag,
    )


def evaluate_diffusion_correctness(
    baseline_probe: Mapping[str, Any],
    candidate_probe: Mapping[str, Any],
    cfg: CorrectnessConfig,
    *,
    allow_lossy: bool = False,
) -> DiffusionCorrectnessResult:
    """Unified Diffusion/Omni correctness dispatcher over latents, video_frames, audio, contract, controls."""
    eff_lossy = bool(allow_lossy or cfg.allow_lossy_diffusion)
    b_controls = baseline_probe.get("controls")
    c_controls = candidate_probe.get("controls")
    ctrl_ok, is_cross_layout, ctrl_detail, ctrl_diag = _compare_controls(b_controls, c_controls)
    mode = "lossy" if eff_lossy else ("cross_layout" if is_cross_layout else "lossless")
    if not ctrl_ok:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail=ctrl_detail,
            diagnostics=ctrl_diag,
        )

    contract_ok, contract_detail, contract_diag = _compare_media_contracts(
        baseline_probe.get("media_contract"),
        candidate_probe.get("media_contract"),
    )
    if not contract_ok:
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=False,
            mode=mode,
            detail=contract_detail,
            diagnostics={**ctrl_diag, **contract_diag},
        )

    has_latents = baseline_probe.get("latents") is not None
    has_video = baseline_probe.get("video_frames") is not None
    has_audio = baseline_probe.get("audio") is not None

    if not (has_latents or has_video or has_audio):
        if baseline_probe.get("media_contract") is not None:
            return DiffusionCorrectnessResult(
                ok=True,
                mode=mode,
                detail=f"media_contract matched ({mode})",
                diagnostics={**ctrl_diag, **contract_diag},
            )
        return DiffusionCorrectnessResult(
            ok=False,
            inconclusive=True,
            mode=mode,
            detail="inconclusive: baseline probe contains no latents, video_frames, or audio",
            diagnostics=ctrl_diag,
        )

    sub_results: list[DiffusionCorrectnessResult] = []
    details: list[str] = []
    diagnostics: dict[str, Any] = {**ctrl_diag, **contract_diag}

    latent_res: DiffusionCorrectnessResult | None = None
    video_res: DiffusionCorrectnessResult | None = None
    audio_res: DiffusionCorrectnessResult | None = None

    if has_latents:
        if candidate_probe.get("latents") is None:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail="candidate probe omitted latents",
                diagnostics=diagnostics,
            )
        latent_lossy = eff_lossy or (is_cross_layout and has_video)
        latent_res = evaluate_latent_parity(
            baseline_probe["latents"],
            candidate_probe["latents"],
            cfg,
            allow_lossy=latent_lossy,
        )
        sub_results.append(latent_res)
        details.append(latent_res.detail)
        diagnostics["latents"] = latent_res.diagnostics

    if has_video:
        if candidate_probe.get("video_frames") is None:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail="candidate probe omitted video_frames",
                diagnostics=diagnostics,
            )
        video_res = evaluate_video_quality(
            baseline_probe["video_frames"],
            candidate_probe["video_frames"],
            cfg,
            matched_controls=b_controls,
            candidate_controls=c_controls,
            allow_lossy=eff_lossy,
        )
        sub_results.append(video_res)
        details.append(video_res.detail)
        diagnostics["video"] = video_res.diagnostics

    if has_audio:
        if candidate_probe.get("audio") is None:
            return DiffusionCorrectnessResult(
                ok=False,
                mode=mode,
                detail="candidate probe omitted audio",
                diagnostics=diagnostics,
            )
        sr = 24000
        bc = baseline_probe.get("media_contract")
        if isinstance(bc, MediaContract) and bc.audio_sample_rate:
            sr = bc.audio_sample_rate
        elif isinstance(bc, Mapping) and bc.get("audio_sample_rate"):
            sr = int(bc["audio_sample_rate"])
        elif isinstance(b_controls, Mapping) and b_controls.get("audio_sample_rate"):
            sr = int(b_controls["audio_sample_rate"])
        audio_res = evaluate_audio_quality(
            baseline_probe["audio"],
            candidate_probe["audio"],
            cfg,
            allow_lossy=eff_lossy or is_cross_layout,
            sample_rate=sr,
        )
        sub_results.append(audio_res)
        details.append(audio_res.detail)
        diagnostics["audio"] = audio_res.diagnostics

    any_hard_fail = any((not r.ok) and (not r.inconclusive) for r in sub_results)
    any_inconclusive = any(r.inconclusive for r in sub_results)
    all_ok = all(r.ok for r in sub_results) and not any_inconclusive

    return DiffusionCorrectnessResult(
        ok=all_ok,
        inconclusive=any_inconclusive and not any_hard_fail,
        mode=mode,
        latent_cosine=latent_res.latent_cosine if latent_res else None,
        latent_rmse=latent_res.latent_rmse if latent_res else None,
        max_latent_abs_diff=latent_res.max_latent_abs_diff if latent_res else None,
        psnr_db=video_res.psnr_db if video_res else None,
        ssim=video_res.ssim if video_res else None,
        sharpness_ratio=video_res.sharpness_ratio if video_res else None,
        temporal_ratio=video_res.temporal_ratio if video_res else None,
        luma_delta=video_res.luma_delta if video_res else None,
        audio_snr_db=audio_res.audio_snr_db if audio_res else None,
        audio_mel_l1=audio_res.audio_mel_l1 if audio_res else None,
        detail="; ".join(d for d in details if d),
        diagnostics=diagnostics,
    )


def _parse_ffprobe_rate(rate_str: str | None) -> float | None:
    if not rate_str:
        return None
    s = str(rate_str).strip()
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den != 0 and math.isfinite(num / den):
                return num / den
        except ValueError:
            return None
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def inspect_media_file(path: str | Path) -> dict[str, Any] | None:
    """Best-effort `ffprobe` metadata and display-matrix inspection for a media file."""
    p = Path(path)
    if not p.is_file():
        return None
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(p),
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        payload = json.loads(proc.stdout)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}
    video_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    audio_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"),
        None,
    )

    out: dict[str, Any] = {
        "path": str(p),
        "format_name": fmt.get("format_name"),
        "duration_s": _parse_ffprobe_rate(fmt.get("duration")),
        "size_bytes": int(fmt["size"]) if str(fmt.get("size", "")).isdigit() else None,
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
    }

    if video_stream is not None:
        rotation: int | float | None = None
        display_matrix: str | None = None
        tags = video_stream.get("tags") or {}
        if isinstance(tags, dict) and tags.get("rotate") is not None:
            try:
                rotation = float(tags["rotate"])
            except (TypeError, ValueError):
                pass
        for sd in video_stream.get("side_data_list") or []:
            if not isinstance(sd, dict):
                continue
            sd_type = str(sd.get("side_data_type") or "").lower()
            if "display matrix" in sd_type or "displaymatrix" in sd_type:
                if sd.get("displaymatrix") is not None:
                    display_matrix = str(sd["displaymatrix"])
                if sd.get("rotation") is not None:
                    try:
                        rotation = float(sd["rotation"])
                    except (TypeError, ValueError):
                        pass
        nb_frames_raw = video_stream.get("nb_frames")
        nb_frames = int(nb_frames_raw) if str(nb_frames_raw or "").isdigit() else None
        out.update(
            {
                "width": int(video_stream["width"]) if video_stream.get("width") is not None else None,
                "height": int(video_stream["height"]) if video_stream.get("height") is not None else None,
                "video_codec": video_stream.get("codec_name"),
                "pix_fmt": video_stream.get("pix_fmt"),
                "fps": (
                    _parse_ffprobe_rate(video_stream.get("avg_frame_rate"))
                    or _parse_ffprobe_rate(video_stream.get("r_frame_rate"))
                ),
                "frames": nb_frames,
                "rotation": rotation,
                "display_matrix": display_matrix,
            }
        )

    if audio_stream is not None:
        sr_raw = audio_stream.get("sample_rate")
        ch_raw = audio_stream.get("channels")
        out.update(
            {
                "audio_codec": audio_stream.get("codec_name"),
                "audio_sample_rate": int(sr_raw) if str(sr_raw or "").isdigit() else None,
                "audio_channels": int(ch_raw) if str(ch_raw or "").isdigit() else None,
                "audio_duration_s": _parse_ffprobe_rate(audio_stream.get("duration")),
            }
        )

    return out
