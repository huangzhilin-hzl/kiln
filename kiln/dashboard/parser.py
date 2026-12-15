"""Pure parsing, timestamp reconstruction, topology extraction, and archive/Pareto helpers."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

from kiln.config import AgentConfig, DIFFUSION_ENGINE_KINDS, LOWER_IS_BETTER_METRICS

JID_HMS_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})-[0-9a-f]{4,}$")
KERNEL_ROW_RE = re.compile(
    r"^\s*([\d.]+)%\s+([\d.]+)\s*ms\s+x(\d+)\s+\[([^\]]+)\]\s+(.+?)\s*$"
)
TRACE_DIFF_ROW_RE = re.compile(
    r"^\s*delta\s+([+-]?[\d.]+)\s*ms\s+\(([+-]?\d+)\s+launches,\s*([^)]+)\)\s+(.+?)\s*$"
)
PD_LABEL_RE = re.compile(r"(?:^|[^a-z0-9])(\d+)p(\d+)d(?:[^a-z0-9]|$)", re.IGNORECASE)

LLM_REGIME_LABELS: dict[str, str] = {
    "decode_small": "M<=48",
    "decode_mid": "M=49..256",
    "decode_verify_65_128": "M=65..128",
    "prefill_large": "M>512",
}

PARETO_OBJECTIVES: tuple[tuple[str, bool], ...] = (
    ("speedup", False),
    ("active_decode_tps", False),
    ("output_tput", False),
    ("decode_tps", False),
    ("prefill_tps", False),
    ("interactivity_p90", False),
    ("itl_p50_ms", True),
    ("itl_p90_ms", True),
    ("ttft_p50_ms", True),
    ("e2e_latency_s", True),
    ("denoise_step_ms", True),
    ("fps", False),
    ("rtf", True),
    ("ssim", False),
)


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def parse_kernel_report(report: str | None) -> dict[str, Any] | None:
    """Parse structured metrics and kernel breakdowns from `Job.kernel_report` text."""
    if not report or not isinstance(report, str):
        return None

    trace_path: str | None = None
    kernels: list[dict[str, Any]] = []
    streams_bubbles: dict[str, Any] | None = None
    spec_stages: dict[str, Any] | None = None
    trace_diff_header: str | None = None
    trace_diff_deltas: list[dict[str, Any]] = []
    roofline_gap: dict[str, Any] | None = None
    spec_ceiling: dict[str, Any] | None = None
    hints: list[str] = []

    for raw_line in report.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("trace:"):
            trace_path = line.split(":", 1)[1].strip()
            continue

        m_k = KERNEL_ROW_RE.match(raw_line)
        if m_k:
            kernels.append({
                "pct": float(m_k.group(1)),
                "ms": float(m_k.group(2)),
                "launches": int(m_k.group(3)),
                "category": m_k.group(4).strip(),
                "name": m_k.group(5).strip(),
            })
            continue

        m_d = TRACE_DIFF_ROW_RE.match(raw_line)
        if m_d:
            trace_diff_deltas.append({
                "delta_ms": float(m_d.group(1)),
                "delta_launches": int(m_d.group(2)),
                "kind": m_d.group(3).strip(),
                "name": m_d.group(4).strip(),
            })
            continue

        if line.startswith("[Streams & Bubbles]"):
            body = line[len("[Streams & Bubbles]"):].strip()
            sb: dict[str, Any] = {}
            for key, pat in (
                ("streams", r"streams=(\d+)"),
                ("span_ms", r"span=([\d.]+)ms"),
                ("union_busy_ms", r"union_busy=([\d.]+)ms"),
                ("bubble_pct", r"bubble=([\d.]+)%"),
                ("overlap_pct", r"overlap=([\d.]+)%"),
                ("comm_contention_pct", r"comm_contention=([\d.]+)%"),
            ):
                m = re.search(pat, body)
                if m:
                    sb[key] = int(m.group(1)) if key == "streams" else float(m.group(1))
            if sb:
                streams_bubbles = sb
            continue

        if line.startswith("[Spec Stages]"):
            body = line[len("[Spec Stages]"):].strip()
            ss: dict[str, Any] = {}
            for stage in ("verify", "draft", "other"):
                m = re.search(
                    rf"{stage}=([\d.]+)ms\s*\(([\d.]+)%(?:,\s*x(\d+))?\)",
                    body,
                )
                if m:
                    ss[f"{stage}_ms"] = float(m.group(1))
                    ss[f"{stage}_pct"] = float(m.group(2))
                    if m.group(3):
                        ss[f"{stage}_launches"] = int(m.group(3))
            if ss:
                spec_stages = ss
            continue

        if line.startswith("[Trace Diff vs Baseline]"):
            trace_diff_header = line[len("[Trace Diff vs Baseline]"):].strip()
            continue

        if line.startswith("[Roofline Gap]"):
            body = line[len("[Roofline Gap]"):].strip()
            rg: dict[str, Any] = {"flags": []}
            m_hbm = re.search(
                r"decode_hbm=([\d.]+)/([\d.]+)\s*GB/s\s*\(([\d.]+)%(?:,\s*headroom\s*([\d.]+)%)?\)",
                body,
            )
            if m_hbm:
                rg["achieved_hbm_gbps"] = float(m_hbm.group(1))
                rg["peak_hbm_gbps"] = float(m_hbm.group(2))
                rg["hbm_pct"] = float(m_hbm.group(3))
                if m_hbm.group(4):
                    rg["headroom_pct"] = float(m_hbm.group(4))
            m_link = re.search(r"link_floor=([\d.]+)us", body)
            if m_link:
                rg["link_floor_us"] = float(m_link.group(1))
            m_flags = re.search(r"flags=([^\s|]+)", body)
            if m_flags:
                rg["flags"] = [f.strip() for f in m_flags.group(1).split(",") if f.strip()]
            roofline_gap = rg
            continue

        if line.startswith("[Spec Ceiling]"):
            body = line[len("[Spec Ceiling]"):].strip()
            sc: dict[str, Any] = {}
            for key, pat in (
                ("f_ceiling", r"F_ceiling=([\d.]+)x"),
                ("f_tau", r"F_tau=([\d.]+)x"),
                ("f_kernel", r"F_kernel=([\d.]+)x"),
                ("f_engine", r"F_engine=([\d.]+)x"),
            ):
                m = re.search(pat, body)
                if m:
                    sc[key] = float(m.group(1))
            m_tau = re.search(r"\[([\d.]+)/([\d.]+)\]", body)
            if m_tau:
                sc["tau"] = float(m_tau.group(1))
                sc["tau_best"] = float(m_tau.group(2))
            m_focus = re.search(r"focus=([A-Za-z0-9_-]+)", body)
            if m_focus:
                sc["focus"] = m_focus.group(1)
            if sc:
                spec_ceiling = sc
            continue

        if line.startswith("hint:"):
            hints.append(line[len("hint:"):].strip())

    # Aggregate category percentages for stacked breakdown bars.
    by_category: dict[str, dict[str, float]] = {}
    for k in kernels:
        cat = k["category"]
        entry = by_category.setdefault(cat, {"pct": 0.0, "ms": 0.0, "launches": 0})
        entry["pct"] = round(entry["pct"] + k["pct"], 2)
        entry["ms"] = round(entry["ms"] + k["ms"], 3)
        entry["launches"] += k["launches"]

    trace_diff_summary: dict[str, Any] | None = None
    if trace_diff_header:
        tds: dict[str, Any] = {}
        m_tot = re.search(
            r"total=([\d.]+)ms\s*\(delta\s*([+-]?[\d.]+)ms(?:\s*\(([\d.]+)x\))?\)",
            trace_diff_header,
        )
        if m_tot:
            after_ms = float(m_tot.group(1))
            delta_ms = float(m_tot.group(2))
            tds["total_after_ms"] = after_ms
            tds["total_delta_ms"] = delta_ms
            tds["total_before_ms"] = round(after_ms - delta_ms, 3)
            if m_tot.group(3):
                tds["total_ratio"] = float(m_tot.group(3))
        m_ub = re.search(
            r"union_busy=([\d.]+)ms\s*\(delta\s*([+-]?[\d.]+)ms\)",
            trace_diff_header,
        )
        if m_ub:
            after_ub = float(m_ub.group(1))
            delta_ub = float(m_ub.group(2))
            tds["union_busy_after_ms"] = after_ub
            tds["union_busy_delta_ms"] = delta_ub
            tds["union_busy_before_ms"] = round(after_ub - delta_ub, 3)
        m_ln = re.search(r"launches=(\d+)\s*\(delta\s*([+-]?\d+)\)", trace_diff_header)
        if m_ln:
            after_ln = int(m_ln.group(1))
            delta_ln = int(m_ln.group(2))
            tds["launches_after"] = after_ln
            tds["launches_delta"] = delta_ln
            tds["launches_before"] = after_ln - delta_ln
        m_bd = re.search(r"bubble_delta=([+-]?[\d.]+)%", trace_diff_header)
        if m_bd:
            tds["bubble_delta_pct"] = float(m_bd.group(1))
        if tds:
            trace_diff_summary = tds

    return {
        "trace_path": trace_path,
        "kernels": kernels,
        "by_category": by_category,
        "streams_bubbles": streams_bubbles,
        "spec_stages": spec_stages,
        "trace_diff": (
            {
                "header": trace_diff_header,
                "summary": trace_diff_summary,
                "deltas": trace_diff_deltas,
            }
            if (trace_diff_header or trace_diff_deltas)
            else None
        ),
        "roofline_gap": roofline_gap,
        "spec_ceiling": spec_ceiling,
        "hints": hints,
    }


def _jid_to_hms_seconds(jid: str) -> int | None:
    m = JID_HMS_RE.match(str(jid or ""))
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if hh >= 24 or mm >= 60 or ss >= 60:
        return None
    return hh * 3600 + mm * 60 + ss


def reconstruct_job_timestamps(
    jobs: list[dict[str, Any]],
    anchor_epochs: list[float] | None = None,
    fallback_epoch: float | None = None,
) -> None:
    """Infer monotonic `submitted_at` timestamps for archive-only jobs from `HHMMSS-<hex>` IDs."""
    if not jobs:
        return

    offsets: list[int] = []
    known_times: list[float] = []
    for j in jobs:
        ts = _safe_float(j.get("submitted_at"))
        fin = _safe_float(j.get("finished_at"))
        if ts and ts > 0:
            known_times.append(ts)
            hms = _jid_to_hms_seconds(j.get("id", ""))
            if hms is not None:
                # submitted_at = day*86400 + hms - utc_offset -> (submitted_at - hms) % 86400 == (-utc_offset) % 86400
                mod = (ts - hms) % 86400
                # Map mod into [-43200, 43200] rounded to 15 minutes.
                if mod > 43200:
                    mod -= 86400
                offsets.append(int(round(mod / 900.0)) * 900)
        elif fin and fin > 0:
            known_times.append(fin)

    for ae in (anchor_epochs or ()):
        f = _safe_float(ae)
        if f and f > 0:
            known_times.append(f)

    if offsets:
        offsets.sort()
        shift_s = offsets[len(offsets) // 2]
    else:
        # Default to local server timezone shift (submitted_at_utc = local_midnight_utc + hms)
        # Note: time.timezone is positive west of UTC, negative east of UTC (e.g. -28800 for UTC+8).
        shift_s = int(time.timezone) if abs(time.timezone) <= 50400 else -28800

    if known_times:
        t_min = min(known_times)
        t_max = max(known_times)
    else:
        fb = _safe_float(fallback_epoch) or time.time()
        t_min = fb - 43200.0
        t_max = fb

    # Base day index (in UTC days) around the run's start time.
    base_day = int((t_min - shift_s) // 86400)
    mid_ref = 0.5 * (t_min + t_max)

    # Check if job IDs span midnight without explicit known_times (only fallback).
    if not known_times:
        hms_vals = [h for j in jobs if (h := _jid_to_hms_seconds(j.get("id", ""))) is not None]
        has_late = any(h >= 18 * 3600 for h in hms_vals)
        has_early = any(h <= 12 * 3600 for h in hms_vals)
        if has_late and has_early:
            # Anchor early hours on fallback day, late hours on previous day.
            end_day = int((t_max - shift_s) // 86400)
            for j in jobs:
                if _safe_float(j.get("submitted_at")):
                    continue
                hms = _jid_to_hms_seconds(j.get("id", ""))
                if hms is None:
                    j["submitted_at"] = t_max
                    j["timestamp_inferred"] = True
                    continue
                day = end_day - 1 if hms >= 15 * 3600 else end_day
                j["submitted_at"] = float(day * 86400 + hms + shift_s)
                j["timestamp_inferred"] = True
            return

    for j in jobs:
        if _safe_float(j.get("submitted_at")):
            continue
        hms = _jid_to_hms_seconds(j.get("id", ""))
        if hms is None:
            j["submitted_at"] = _safe_float(j.get("finished_at")) or t_max
            j["timestamp_inferred"] = True
            continue
        # Evaluate candidate epochs across adjacent days to preserve overnight continuity.
        best_cand: float | None = None
        best_score: float = float("inf")
        for day_delta in (-1, 0, 1, 2):
            cand = float((base_day + day_delta) * 86400 + hms + shift_s)
            if t_min - 7200.0 <= cand <= t_max + 7200.0:
                dist = 0.0
            elif cand < t_min - 7200.0:
                dist = (t_min - 7200.0) - cand
            else:
                dist = cand - (t_max + 7200.0)
            tie = abs(cand - mid_ref) * 1e-6
            score = dist + tie
            if score < best_score:
                best_score = score
                best_cand = cand
        j["submitted_at"] = best_cand if best_cand is not None else t_max
        j["timestamp_inferred"] = True


def _infer_chip_name(run_name: str, cfg: dict[str, Any] | None, hw: dict[str, Any] | None) -> str | None:
    if isinstance(hw, dict):
        topo = hw.get("topology")
        if isinstance(topo, dict) and topo.get("device_name"):
            return str(topo["device_name"])
    hay = f"{run_name} {(cfg or {}).get('name', '')}".lower()
    if "b300" in hay:
        return "NVIDIA B300"
    if "b200" in hay:
        return "NVIDIA B200"
    if "h20-3e" in hay or "h20_3e" in hay or "h20" in hay:
        return "NVIDIA H20-3e"
    if "h200" in hay:
        return "NVIDIA H200"
    if "h100" in hay:
        return "NVIDIA H100"
    if "mock" in hay:
        return "CPU Mock"
    return None


def extract_topology_summary(
    run_name: str,
    cfg: dict[str, Any] | None,
    jobs: list[dict[str, Any]],
    status: dict[str, Any] | None = None,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract normalized LLM / PD disaggregation topology, tiers, and engine parameters."""
    cfg = cfg if isinstance(cfg, dict) else {}
    engine = cfg.get("engine") if isinstance(cfg.get("engine"), dict) else {}
    extra_args = engine.get("extra_args") if isinstance(engine.get("extra_args"), dict) else {}
    raw_tiers = cfg.get("tiers") if isinstance(cfg.get("tiers"), list) else []

    engine_kind = str(engine.get("kind") or "")
    tier_kinds = [str(t.get("engine_kind") or engine_kind) for t in raw_tiers if isinstance(t, dict)]

    # Determine workload kind (LLM vs Diffusion).
    is_diffusion = engine_kind in DIFFUSION_ENGINE_KINDS or any(
        k in DIFFUSION_ENGINE_KINDS for k in tier_kinds
    )
    if not is_diffusion and jobs:
        has_diff_metric = any(
            j.get("e2e_latency_s") is not None or j.get("ssim") is not None
            for j in jobs
        )
        has_llm_metric = any(
            j.get("decode_tps") is not None or j.get("prefill_tps") is not None
            for j in jobs
        )
        if has_diff_metric and not has_llm_metric:
            is_diffusion = True
    if not is_diffusion and any(tok in run_name.lower() for tok in ("minimax-h3", "diffusion", "vllm-omni")):
        is_diffusion = True

    model_path = str(engine.get("model") or "")
    model_short = Path(model_path).name if model_path else run_name

    # Quantization / Attention / MoE backends.
    quantization = extra_args.get("quantization") or extra_args.get("load_format")
    if not quantization and "fp8" in (model_path + " " + run_name).lower():
        quantization = "fp8"
    kv_cache_dtype = extra_args.get("kv_cache_dtype")
    attention_backend = (
        extra_args.get("attention_backend")
        or extra_args.get("dsa_decode_backend")
        or extra_args.get("diffusion_attention_backend")
    )
    moe_backend = (
        extra_args.get("moe_runner_backend")
        or extra_args.get("moe_a2a_backend")
    )

    # Speculative decoding summary (vLLM or SGLang).
    spec_info: dict[str, Any] | None = None
    if isinstance(extra_args.get("speculative_config"), dict):
        sc = extra_args["speculative_config"]
        spec_info = {
            "method": sc.get("method") or sc.get("speculative_algorithm"),
            "num_steps": sc.get("num_speculative_tokens") or sc.get("num_steps"),
            "num_draft_tokens": sc.get("num_draft_tokens") or sc.get("num_speculative_tokens"),
            "topk": sc.get("eagle_topk") or sc.get("topk"),
            "draft_model": Path(str(sc["model"])).name if sc.get("model") else None,
        }
    elif extra_args.get("speculative_algorithm"):
        draft_p = extra_args.get("speculative_draft_model_path")
        spec_info = {
            "method": extra_args.get("speculative_algorithm"),
            "num_steps": extra_args.get("speculative_num_steps"),
            "num_draft_tokens": extra_args.get("speculative_num_draft_tokens"),
            "topk": extra_args.get("speculative_eagle_topk"),
            "draft_model": Path(str(draft_p)).name if draft_p else None,
        }
    elif "dspark" in run_name.lower():
        spec_info = {"method": "DSpark", "num_steps": None, "num_draft_tokens": None, "topk": None, "draft_model": None}

    # Build normalized tier list.
    status_tiers = {
        str(t.get("tier")): t
        for t in ((status or {}).get("tiers") or ())
        if isinstance(t, dict) and t.get("tier")
    }
    tiers_summary: list[dict[str, Any]] = []
    pd_block: dict[str, Any] | None = None
    prefill_tier_cfg: dict[str, Any] | None = None
    decode_tier_cfg: dict[str, Any] | None = None

    for t in raw_tiers:
        if not isinstance(t, dict):
            continue
        tname = str(t.get("name") or "fast")
        phase = str(t.get("phase") or "both")
        tkind = str(t.get("engine_kind") or engine_kind or "unknown")
        if t.get("pd") and isinstance(t["pd"], dict):
            pd_block = t["pd"]
        if phase == "prefill" or "prefill" in tname:
            prefill_tier_cfg = t
        if phase == "decode" or "decode" in tname:
            decode_tier_cfg = t
        ax = t.get("agentx") if isinstance(t.get("agentx"), dict) else None
        st = status_tiers.get(tname, {})
        tiers_summary.append({
            "name": tname,
            "phase": phase,
            "metric": t.get("metric") or st.get("metric") or ("e2e_latency_s" if is_diffusion else "decode_tps"),
            "engine_kind": tkind,
            "share_engine": t.get("share_engine"),
            "gpus": list(t.get("gpus") or ()),
            "port": t.get("port"),
            "max_requests": t.get("max_requests"),
            "repeats": t.get("repeats"),
            "screen_repeats": t.get("screen_repeats"),
            "screen_min_speedup": t.get("screen_min_speedup"),
            "trace_kernels": bool(t.get("trace_kernels", False)),
            "timeout_s": t.get("timeout_s"),
            "has_agentx": ax is not None,
            "agentx_concurrency": ax.get("concurrency") if ax else None,
            "agentx_duration_s": ax.get("benchmark_duration_s") if ax else None,
            "engine_overrides": t.get("engine_overrides") if isinstance(t.get("engine_overrides"), dict) else {},
            "ready": st.get("ready"),
            "mode": st.get("mode"),
            "baseline_decode_tps": st.get("baseline_decode_tps"),
            "queue_depth": st.get("queue_depth"),
            "boot_id": st.get("boot_id"),
            "crashes": st.get("crashes"),
        })

    # If config had no tiers, derive from status or jobs.
    if not tiers_summary:
        seen_tiers = list(status_tiers.keys())
        for j in jobs:
            tn = str(j.get("tier") or "fast")
            if tn not in seen_tiers:
                seen_tiers.append(tn)
        for tn in seen_tiers:
            st = status_tiers.get(tn, {})
            tiers_summary.append({
                "name": tn,
                "phase": st.get("phase") or ("prefill" if "prefill" in tn else ("decode" if "decode" in tn else "both")),
                "metric": st.get("metric") or ("e2e_latency_s" if is_diffusion else "decode_tps"),
                "engine_kind": engine_kind or "sglang_server",
                "share_engine": None,
                "gpus": [],
                "port": None,
                "max_requests": None,
                "repeats": None,
                "screen_repeats": None,
                "screen_min_speedup": None,
                "trace_kernels": None,
                "timeout_s": None,
                "has_agentx": tn == "slow",
                "agentx_concurrency": None,
                "agentx_duration_s": None,
                "engine_overrides": {},
                "ready": st.get("ready"),
                "mode": st.get("mode"),
                "baseline_decode_tps": st.get("baseline_decode_tps"),
                "queue_depth": st.get("queue_depth"),
                "boot_id": st.get("boot_id"),
                "crashes": st.get("crashes"),
            })

    # Detect PD Disaggregation details from config `pd`, jobs `extra.pd_topology`, or name pattern (`4P1D`, `3P2D`).
    job_pd_topo: dict[str, Any] | None = None
    for j in jobs:
        ex = j.get("extra") if isinstance(j.get("extra"), dict) else {}
        if isinstance(ex.get("pd_topology"), dict):
            job_pd_topo = ex["pd_topology"]
            break

    m_pd_name = PD_LABEL_RE.search(f"{run_name} {cfg.get('name', '')}")
    is_pd_disagg = bool(
        pd_block
        or job_pd_topo
        or any(t["engine_kind"] == "sglang_pd_server" for t in tiers_summary)
        or (prefill_tier_cfg is not None and decode_tier_cfg is not None)
        or m_pd_name is not None
    )

    pd_details: dict[str, Any] | None = None
    if is_pd_disagg:
        tp_base = _safe_int(engine.get("tensor_parallel_size")) or 8
        p_nodes = (
            len(pd_block.get("prefill") or ())
            if isinstance(pd_block, dict) and pd_block.get("prefill")
            else (
                int(m_pd_name.group(1))
                if m_pd_name
                else (_safe_int((job_pd_topo or {}).get("prefill_instances")) or 1)
            )
        )
        d_nodes = (
            len(pd_block.get("decode") or ())
            if isinstance(pd_block, dict) and pd_block.get("decode")
            else (
                int(m_pd_name.group(2))
                if m_pd_name
                else (_safe_int((job_pd_topo or {}).get("decode_instances")) or 1)
            )
        )
        p_ov = (prefill_tier_cfg or {}).get("engine_overrides") or {}
        d_ov = (decode_tier_cfg or {}).get("engine_overrides") or {}
        if isinstance(pd_block, dict):
            if pd_block.get("prefill") and isinstance(pd_block["prefill"][0], dict):
                p_ov = {**p_ov, **(pd_block["prefill"][0].get("engine_overrides") or {})}
            if pd_block.get("decode") and isinstance(pd_block["decode"][0], dict):
                d_ov = {**d_ov, **(pd_block["decode"][0].get("engine_overrides") or {})}

        p_tp = _safe_int(p_ov.get("tp_size")) or tp_base
        p_cp = _safe_int(p_ov.get("attn_cp_size")) or (p_tp if p_ov.get("enable_prefill_cp") else 1)
        d_tp = _safe_int(d_ov.get("tp_size")) or tp_base
        d_dp = _safe_int(d_ov.get("attn_dp_size")) or _safe_int(d_ov.get("dp_size")) or 1
        d_ep = _safe_int(d_ov.get("ep_size")) or _safe_int(extra_args.get("ep_size")) or 1

        # Compute total cluster GPUs across PD nodes.
        p_gpus_per = (
            _safe_int((pd_block.get("prefill") or [{}])[0].get("num_gpus"))
            if isinstance(pd_block, dict) and pd_block.get("prefill")
            else None
        ) or p_tp
        d_gpus_per = (
            _safe_int((pd_block.get("decode") or [{}])[0].get("num_gpus"))
            if isinstance(pd_block, dict) and pd_block.get("decode")
            else None
        ) or d_tp

        transfer_backend = (
            (pd_block or {}).get("transfer_backend")
            or (job_pd_topo or {}).get("transfer_backend")
            or "mooncake"
        )
        router_policy = (pd_block or {}).get("router_policy") or "round_robin"
        eval_label = f"{p_nodes}P{d_nodes}D"
        target_label = f"{int(m_pd_name.group(1))}P{int(m_pd_name.group(2))}D" if m_pd_name else eval_label
        pd_details = {
            "label": target_label if target_label != eval_label else eval_label,
            "eval_label": eval_label,
            "target_label": target_label,
            "transfer_backend": transfer_backend,
            "ib_device": (pd_block or {}).get("ib_device"),
            "router_policy": router_policy,
            "router_url": (pd_block or {}).get("router_url") or (job_pd_topo or {}).get("router_url"),
            "prefill_nodes": p_nodes,
            "decode_nodes": d_nodes,
            "prefill_gpus_per_node": p_gpus_per,
            "decode_gpus_per_node": d_gpus_per,
            "prefill_total_gpus": p_nodes * p_gpus_per,
            "decode_total_gpus": d_nodes * d_gpus_per,
            "total_gpus": p_nodes * p_gpus_per + d_nodes * d_gpus_per,
            "eval_pd_topology": job_pd_topo,
            "prefill_tp": p_tp,
            "prefill_cp": p_cp,
            "decode_tp": d_tp,
            "decode_dp": d_dp,
            "decode_ep": d_ep,
            "chunked_prefill_size": p_ov.get("chunked_prefill_size") or extra_args.get("chunked_prefill_size"),
            "cuda_graph_max_bs": d_ov.get("cuda_graph_max_bs_decode") or d_ov.get("cuda_graph_max_bs") or extra_args.get("max_cudagraph_capture_size"),
            "hicache_enabled": bool(p_ov.get("enable_hierarchical_cache") or p_ov.get("hicache_ratio") or p_ov.get("radix_eviction_policy")),
            "kv_sharding": bool(p_ov.get("enable_kv_cache_sharding")),
            "dp_lm_head": bool(d_ov.get("enable_dp_lm_head")),
            "max_running_prefill": p_ov.get("max_running_requests"),
            "max_running_decode": d_ov.get("max_running_requests"),
        }

    return {
        "workload_kind": "diffusion" if is_diffusion else "llm",
        "engine_kind": engine_kind or (tiers_summary[0]["engine_kind"] if tiers_summary else "unknown"),
        "model": model_path,
        "model_short": model_short,
        "chip": _infer_chip_name(run_name, cfg, hw),
        "tensor_parallel_size": _safe_int(engine.get("tensor_parallel_size")),
        "max_model_len": _safe_int(engine.get("max_model_len")),
        "quantization": quantization,
        "kv_cache_dtype": kv_cache_dtype,
        "attention_backend": attention_backend,
        "moe_backend": moe_backend,
        "speculative": spec_info,
        "is_pd_disagg": is_pd_disagg,
        "pd": pd_details,
        "tiers": tiers_summary,
        "correctness": cfg.get("correctness") if isinstance(cfg.get("correctness"), dict) else {},
        "agents": cfg.get("agents") if isinstance(cfg.get("agents"), dict) else {},
        "lower_is_better_metrics": sorted(LOWER_IS_BETTER_METRICS),
    }


def _job_metric_value(job: dict[str, Any], key: str) -> float | None:
    if key in LLM_REGIME_LABELS:
        bs = job.get("bucket_speedups")
        if isinstance(bs, dict):
            return _safe_float(bs.get(key))
        return None
    v = _safe_float(job.get(key))
    if v is not None:
        return v
    ex = job.get("extra") if isinstance(job.get("extra"), dict) else {}
    return _safe_float(ex.get(key))


def compute_pareto_frontier_ids(done_jobs: list[dict[str, Any]]) -> list[str]:
    """Return non-dominated job IDs across available throughput/latency objectives."""
    if not done_jobs:
        return []
    vecs: dict[str, dict[str, float]] = {}
    for j in done_jobs:
        v: dict[str, float] = {}
        for key, _asc in PARETO_OBJECTIVES:
            val = _job_metric_value(j, key)
            if val is not None:
                v[key] = val
        vecs[j["id"]] = v

    frontier: list[str] = []
    for cand in done_jobs:
        cid = cand["id"]
        vc = vecs[cid]
        if not vc:
            continue
        dominated = False
        for other in done_jobs:
            oid = other["id"]
            if oid == cid:
                continue
            vo = vecs[oid]
            shared = [k for k in vc if k in vo]
            if not shared:
                continue
            all_ge = True
            strictly_better = False
            for key, asc in PARETO_OBJECTIVES:
                if key not in vc or key not in vo:
                    continue
                c_val, o_val = vc[key], vo[key]
                if asc:
                    if o_val > c_val + 1e-12:
                        all_ge = False
                        break
                    if o_val < c_val - 1e-12:
                        strictly_better = True
                else:
                    if o_val < c_val - 1e-12:
                        all_ge = False
                        break
                    if o_val > c_val + 1e-12:
                        strictly_better = True
            if all_ge and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cid)
    return frontier


def compute_archive_and_pareto(
    jobs: list[dict[str, Any]],
    tier: str | None = None,
    k: int = 3,
) -> tuple[dict[str, Any], list[str]]:
    """Build multi-island archive & Pareto frontier IDs directly from normalized job dicts."""
    done = [
        j for j in jobs
        if j.get("status") == "done" and (tier is None or j.get("tier") == tier)
    ]

    def _top_by(pool: list[dict[str, Any]], metric_key: str) -> list[dict[str, Any]]:
        scored: list[tuple[float, float, dict[str, Any]]] = []
        for j in pool:
            val = _job_metric_value(j, metric_key)
            if val is not None:
                ts = _safe_float(j.get("submitted_at")) or 0.0
                scored.append((val, ts, j))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:k]]

    overall = _top_by(done, "speedup")
    island_leaders: dict[str, list[str]] = {}
    by_id = {j["id"]: j for j in done}
    if overall:
        island_leaders.setdefault(overall[0]["id"], []).append("overall")

    regimes: dict[str, dict[str, Any]] = {}
    for rkey, rlabel in LLM_REGIME_LABELS.items():
        top_r = _top_by(done, rkey)
        if top_r:
            island_leaders.setdefault(top_r[0]["id"], []).append(f"regime:{rkey}")
        regimes[rkey] = {"label": rlabel, "top": top_r}

    all_tags = sorted({t for j in done for t in (j.get("tags") or ()) if isinstance(t, str)})
    submodules: dict[str, list[dict[str, Any]]] = {}

    # Collect all regime keys (canonical LLM regimes + any dynamic bucket keys present in jobs).
    regime_keys = list(LLM_REGIME_LABELS.keys())
    for j in done:
        bs = j.get("bucket_speedups")
        if isinstance(bs, dict):
            for rk in bs:
                if str(rk) not in regime_keys:
                    regime_keys.append(str(rk))

    tag_regime_matrix: dict[str, dict[str, Any]] = {}
    for tag in all_tags:
        pool = [j for j in done if tag in (j.get("tags") or ())]
        top_t = _top_by(pool, "speedup")
        if top_t:
            island_leaders.setdefault(top_t[0]["id"], []).append(f"submodule:{tag}")
        submodules[tag] = top_t

        # Full-pool (tag, regime) specialist winners (never truncated to Overall top-k).
        ov_top = top_t[0] if top_t else None
        reg_map: dict[str, dict[str, Any] | None] = {}
        for rkey in regime_keys:
            best_j: dict[str, Any] | None = None
            best_v: float | None = None
            measured = 0
            for j in pool:
                bs = j.get("bucket_speedups")
                val = _safe_float(bs.get(rkey)) if isinstance(bs, dict) else None
                if val is not None:
                    measured += 1
                    if best_v is None or val > best_v:
                        best_v = val
                        best_j = j
            if best_j is not None and best_v is not None:
                reg_map[rkey] = {
                    "id": best_j["id"],
                    "agent": best_j.get("agent"),
                    "speedup": round(best_v, 4),
                    "overall_speedup": _safe_float(best_j.get("speedup")),
                    "measured_jobs": measured,
                }
            else:
                reg_map[rkey] = None

        tag_regime_matrix[tag] = {
            "eligible_jobs": len(pool),
            "overall": (
                {
                    "id": ov_top["id"],
                    "agent": ov_top.get("agent"),
                    "speedup": round(_safe_float(ov_top.get("speedup")) or 0.0, 4),
                }
                if ov_top is not None and _safe_float(ov_top.get("speedup")) is not None
                else None
            ),
            "regimes": reg_map,
        }

    stepping_stones: list[dict[str, Any]] = []
    for jid, islands in island_leaders.items():
        row = dict(by_id[jid])
        row["islands"] = islands
        stepping_stones.append(row)
    stepping_stones.sort(
        key=lambda r: (len(r["islands"]), _safe_float(r.get("speedup")) or 0.0),
        reverse=True,
    )

    archive = {
        "tier": tier or "all",
        "total_done": len(done),
        "overall": overall,
        "regimes": regimes,
        "submodules": submodules,
        "tag_regime_matrix": tag_regime_matrix,
        "stepping_stones": stepping_stones[:24],
        "merge_suggestions": [],
        "pd_pair_suggestions": [],
    }
    pareto_ids = compute_pareto_frontier_ids(done)
    return archive, pareto_ids


AGENT_SLOT_NAME_RE = re.compile(r"^agent_(\d+)$")
EFFORT_ARGV_RE = re.compile(r"model_reasoning_effort\s*=\s*['\"]?([a-zA-Z0-9_-]+)['\"]?")
MODEL_EFFORT_SUFFIX_RE = re.compile(
    r"^(.*?)[-_](minimal|low|medium|high|xhigh|ultra|max)$", re.IGNORECASE
)
MODEL_FAMILY_PREFIX_RE = re.compile(
    r"^(?:gemini-[\d.]+-|gpt-[\d.]+-|claude-|o\d+-)", re.IGNORECASE
)

NON_SLOT_AGENT_META: dict[str, tuple[str, str, str, str]] = {
    "verifier": ("verifier", "verifier", "Verifier · 终选复验", "独立验证与终选合流复验任务"),
    "infra": ("system", "infra", "Infra · 基线/基础设施", "基础设施或参考基线任务"),
    "infra-keepalive": ("system", "infra", "Infra · 保活探测", "集群服务保活与健康探测任务"),
    "infra-recovery": ("system", "infra", "Infra · 故障恢复", "引擎重启或故障恢复校验任务"),
    "baseline": ("system", "baseline", "Baseline · 参考基线", "未打补丁的参考基线评测"),
    "auto_promoter": ("system", "promoter", "Auto-Promoter · 自动晋级", "Fast → Slow 自动晋级评测任务"),
    "human": ("human", "human", "Human · 人工提交", "人工手动提交的候选任务"),
}


def _extract_reasoning_effort(argv: list[str], model: str | None) -> tuple[str | None, str | None]:
    """Return `(base_model, reasoning_effort)` extracted from model suffix or CLI argv."""
    base_model = model.strip() if isinstance(model, str) and model.strip() else None
    effort: str | None = None
    if base_model:
        m_suf = MODEL_EFFORT_SUFFIX_RE.match(base_model)
        if m_suf and m_suf.group(1):
            effort = m_suf.group(2).lower()
            base_model = m_suf.group(1)

    if effort is None:
        for idx, tok in enumerate(argv):
            m = EFFORT_ARGV_RE.search(tok)
            if m:
                effort = m.group(1).lower()
                break
            if tok in ("--reasoning-effort", "--reasoning_effort") and idx + 1 < len(argv):
                effort = argv[idx + 1].strip().lower()
                break
            if tok.startswith(("--reasoning-effort=", "--reasoning_effort=")):
                effort = tok.split("=", 1)[1].strip().strip("'\"").lower()
                break

    return base_model, effort


def _short_model_name(base_model: str | None) -> str:
    if not base_model:
        return ""
    stripped = MODEL_FAMILY_PREFIX_RE.sub("", base_model).strip("-_ ")
    candidate = stripped if len(stripped) >= 2 else base_model
    return candidate[:16]


def extract_agent_profiles(
    cfg: dict[str, Any] | None,
    jobs: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve per-agent model, reasoning effort, provider, and role metadata for dashboard display."""
    profiles: dict[str, dict[str, Any]] = {}
    seen_agents: set[str] = {
        str(j["agent"]) for j in (jobs or ()) if isinstance(j, dict) and j.get("agent")
    }

    raw_agents = cfg.get("agents") if isinstance(cfg, dict) else None
    if isinstance(raw_agents, dict):
        agent_cfg: AgentConfig | None = None
        try:
            agent_cfg = AgentConfig.model_validate(raw_agents)
        except Exception:
            try:
                allowed = {k: v for k, v in raw_agents.items() if k in AgentConfig.model_fields}
                agent_cfg = AgentConfig.model_validate(allowed)
            except Exception:
                agent_cfg = None

        if agent_cfg is not None:
            max_seen_idx = 0
            for name in seen_agents:
                m_idx = AGENT_SLOT_NAME_RE.match(name)
                if m_idx:
                    max_seen_idx = max(max_seen_idx, int(m_idx.group(1)))
            slot_count = max(agent_cfg.num_agents, max_seen_idx)

            for i in range(1, slot_count + 1):
                try:
                    slot = agent_cfg.resolve_slot(i - 1)
                except Exception:
                    continue
                base_model, effort = _extract_reasoning_effort(list(slot.argv or ()), slot.model)
                short_model = _short_model_name(base_model)
                short_tag = (
                    f"{short_model} · {effort}"
                    if (short_model and effort)
                    else (short_model or (effort or ""))
                )
                display_model = (
                    f"{base_model} ({effort})"
                    if (base_model and effort)
                    else (slot.model or "")
                )
                agent_name = f"agent_{i}"
                tip_parts = [agent_name]
                if slot.provider and slot.model:
                    tip_parts.append(f"{slot.provider} / {slot.model}")
                elif slot.model:
                    tip_parts.append(slot.model)
                if effort:
                    tip_parts.append(f"thinking: {effort}")
                if slot.role:
                    tip_parts.append(f"role: {slot.role}")

                entry = {
                    "agent": agent_name,
                    "kind": "model",
                    "provider": slot.provider,
                    "model": slot.model,
                    "base_model": base_model,
                    "short_model": short_model,
                    "reasoning_effort": effort,
                    "role": slot.role,
                    "label": slot.label,
                    "short_tag": short_tag,
                    "display_model": display_model,
                    "tooltip": " · ".join(tip_parts),
                }
                profiles[agent_name] = entry
                if slot.label and slot.label not in profiles:
                    profiles[slot.label] = {**entry, "agent": slot.label}

    # Add honest semantic metadata for non-model system/verifier submitters seen in jobs.
    for name in sorted(seen_agents):
        if name in profiles:
            continue
        meta = NON_SLOT_AGENT_META.get(name)
        if meta is None and name.startswith("infra"):
            meta = ("system", "infra", "Infra · 基础设施任务", "基础设施或参考基线任务")
        if meta is not None:
            kind, role, display_model, desc = meta
            profiles[name] = {
                "agent": name,
                "kind": kind,
                "provider": None,
                "model": None,
                "base_model": None,
                "short_model": "",
                "reasoning_effort": None,
                "role": role,
                "label": None,
                "short_tag": "",
                "display_model": display_model,
                "tooltip": f"{name} · {desc}",
            }

    return profiles


# ------------------------------------------------------------------ Baseline Extraction, Comparison & Proposal Parsing

BASELINE_NOTE_RE = re.compile(
    r"\b(?:baseline(?:\s+re-?measure)?|no-?op\s+control|stock\s+control|keepalive\s+baseline|unchanged.*control)\b",
    re.IGNORECASE,
)
PROMOTED_NOTE_RE = re.compile(
    r"^(?:Auto-promoted\s+(?:idle\s+)?\w+\s+from\s+\w+|Promote\s+\w+\s+job)"
    r"\s+(?P<id>\d{6}-[0-9a-f]{4,})\s*:\s*(?P<note>.*)$",
    re.IGNORECASE | re.DOTALL,
)
ENSEMBLE_NOTE_RE = re.compile(
    r"\b(?:mega-?ensemble|super-?ensemble|ensemble|composite|synthesis|synthesizer|orthogonal\s+synthesis|multi-?patch|\d+-way|\d+-patch)\b",
    re.IGNORECASE,
)
PATCH_COUNT_RE = re.compile(r"\b(\d+)\s*[- ]?patch(?:es)?\b", re.IGNORECASE)
NOTE_PHASE_RE = re.compile(r"\bKILN_PHASE\s*=\s*([a-zA-Z_]+)\b", re.IGNORECASE)
JOB_COLON_PATCH_RE = re.compile(r"^(\d{6}(?:-[0-9a-f]{6})?)\s*:\s*(.+)$")
ANY_JOB_REF_RE = re.compile(r"\b(\d{6}-[0-9a-f]{6})\b|\b(\d{6})(?=:|\b)")

# Ordered domain subsystem buckets for clean human-readable scope pills.
SUBSYSTEM_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("kda", "KDA / Mamba", ("kda", "mamba", "conv1d", "ssm", "rank1_replay")),
    ("mla", "MLA / Attention", ("mla", "attention", "qsa", "flash", "splitkv", "fa4", "gqa", "kv_cache", "rope", "qk_rope", "qk_norm", "o_proj", "q_b_proj", "qkv")),
    ("moe", "MoE / FFN", ("moe", "swiglu", "silu", "shared_expert", "dense_mlp", "ffn", "marlin", "router", "w2", "w13", "grouped_mm", "moe_w2")),
    ("spec", "Speculative (EAGLE / NextN)", ("eagle", "nextn", "dspark", "speculative", "draft", "mtp", "target_verify", "post_verify", "eh_proj")),
    ("comm", "Collective / NVLS", ("comm", "nvls", "all_gather", "reduce_scatter", "all_to_all", "all_reduce", "multicast", "nccl", "nvlink", "p2p", "zero_copy")),
    ("mhc", "MHC / Residual & Norm", ("mhc", "residual", "rmsnorm", "gated_rmsnorm", "norm", "sinkhorn", "controller")),
    ("lm_head", "LM Head / Vocab", ("lm_head", "vocab", "logits", "argmax", "embed", "softcap", "sampler")),
    ("indexer", "Indexer / Sparse TopK", ("indexer", "topk", "kpool", "head_gate", "sparse")),
    ("quant", "FP8 / MXFP4 / GEMM", ("humming", "fp8", "mxfp4", "nvfp4", "mxfp8", "prequant", "quant", "gemv", "gemm", "swapab", "tf32", "tma", "wgmma")),
    ("runtime", "CUDA Graph / Overlap", ("multistream", "overlap", "pdl", "cuda_graph", "cudagraph", "stream", "dispatch")),
)

GENERIC_TAG_STOPWORDS: frozenset[str] = frozenset({
    "kda", "decode", "prefill", "all", "h20", "h20_3e", "b300", "sm90", "sm103",
    "cuda", "triton", "fp8", "bf16", "fp16", "fp32", "tf32", "mxfp4", "nvfp4", "mxfp8",
    "uint4", "int8", "dp8", "tp8", "tp4", "tp1", "ep8", "rank1", "verify", "draft",
    "moe", "mla", "attention", "comm", "nvls", "pdl", "fused", "exact", "guarded",
    "overlap", "multistream", "splitkv", "swapab", "nextn", "dspark", "eagle", "mtp",
    "mamba", "speculative", "residual", "mhc", "ffn", "fma", "norm", "rmsnorm", "conv1d",
    "quant", "prequant", "fusion", "clamp", "swiglu", "silu", "lm_head", "embed",
    "argmax", "indexer", "kpool", "qkv", "w2", "w13", "o_proj", "q_b_proj", "dense_mlp",
    "shared_expert", "moe_router", "head_gate", "private_logits", "target_verify",
    "post_verify", "draft_extend", "all_to_all", "reduce_scatter", "all_gather",
    "all_reduce", "multicast", "zero_copy", "streaming_store", "half_warp", "chunk8",
    "paired", "stripe", "balanced_rs", "cta_tuned", "conv_multi", "humming", "marlin",
    "fp8_linear", "gated_rmsnorm", "sinkhorn", "tma", "wgmma", "gemv", "gemm", "linear",
    "eh_proj", "controller", "loop_ctrl", "decode_attn", "autotune", "collective",
    "tanh_approx", "sparse", "qsa", "gqa", "rope", "kv_cache",
})


def _median_float(values: list[float]) -> float | None:
    clean = sorted(v for v in values if v is not None and math.isfinite(v))
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2 == 1:
        return clean[mid]
    return 0.5 * (clean[mid - 1] + clean[mid])


_LLM_COMPARISON_METRICS = {
    "decode_tps": ("Decode TPS (平均)", "tok/s", True),
    "steady_decode_tps": ("Steady Decode (稳态)", "tok/s", True),
    "prefill_tps": ("Prefill TPS", "tok/s", True),
    "active_decode_tps": ("Active Decode TPS", "tok/s", True),
    "output_tput": ("Output Throughput", "tok/s", True),
    "spec_accept_length": ("Spec Accept Len τ", "tok", True),
    "t_step_wall_us": ("Step Wall Time", "μs", False),
    "itl_p50_ms": ("ITL P50", "ms", False),
    "itl_p90_ms": ("ITL P90", "ms", False),
    "ttft_p50_ms": ("TTFT P50", "ms", False),
    "ttft_s": ("TTFT", "s", False),
    "interactivity_p90": ("Interactivity P90", "tok/s", True),
}
_DIFFUSION_COMPARISON_METRICS = {
    "e2e_latency_s": ("E2E Latency", "s", False),
    "denoise_step_ms": ("Denoise Step", "ms", False),
    "throughput_rps": ("Throughput", "req/s", True),
    "fps": ("Video FPS", "fps", True),
    "rtf": ("Real-Time Factor", "×", False),
    "ssim": ("Video SSIM", "", True),
    "psnr_db": ("PSNR", "dB", True),
    "latent_cosine": ("Latent Cosine", "", True),
}


def _positive_metric(value: Any) -> float | None:
    number = _safe_float(value)
    return number if number is not None and number > 0 else None


def _metric_map(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _score_field(metric: str) -> str:
    # TierWorker stores AgentX throughput in decode_tps and scores TTFT as 1/seconds.
    return {"agentx_total_tput_per_gpu": "decode_tps", "ttft": "ttft_s"}.get(metric, metric)


def _baseline_value(metric: str, score: Any) -> float | None:
    value = _positive_metric(score)
    return 1 / value if value and metric == "ttft" else value


def extract_tier_baselines(
    *,
    status: dict[str, Any] | None,
    jobs: list[dict[str, Any]],
    raw_jobs: dict[str, dict[str, Any]],
    baseline_result: dict[str, Any] | None = None,
    baseline_summary: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Collect reference measurements without treating probe results as baselines."""
    tiers: dict[str, dict[str, Any]] = {}

    def _slot(name: str) -> dict[str, Any]:
        return tiers.setdefault(name, {
            "tier": name, "baseline_job_id": None, "metrics": {}, "sources": {},
        })

    def _put(slot: dict, key: str, value: Any, source: str, *, overwrite: bool = False) -> None:
        number = _positive_metric(value)
        if number and (overwrite or key not in slot["metrics"]):
            slot["metrics"][key] = number
            slot["sources"][key] = source

    keys = (*_LLM_COMPARISON_METRICS, *_DIFFUSION_COMPARISON_METRICS, "spec_accept_rate")
    for bkey, block in _metric_map(baseline_summary).items():
        if not isinstance(block, dict) or not bkey.endswith("_baseline"):
            continue
        slot = _slot(bkey.removesuffix("_baseline") or "fast")
        slot["baseline_job_id"] = block.get("reference_baseline_job_id")
        if block.get("metric"):
            slot["metric"] = block["metric"]
        ax = _metric_map(block.get("agentx_result"))
        for key in keys:
            _put(slot, key, block.get(f"baseline_{key}") or block.get(key) or ax.get(key), "baseline_file")
        _put(slot, "decode_tps", block.get("total_tput_per_gpu") or ax.get("total_tput_per_gpu"), "baseline_file")

    # A baseline probe is itself a candidate and can be faster or slower than the reference.
    if isinstance(baseline_result, dict):
        slot = _slot(str(baseline_result.get("tier") or "fast"))
        if baseline_result.get("baseline_job_id"):
            slot["baseline_job_id"] = baseline_result["baseline_job_id"]
        for key in keys:
            _put(slot, key, baseline_result.get(f"baseline_{key}"), "baseline_file", overwrite=True)

    for tier in ((status or {}).get("tiers") or ()):
        if not isinstance(tier, dict):
            continue
        slot = _slot(str(tier.get("tier") or tier.get("name") or "fast"))
        if tier.get("metric"):
            if slot.get("metric") and slot["metric"] != tier["metric"]:
                slot.update(metrics={}, sources={}, baseline_job_id=None)
            slot["metric"] = tier["metric"]
        # The server's legacy status field holds the *score*, even for non-decode tiers.
        metric = slot.get("metric") or "decode_tps"
        base = _baseline_value(metric, tier.get("baseline_decode_tps"))
        _put(slot, _score_field(metric), base, "tier_status", overwrite=True)
        for key in keys:
            if key != "decode_tps":
                _put(slot, key, tier.get(f"baseline_{key}"), "tier_status", overwrite=True)

    # Different boots of the same tier can have different references. Only reuse
    # consistent observations, allowing for rounding in leaderboard snapshots.
    observations: dict[tuple[str, str, str], list[float]] = {}
    for job in jobs:
        name = str(job.get("tier") or "fast")
        slot = _slot(name)
        if job.get("status", "done") != "done":
            continue
        raw = raw_jobs.get(job.get("id")) or job
        extra = _metric_map(raw.get("extra"))
        metric = extra.get("score_metric") or slot.get("metric") or "decode_tps"
        if slot.get("metric") and metric != slot["metric"]:
            continue
        if extra.get("score_metric"):
            slot.setdefault("metric", metric)
        base = _baseline_value(metric, job.get("baseline_tps"))
        if base:
            observations.setdefault((name, _score_field(metric), "tier_jobs"), []).append(base)
        buckets = _metric_map(job.get("bucket_speedups"))
        for key, ratio, source in (
            ("steady_decode_tps", job.get("steady_speedup"), "derived"),
            ("prefill_tps", buckets.get("prefill_large"), "bucket_ratio"),
        ):
            after = _positive_metric(job.get(key))
            speedup = _positive_metric(ratio)
            if after and speedup:
                observations.setdefault((name, key, source), []).append(after / speedup)
        gate = _metric_map(extra.get("spec_acceptance_gate"))
        tau = _positive_metric(gate.get("baseline_accept_length"))
        if tau:
            observations.setdefault((name, "spec_accept_length", "spec_gate"), []).append(tau)

    for (name, key, source), values in observations.items():
        if math.isclose(min(values), max(values), rel_tol=0.0001):
            _put(tiers[name], key, _median_float(values), source)
    return tiers


def _make_cmp_row(
    *,
    key: str,
    label: str,
    unit: str,
    before: float | None,
    after: float | None,
    higher_is_better: bool = True,
    ratio_override: float | None = None,
    source: str = "tier_baseline",
    primary: bool = False,
    subnote: str | None = None,
) -> dict[str, Any]:
    before = _positive_metric(before)
    after = _positive_metric(after)
    delta = after - before if before and after else None
    ratio = _positive_metric(ratio_override)
    if before and after:
        ratio = after / before if higher_is_better else before / after
    # Speedup always increases with improvement. The signed percentage instead
    # tracks the raw measurement, so a reduction in latency is negative.
    pct_change = ((ratio if higher_is_better else 1 / ratio) - 1) * 100 if ratio else None
    improved = ratio > 1 if pct_change is not None and abs(pct_change) >= 0.05 else None

    return {
        "key": key,
        "label": label,
        "unit": unit,
        "before": round(before, 4) if before is not None else None,
        "after": round(after, 4) if after is not None else None,
        "delta": round(delta, 4) if delta is not None else None,
        "pct_change": round(pct_change, 2) if pct_change is not None else None,
        "ratio": round(ratio, 4) if ratio is not None else None,
        "higher_is_better": higher_is_better,
        "improved": improved,
        "source": source if before is not None else "none",
        "primary": primary,
        "subnote": subnote,
    }


def build_job_comparison(
    job: dict[str, Any],
    *,
    tier_baseline: dict[str, Any] | None = None,
    parent_jobs: list[dict[str, Any]] | None = None,
    parsed_kernel_report: dict[str, Any] | None = None,
    workload_kind: str = "llm",
) -> dict[str, Any]:
    """Compare a result with the score reference and compatible direct parents."""
    tier = tier_baseline or {}
    if job.get("tier") and tier.get("tier") and job["tier"] != tier["tier"]:
        tier = {}
    ex = _metric_map(job.get("extra"))
    gate = _metric_map(ex.get("spec_acceptance_gate"))
    bs = _metric_map(job.get("bucket_speedups") or ex.get("bucket_speedups"))
    bt = _metric_map(job.get("bucket_tps") or ex.get("bucket_tps"))
    default_metric = tier.get("metric") or ("e2e_latency_s" if workload_kind == "diffusion" else "decode_tps")
    metric = ex.get("score_metric") or default_metric
    primary = _score_field(metric)
    media = workload_kind == "diffusion" or metric in _DIFFUSION_COMPARISON_METRICS
    specs = _DIFFUSION_COMPARISON_METRICS if media else _LLM_COMPARISON_METRICS
    status = str(job.get("status") or "done")
    completed = status == "done"

    def _measurement(record: dict, key: str) -> float | None:
        extra = _metric_map(record.get("extra"))
        return _positive_metric(record.get(key) if record.get(key) is not None else extra.get(key))

    # A prior run or an engine restart may have used another baseline on the same tier.
    # Prefer this job's reference and reject conflicting tier data, including secondary metrics.
    base = _baseline_value(metric, job.get("baseline_tps"))
    sp = _positive_metric(job.get("speedup")) if completed else None
    measured = _measurement(job, primary)
    tier_base = _positive_metric((tier.get("metrics") or {}).get(primary))
    expected = base
    if not expected and measured and sp and primary in specs:
        expected = measured / sp if specs[primary][2] else measured * sp
    if (tier.get("metric") and tier["metric"] != metric) or (
        expected and tier_base and not math.isclose(expected, tier_base, rel_tol=0.0005)
    ):
        tier = {}
    tb_metrics = tier.get("metrics") or {}
    tb_sources = tier.get("sources") or {}

    # Only invert ratios that describe this exact metric. A decode speedup, for
    # instance, cannot be used to infer prefill throughput or latency.
    ratios = {
        "steady_decode_tps": _measurement(job, "steady_speedup"),
        "spec_accept_length": _measurement(job, "spec_accept_ratio") or _positive_metric(gate.get("ratio")),
    }
    pref = _measurement(job, "prefill_tps")
    bucket_pref = _positive_metric(bt.get("prefill_large"))
    if not bucket_pref or (pref and math.isclose(pref, bucket_pref, rel_tol=0.0001)):
        ratios["prefill_tps"] = _positive_metric(bs.get("prefill_large"))
    if sp:
        ratios[primary] = sp
    references = {"spec_accept_length": _positive_metric(gate.get("baseline_accept_length"))}
    if base:
        references[primary] = base

    rows: list[dict[str, Any]] = []
    used_sources: list[str] = []
    for key in sorted(specs, key=lambda key: key != primary):
        label, unit, higher = specs[key]
        if key == "decode_tps" and metric == "agentx_total_tput_per_gpu":
            label = "每 GPU 总吞吐"
        after = _measurement(job, key)
        ratio = ratios.get(key) if completed else None
        if after is None and not ratio:
            continue
        if key == "ttft_s" and key != primary and _measurement(job, "ttft_p50_ms"):
            continue
        if key in ("active_decode_tps", "output_tput") and after is not None:
            duplicates = ("decode_tps", "steady_decode_tps") if key == "output_tput" else ("decode_tps",)
            if any(abs(after - value) <= 0.5 for k in duplicates if (value := _measurement(job, k))):
                continue

        before = references.get(key) if completed else None
        source = "job" if before else "none"
        if completed and before is None:
            before = _positive_metric(tb_metrics.get(key))
            if before:
                source = tb_sources.get(key, "tier_baseline")
            if after and ratio:
                derived = after / ratio if higher else after * ratio
                if not before or source in ("derived", "bucket_ratio") or not math.isclose(before, derived, rel_tol=0.0005):
                    before = derived
                    source = "bucket_ratio" if key == "prefill_tps" and not (key == primary and sp) else "derived"

        notes = []
        if key == "steady_decode_tps":
            cold = _measurement(job, "cold_repeat_tps")
            gap = _safe_float(job.get("warmup_gap_pct"))
            if cold is not None:
                notes.append(f"冷启动 R1: {cold:,.1f}")
            if gap is not None:
                notes.append(f"Warmup gap {gap:.1f}%")
        if key == "spec_accept_length":
            rate = _safe_float(job.get("spec_accept_rate"))
            if rate is not None:
                notes.append(f"Accept Rate {rate * 100:.2f}%")
            if gate.get("ok") is not None:
                notes.append("Gate PASS" if gate["ok"] else "Gate FAIL")

        if source != "none" and source not in used_sources:
            used_sources.append(source)
        rows.append(_make_cmp_row(
            key=key, label=label, unit=unit, before=before, after=after, higher_is_better=higher,
            ratio_override=ratio, source=source, primary=key == primary, subnote=" · ".join(notes) or None,
        ))

    # M-Regime Bucket Before/After rows
    buckets: list[dict[str, Any]] = []
    for bkey, raw_sp in bs.items() if completed else ():
        bsp = _safe_float(raw_sp)
        if bsp is None or bsp <= 0:
            continue
        after_tps = _positive_metric(bt.get(bkey)) if not media else None
        if after_tps is None and not media:
            if bkey == "prefill_large":
                after_tps = _safe_float(job.get("prefill_tps"))
            elif bkey.startswith("decode_") and len([k for k in bs if k.startswith("decode_")]) == 1:
                after_tps = _safe_float(job.get("decode_tps"))
        before_tps = (after_tps / bsp) if (after_tps is not None and after_tps > 0) else None
        buckets.append({
            "key": str(bkey),
            "label": LLM_REGIME_LABELS.get(str(bkey), str(bkey)),
            "before_tps": round(before_tps, 2) if before_tps is not None else None,
            "after_tps": round(after_tps, 2) if after_tps is not None else None,
            "speedup": round(bsp, 4),
            "pct_change": round(((1 / bsp if media else bsp) - 1.0) * 100.0, 2),
            "source": "bucket_ratio" if before_tps is not None else "none",
        })

    # Kernel Trace Before/After summary
    trace_cmp: dict[str, Any] | None = None
    td = (parsed_kernel_report or {}).get("trace_diff") if isinstance(parsed_kernel_report, dict) else None
    if isinstance(td, dict) and (td.get("summary") or td.get("deltas")):
        sm = td.get("summary") or {}
        deltas = td.get("deltas") or []
        sorted_deltas = sorted(deltas, key=lambda d: abs(float(d.get("delta_ms") or 0.0)), reverse=True)
        trace_cmp = {
            "header": td.get("header"),
            "total_before_ms": sm.get("total_before_ms"),
            "total_after_ms": sm.get("total_after_ms"),
            "total_delta_ms": sm.get("total_delta_ms"),
            "union_busy_before_ms": sm.get("union_busy_before_ms"),
            "union_busy_after_ms": sm.get("union_busy_after_ms"),
            "union_busy_delta_ms": sm.get("union_busy_delta_ms"),
            "launches_before": sm.get("launches_before"),
            "launches_after": sm.get("launches_after"),
            "launches_delta": sm.get("launches_delta"),
            "bubble_delta_pct": sm.get("bubble_delta_pct"),
            "top_deltas": sorted_deltas[:4],
        }

    # Use the same units and primary metric for the parent and baseline views.
    vs_parents: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for pjob in (parent_jobs or ()) if completed else ():
        pid = str(pjob.get("id") or "")
        if not pid or pid == job.get("id") or pid in seen_pids or pjob.get("status") != "done":
            continue
        if pjob.get("tier") != job.get("tier"):
            continue
        parent_metric = _metric_map(pjob.get("extra")).get("score_metric") or default_metric
        if parent_metric != metric:
            continue
        seen_pids.add(pid)
        prows = []
        for row in rows:
            key = row["key"]
            before = _measurement(pjob, key)
            after = _measurement(job, key)
            if before and after:
                prows.append(_make_cmp_row(
                    key=key, label=row["label"], unit=row["unit"], before=before, after=after,
                    higher_is_better=row["higher_is_better"], source="parent", primary=row["primary"],
                ))
        if prows:
            vs_parents.append({
                "parent_id": pid,
                "parent_agent": pjob.get("agent"),
                "parent_speedup": _positive_metric(pjob.get("speedup")),
                "parent_note": str(pjob.get("note") or "")[:120],
                "parent_engine_boot_id": pjob.get("engine_boot_id"),
                "rows": prows,
            })

    primary_row = next((r for r in rows if r["primary"]), None)
    sp_val = primary_row["ratio"] if primary_row else None
    st_val = ratios["steady_decode_tps"] if completed else None
    note_s = str(job.get("note") or "")
    is_base_ctrl = bool(
        (BASELINE_NOTE_RE.match(note_s) or job.get("agent") in ("baseline", "infra") and BASELINE_NOTE_RE.search(note_s))
        and not job.get("is_ensemble") and not job.get("tags")
    )

    if status in ("crashed", "incorrect", "invalid", "invalidated"):
        v_kind = "failed"
        v_label = f"评测未通过 ({status})"
    elif status in ("queued", "running"):
        v_kind = "pending"
        v_label = "评测进行中"
    elif status == "cancelled":
        v_kind = "unavailable"
        v_label = "评测已取消"
    elif is_base_ctrl:
        v_kind = "baseline"
        v_label = "基线 / 对照评测"
    elif sp_val is None:
        v_kind = "unavailable"
        v_label = "暂无可比数据"
    elif sp_val >= 1.003:
        v_kind = "improved"
        v_label = "性能提升"
    elif sp_val <= 0.997:
        v_kind = "regressed"
        v_label = "性能回退"
    else:
        v_kind = "neutral"
        v_label = "基本持平"

    src_labels = {
        "job": "单次评测记录基线",
        "tier_status": f"Tier {job.get('tier', 'fast')} 服务基准",
        "baseline_file": "Run 基准文件 (baseline)",
        "tier_jobs": f"Tier {job.get('tier', 'fast')} 同批次基线",
        "spec_gate": "Spec Gate 基线 τ",
        "bucket_ratio": "同次评测分桶加速比换算",
        "derived": "由本条 Speedup 换算",
    }
    prov_parts = [src_labels[s] for s in used_sources if s in src_labels]

    return {
        "verdict": {
            "kind": v_kind,
            "label": v_label,
            "speedup": round(sp_val, 4) if sp_val is not None else None,
            "pct_change": primary_row["pct_change"] if primary_row else None,
            "steady_speedup": round(st_val, 4) if st_val is not None else None,
            "steady_pct_change": round((st_val - 1.0) * 100.0, 2) if st_val is not None else None,
            "primary_label": primary_row["label"] if primary_row else "Primary",
            "primary_unit": primary_row["unit"] if primary_row else "",
            "primary_before": primary_row["before"] if primary_row else None,
            "primary_after": primary_row["after"] if primary_row else None,
            "primary_delta": primary_row["delta"] if primary_row else None,
            "baseline_source_note": " · ".join(prov_parts) if prov_parts else None,
        },
        "vs_baseline": {
            "baseline_job_id": tier.get("baseline_job_id"),
            "rows": rows,
            "buckets": buckets,
            "trace": trace_cmp,
        },
        "vs_parents": vs_parents,
    }


def _split_top_level(text: str, sep_pattern: str) -> list[str]:
    """Split text on a regex separator only outside parentheses/brackets."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(text)
    rx = re.compile(sep_pattern)
    while i < n:
        ch = text[i]
        if ch in "([":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        if depth == 0:
            m = rx.match(text, i)
            if m:
                chunk = "".join(buf).strip()
                if chunk:
                    parts.append(chunk)
                buf = []
                i = m.end()
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _detect_subsystems(tags: list[str], patch_names: list[str], targets: list[str], note: str) -> list[dict[str, str]]:
    hay_tokens: set[str] = set()
    for s in (*tags, *patch_names, *targets):
        sl = str(s or "").lower()
        hay_tokens.add(sl)
        for tok in re.split(r"[^a-z0-9]+", sl):
            if tok:
                hay_tokens.add(tok)
    note_l = note.lower()
    matched: list[dict[str, str]] = []
    for key, label, keywords in SUBSYSTEM_RULES:
        hit = False
        for kw in keywords:
            if kw in hay_tokens:
                hit = True
                break
            if "_" in kw and any(kw in t for t in hay_tokens):
                hit = True
                break
            if len(kw) >= 4 and re.search(rf"\b{re.escape(kw)}\b", note_l):
                hit = True
                break
        if hit:
            matched.append({"key": key, "label": label})
    return matched[:7]


def _extract_named_patch_tags(tags: list[str]) -> list[str]:
    """Identify snake_case specific patch identifiers inside job.tags (excluding generic category tags)."""
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        tl = t.strip()
        if not tl or tl.lower() in GENERIC_TAG_STOPWORDS:
            continue
        # Patch identifiers typically have >= 2 underscores (e.g. `kda_replay_ordered`, `mla_q8_strided_checked`).
        if tl.count("_") >= 2 and re.match(r"^[A-Za-z][A-Za-z0-9_]+$", tl):
            key = tl.lower()
            if key not in seen:
                seen.add(key)
                out.append(tl)
    return out


_PROPOSAL_FIELD = re.compile(
    r"(?:^|[\n|;；]\s*|\s)(?:(?P<why>why|motivation|rationale|hypothesis|动机|原因|瓶颈|假设|优化目标)"
    r"|(?P<evidence>evidence|basis|observation|依据|判断依据|证据|观测数据)"
    r"|(?P<plan>plan|what|change|方案|优化方案|改动)|validation|result|验证|结果)\s*[:：]\s*",
    re.IGNORECASE,
)


def _proposal_context(job: dict[str, Any], note: str, board: list[dict[str, Any]], jobs: dict[str, Any]) -> dict | None:
    """Find a related pre-submit discussion, never use a subsequent result as motivation."""
    ts = _safe_float(job.get("submitted_at"))
    parents = job.get("parent_ids") or []
    if not ts or job.get("timestamp_inferred") or len(parents) != 1 or not note or not job.get("agent"):
        return None
    parent = str(parents[0])
    if not JID_HMS_RE.fullmatch(parent):
        return None
    ambiguous = any(jid != parent and jid.startswith(parent[:6]) for jid in jobs)
    ref = re.compile(rf"\b{re.escape(parent)}\b" if ambiguous else rf"\b(?:{re.escape(parent)}|{parent[:6]}(?!-[0-9a-f]))\b")
    # Require distinctive shared technical terms as well as the same parent.
    terms = set(re.findall(r"\b(?=\w*\d)(?=\w*[a-z])\w{3,}\b", note.lower()))
    if len(terms) < 2:
        return None
    matches = []
    for msg in board:
        if msg.get("agent") != job["agent"]:
            continue
        when = _safe_float(msg.get("ts"))
        if not when or not 0 < ts - when <= 1800:
            continue
        text = str(msg.get("text") or "")
        if ref.search(text) and len(terms.intersection(re.findall(r"\w+", text.lower()))) >= 2:
            matches.append(msg)
    return matches[0] if len(matches) == 1 else None


_TIMING_CHANGE = re.compile(r"\d+(?:\.\d+)?\s*(?:[uµμmn]s)?\s*(?:→|->|to)\s*\d+(?:\.\d+)?\s*[uµμmn]s\b", re.I)
_CHECK = re.compile(
    r"\b(?:(?:\d+|zero)\s+(?:spills?|registers?)|\d+ static \w+|(?:ptxas|SASS|microbench\w*|ABBA)"
    r"[^.。;\n]{0,80}\d+(?:\.\d+)?\s*(?:[uµμmn]s|GB/s|TFLOPS|×|x))\b", re.I,
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n", text) if s.strip()]


def _shuffle_estimate(text: str) -> str:
    """Explain a documented XOR reduce-scatter only if both operation counts reconcile."""
    tree = re.search(r"\b(eight|\d{1,3})-column XOR(\d+(?:/\d+)+) reduce-scatter\b", text, re.I)
    counts = re.search(r"\b(\d+) (?:to|→|->) (\d+) shuffles\b", text, re.I)
    if not tree or not counts:
        return ""
    cols = 8 if tree[1].lower() == "eight" else int(tree[1])
    strides = tree[2].split("/")
    if not cols or len(strides) > 10 or strides != [str(1 << i) for i in reversed(range(len(strides)))]:
        return ""
    steps = [max(1, cols >> i) for i in range(len(strides))]
    if (str(cols * len(steps)), str(sum(steps))) != counts.groups():
        return ""
    reduced = " + ".join(map(str, steps))
    return f"独立归约需要 {cols} × {len(steps)} = {counts[1]} 次 shuffle。逐轮缩小范围后，预计需 {reduced} = {counts[2]} 次。"


def _related_check(job: dict, note: str, discussion: dict, board: list[dict]) -> dict | None:
    """A follow-up may contain several unrelated experiments. Match just one sentence."""
    def terms(text: str) -> set[str]:
        return set(re.findall(r"\b\w+\b", text.lower()))

    shared = terms(note) & terms(discussion["text"])
    shapes = {t for t in shared if re.fullmatch(r"\d+x\d+(?:x\d+)*", t)}
    operators = shared & {"ffn", "moe", "gemm", "gemv", "mla", "kda", "rope", "attention", "conv", "rmsnorm"}
    symbols = {t for t in shared if "_" in t and len(t) >= 10}
    if not symbols and not (shapes and operators):
        return None
    matches = []
    for msg in board:
        ts = _safe_float(msg.get("ts"))
        if msg.get("agent") != job["agent"] or not ts or not float(discussion["ts"]) < ts < float(job["submitted_at"]):
            continue
        for line in _sentences(str(msg.get("text") or "")):
            tokens = terms(line)
            if not (symbols & tokens or (shapes & tokens and operators & tokens)):
                continue
            if re.search(r"\b\d{6}\b", line) or not (_CHECK.search(line) or _TIMING_CHANGE.search(line)):
                continue
            matches.append({"kind": "check", "ts": ts, "agent": job["agent"], "text": line})
    return matches[0] if len(matches) == 1 else None


def _proposal_evidence(
    job: dict, note: str, observation: str, discussion: dict | None, board: list[dict], jobs: dict, micro: list[dict],
) -> dict[str, Any]:
    """Separate cited observations, prior benchmarks and later validation by provenance and time."""
    submitted = None if job.get("timestamp_inferred") else _safe_float(job.get("submitted_at"))
    agent = job.get("agent")
    evidence = []
    result: dict[str, Any] = {"evidence": evidence, "prior_reference": None, "validation": None}
    if observation:
        evidence.append({"kind": "note", "ts": submitted, "agent": agent, "text": observation})
    elif not discussion and not _PROPOSAL_FIELD.search(note):
        excerpt = next((s for s in _sentences(note) if _TIMING_CHANGE.search(s) or _CHECK.search(s)), None)
        if excerpt:
            evidence.append({"kind": "excerpt", "ts": submitted, "agent": agent, "text": excerpt})
    if not submitted or not agent:
        return result

    if discussion:
        evidence.append({
            "kind": "discussion", "ts": float(discussion["ts"]), "agent": agent,
            "text": discussion["text"], "estimate": _shuffle_estimate(discussion["text"]),
        })
        check = _related_check(job, note, discussion, board)
        if check:
            evidence.append(check)

    # created_at is the start of the microbenchmark, not when its result became available.
    for run in micro:
        mid = str(run.get("id") or "")
        if not JID_HMS_RE.fullmatch(mid) or not re.search(rf"\b{re.escape(mid)}\b", f"{observation} {note}"):
            continue
        start, elapsed = _safe_float(run.get("created_at")), _safe_float(run.get("elapsed_s"))
        ratio = _safe_float(run.get("geomean_speedup"))
        if (run.get("agent") == agent and run.get("status") == "done" and start and elapsed is not None
                and elapsed >= 0 and start + elapsed < submitted and ratio and ratio > 0):
            label = f"{run['title']} · {mid}" if run.get("title") else mid
            evidence.append({"kind": "micro", "ts": start + elapsed, "agent": agent,
                             "text": f"{label} · 几何平均加速比 {ratio:.4f}×"})

    # An earlier parent is a reference, not proof of the agent's intent.
    parents = job.get("parent_ids") or []
    pid = parents[0] if len(parents) == 1 else None
    parent = jobs.get(pid) or {}
    finished = _safe_float(parent.get("finished_at"))
    if (pid and parent.get("status") == "done" and job.get("tier") and parent.get("tier") == job["tier"]
            and not parent.get("timestamp_inferred") and finished and finished < submitted):
        speedup = _safe_float(parent.get("speedup"))
        result["prior_reference"] = {
            "id": pid, "agent": parent.get("agent"), "ts": finished, "speedup": speedup,
            "text": "", "excerpt": "",
        }
    else:
        pid = None
    jid = job.get("id")
    for msg in board:
        ts = _safe_float(msg.get("ts"))
        text = str(msg.get("text") or "")
        if not ts or not text:
            continue
        prior = pid and pid in text and finished <= ts < submitted and msg.get("agent") == parent.get("agent")
        after = jid and jid in text and ts > submitted and msg.get("agent") == agent
        if not (prior or after):
            continue
        ref = pid if prior else jid
        # Require the complete ID and ignore subsequent topics in the same post.
        if not re.search(rf"^\s*(?:A\d+\s+|agent_\d+[: ]+)?{re.escape(ref)}\b", text, re.I):
            continue
        for line in _sentences(text):
            if re.search(r"\b\d{6}-[a-f0-9]{6}\b", line.replace(ref, "")):
                break
            if _TIMING_CHANGE.search(line):
                item = {"ts": ts, "agent": msg["agent"], "text": text, "excerpt": line}
                if prior:
                    result["prior_reference"].update(item)
                elif not result["validation"] or ts < result["validation"]["ts"]:
                    result["validation"] = item
                break
    evidence.sort(key=lambda item: item["ts"])
    return result


def _proposal_fields(job: dict[str, Any], note: str) -> tuple[str, str, str]:
    extra = job.get("extra") if isinstance(job.get("extra"), dict) else {}
    why = extra.get("motivation") or extra.get("rationale") or extra.get("why")
    observation = extra.get("evidence") or extra.get("basis")
    observation = observation.strip() if isinstance(observation, str) else ""
    plan = extra.get("plan")
    why = why.strip() if isinstance(why, str) else ""
    plan = plan.strip() if isinstance(plan, str) else ""
    fields = list(_PROPOSAL_FIELD.finditer(note))
    for i, field in enumerate(fields):
        end = fields[i + 1].start() if i + 1 < len(fields) else len(note)
        value = note[field.end():end].strip()
        if field["why"]:
            why = why or value
        elif field["evidence"]:
            observation = observation or value
        elif field["plan"]:
            plan = plan or value
    if not plan and fields:
        plan = note[:fields[0].start()].strip()
    if not fields and not plan:
        # Keep validation details in the original note rather than mixing them into the change.
        plan = re.split(r"(?<=\.)\s+(?=ABBA\b|Validation\b|Verified\b|Tested\b|Preflight\b)", note, 1, flags=re.I)[0]
    return why, observation, plan


def _proposal_heading(job: dict[str, Any]) -> str:
    """Read the first proposed change before shortening it for the dashboard."""
    note = str(job.get("note") or "").strip()
    if promoted := PROMOTED_NOTE_RE.match(note):
        note = promoted["note"].strip()
    why, _, plan = _proposal_fields(job, note)
    first = next(iter(_sentences(plan or why)), "").rstrip(".。")
    # Older free-form notes often lead with the author or a control job ID.
    if first and note.startswith(first):
        agent = str(job.get("agent") or "")
        if agent.startswith(("agent_", "opt-")):
            first = first.removeprefix(agent + " ").removeprefix(agent.replace("agent_", "A") + " ")
        first = re.sub(r"^Synthesizer (?:Certified )?", "", first)
        first = re.sub(r"^.{0,32}\bvs \d{6}(?:-[0-9a-f]+)?:\s+", "", first, flags=re.I)
        first = re.split(r"[;；]|\s+\((?=KILN_|--trace|\d{6}-|\d+/\d+ )", first, 1)[0].strip()
    return first


def _short_title(first: str) -> str:
    if len(first) <= 64:
        return first
    cut = first.rfind(" ", 40, 64)
    return first[:cut if cut != -1 else 63].rstrip() + "…"


def _heading_parts(heading: str) -> tuple[str, str, str]:
    """Recognize legacy proposal labels only in the heading, never in later evidence."""
    version = re.match(r"^(v\d+(?:\.\d+)*[a-z]?)(?=$|[\s+:：·])", heading, re.I)
    text = heading[version.end():].lstrip(" +:：·") if version else heading
    # A bare six-digit number can also be a size, e.g. "120000-token".
    text = re.sub(r"^\d{6}-[a-f0-9]{6}\b[ +:：]*", "", text)
    if version and heading[version.end():].lstrip().startswith("+"):
        text = re.sub(r"^(?:[01]\d|2[0-3])[0-5]\d[0-5]\d-(?=[a-z])", "", text, flags=re.I)
    kind = ""
    patches = re.match(r"^([2-9]|\d{2,4})[- ]patch(?:es)?\b", text, re.I)
    if patches and re.search(r"\b(?:all-certified|ensemble)\b", text, re.I):
        text, kind = f"{patches[1]} 个补丁集成", "集成实验"
    elif match := re.match(r"^private\s+", text, re.I):
        kind = "独立探索"
        text = re.split(r"[:：]\s*", text[match.end():], 1)[0]
        text = re.sub(r"^(M[\d/]+) paired (TP\d+ .+)$", r"\1 \2 配对", text, flags=re.I)
    elif match := re.match(r"^(?:isolated\s+)?production\s+", text, re.I):
        text, kind = text[match.end():], "生效验证"
    elif match := re.match(r"^(?:live\s+)?(?:native[- ]return\s+)?(?:all-rank\s+)?shadow\s+(?:M[\d/]+:\s*)?", text, re.I):
        text, kind = text[match.end():], "影子验证"
    elif match := re.search(r"\s+shadow(?:,\s*TP\d+\b.*)?$", text, re.I):
        text, kind = text[:match.start()], "影子验证"
    elif match := re.match(r"^ablation of\s+", text, re.I):
        text, kind = text[match.end():], "消融实验"
    elif match := re.search(r"\s+ablation(?:$|\s+vs\s+\d{6}\b)", text, re.I):
        text, kind = text[:match.start()], "消融实验"
    elif match := re.search(r"\s+(?:(?:mega|super)-)?ensemble$", text, re.I):
        text, kind = text[:match.start()], "集成实验"

    if kind in ("生效验证", "影子验证"):
        # In these legacy labels, the mode and the validation job follow the actual operation.
        text = re.split(r"\s+after \d{6}\b", text, 1, flags=re.I)[0]
        text = re.sub(r"\bnative-return\s+", "", text, flags=re.I)
        text = re.sub(r"^fused (\S+) (?:attention )?(\S+) MC\+(\S+) TP\d+$", r"\1 \2 + \3 融合", text, flags=re.I)
        text = re.sub(r"^fused (.+) C\d+ (FP\d+) multicast mode\d+$", r"\1 \2 多播", text, flags=re.I)
        text = re.sub(r"\bmulticast(?: TP\d+)?\b", "多播", text, flags=re.I)
    return version[1].lower() if version else "", "" if text.lower() == "only" else text.strip(), kind


def proposal_metadata(job: dict[str, Any]) -> dict[str, str]:
    """Keep the searchable title intact and split out explicit or clearly marked labels."""
    title = str(job.get("title") or "").strip()
    version = str(job.get("base_version") or "").strip()
    kind = str(job.get("experiment_type") or "").strip()
    subject = str(job.get("subject") or "").strip()
    # A structured submission already supplied the topic independently. In
    # particular, "Private memory" in its title is not an experiment type.
    if title and (version or kind or subject):
        return {"title": title, "subject": subject or title, "base_version": version, "experiment_type": kind}

    heading = _proposal_heading(job)
    # An older dashboard may have shortened a legacy heading before sending the full note.
    legacy = not title or title == _short_title(heading)
    inferred_version, topic, inferred_kind = _heading_parts(heading if legacy else title)
    if not legacy and heading and (not inferred_version or not inferred_kind):
        note_version, _, note_kind = _heading_parts(heading)
        inferred_version = inferred_version or note_version
        inferred_kind = inferred_kind or note_kind
    if not title:
        title = _short_title(heading or " · ".join(str(t) for t in (job.get("tags") or [])[:2]))
    return {
        "title": title, "base_version": version or inferred_version, "experiment_type": kind or inferred_kind,
        "subject": subject or _short_title(topic) or title,
    }


def _proposal_text(
    job: dict[str, Any], note: str, board: list[dict[str, Any]], jobs: dict[str, Any], micro: list[dict],
) -> dict[str, Any]:
    why, observation, plan = _proposal_fields(job, note)
    if not why:
        # Keep the agent's own words when a free-form note explicitly gives a reason.
        match = re.search(
            r"(?:\bbecause\b|\bto (?:reduce|avoid|eliminate|improve|speed up|remove)\b|为了|由于)[^。；;\n]*?(?=\.\s|[。；;\n]|$)"
            r"|\btargets?\s+\d+(?:\.\d+)?\s*(?:ms|us|µs|%)[^);\n]*",
            note, re.IGNORECASE,
        )
        if match:
            why = match.group().strip()

    discussion = _proposal_context(job, note, board, jobs)
    context = str(discussion["text"]) if discussion else ""
    source = "note" if why else ""
    if context and not why:
        # A proposed operation count is a goal, not a measured speedup.
        count = re.search(r"\b(\d+)\s*(?:to|→|->)\s*(\d+)\s+(shuffle|launch|load|store|barrier)(?:es|s)?\b", context, re.I)
        if count and int(count[1]) > int(count[2]):
            operation = {
                "shuffle": "线程间数据交换（shuffle）", "launch": "内核启动",
                "load": "加载", "store": "写入", "barrier": "同步屏障",
            }[count[3].lower()]
            why = f"目标是减少{operation}，从 {count[1]} 次降到 {count[2]} 次。"
            if count[3].lower() == "shuffle" and "reduce-scatter" in context.lower():
                why = f"Agent 怀疑逐列归约时线程间的数据交换开销过高，想把每组 shuffle 从 {count[1]} 次减到 {count[2]} 次。"
            source = "discussion"
    if not why:
        # These describe experimental designs, not an assertion about the agent's reasoning.
        if job.get("agent") in ("baseline", "infra", "infra-keepalive") and BASELINE_NOTE_RE.search(note):
            why = "测量未改动版本的性能，为后续评测提供参照。"
        elif PROMOTED_NOTE_RE.match(str(job.get("note") or "")):
            why = "将已有候选晋升到另一评测层级，复核它在该层级的表现。"
        elif re.search(r"(?<![-\d])\b(?:repeat|retest|re-run|rerun|re-measure)\b", note, re.I):
            why = "复测已有方案，检查之前的结果能否复现。"
        elif re.search(r"\b(?:ablation|ablate|isolate|isolated)\b", note, re.I):
            why = "单独测试这项改动，判断它对性能的影响。"
        elif re.search(r"\b(?:ensemble|composite|multi-patch)\b", note, re.I):
            why = "组合多项改动，检查它们一起运行时能否保留各自的收益。"
        if why:
            source = "inferred"
    # A parent's measured bottlenecks are background only, never the agent's stated intent.
    parent_context = ""
    parents = job.get("parent_ids") or []
    if not why and len(parents) == 1:
        parent = jobs.get(parents[0]) or {}
        if parent.get("status") == "done" and parent.get("tier") == job.get("tier"):
            flag_names = {
                "UNDERUTILIZED_HBM": "HBM 带宽利用率偏低",
                "LAUNCH_OR_SYNC_BUBBLE": "内核启动或同步时出现空闲",
                "STREAM_CONTENTION": "多流竞争",
                "COLLECTIVE_LATENCY_BOUND": "集合通信延迟较高",
            }
            flags = parent.get("roofline_flags") or []
            parent_context = "、".join(label for flag, label in flag_names.items() if flag in flags)
    return {
        "motivation": why, "motivation_source": source, "plan": plan,
        "native_return": bool(re.search(r"\bnative[- ]return\b", note, re.I) and "diagnostic" in (job.get("tags") or [])),
        "context": context, "parent_context": parent_context,
        **_proposal_evidence(job, note, observation, discussion, board, jobs, micro),
    }


def extract_proposal_summary(
    job: dict[str, Any],
    *,
    patch_inspection: dict[str, Any] | None = None,
    board_messages: list[dict[str, Any]] | None = None,
    micro_runs: list[dict[str, Any]] | None = None,
    jobs_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse what optimization the agent proposed into clean, structured UI-ready fields."""
    raw_note = str(job.get("note") or "").strip()
    tags = [str(t) for t in (job.get("tags") or ()) if t]
    parent_ids = [str(p) for p in (job.get("parent_ids") or ()) if p]
    ex = job.get("extra") if isinstance(job.get("extra"), dict) else {}
    pi = patch_inspection if isinstance(patch_inspection, dict) else None
    ast_patches = list(pi.get("patches") or ()) if pi else []
    jobs_map = jobs_by_id or {}

    # Build 6-digit prefix index for resolving short job refs like `034423` -> `034423-97a581`.
    prefix_map: dict[str, str] = {}
    for pid in parent_ids:
        if len(pid) >= 6 and pid[:6].isdigit():
            prefix_map.setdefault(pid[:6], pid)
    for jid in jobs_map:
        if len(jid) >= 6 and jid[:6].isdigit():
            prefix_map.setdefault(jid[:6], jid)

    def _resolve_ref(token: str | None) -> tuple[str | None, bool, float | None]:
        if not token:
            return None, False, None
        full = token if token in jobs_map else prefix_map.get(token[:6], token)
        target = jobs_map.get(full)
        if target:
            return full, True, _safe_float(target.get("speedup"))
        return full, False, None

    # Detect promotion wrapper (`Auto-promoted idle slow from fast <jid>: ...`)
    promoted_from: str | None = None
    work_note = raw_note
    m_prom = PROMOTED_NOTE_RE.match(raw_note)
    if m_prom:
        promoted_from = m_prom["id"]
        work_note = m_prom["note"].strip()

    # Determine optimization kind
    is_baseline = bool(
        BASELINE_NOTE_RE.search(work_note)
        and not job.get("is_ensemble")
        and not ast_patches
        and not tags
    )
    if is_baseline:
        kind, kind_label = "baseline", "基线 / 对照组"
    elif m_prom or job.get("agent") == "auto_promoter":
        if job.get("is_ensemble") or len(parent_ids) > 1 or ENSEMBLE_NOTE_RE.search(work_note):
            kind, kind_label = "ensemble", "晋升复测 · 多补丁融合"
        else:
            kind, kind_label = "promoted", "跨 Tier 晋升复测"
    elif job.get("is_ensemble") or len(parent_ids) > 1 or ENSEMBLE_NOTE_RE.search(work_note):
        kind, kind_label = "ensemble", "多补丁融合 Ensemble"
    else:
        kind, kind_label = "single", "单点优化"

    # Extract phase
    phase = None
    if pi and pi.get("effective_phase") and pi["effective_phase"] != "all":
        phase = str(pi["effective_phase"])
    if not phase and ex.get("phase"):
        phase = str(ex["phase"])
    if not phase:
        m_ph = NOTE_PHASE_RE.search(work_note)
        if m_ph:
            phase = m_ph.group(1).lower()
    if not phase:
        if "pure-decode" in work_note.lower() or ("decode" in tags and "prefill" not in tags):
            phase = "decode"
        elif "prefill" in tags and "decode" not in tags:
            phase = "prefill"
        else:
            phase = "all"

    # Parse headline + structured body clauses from `work_note`
    headline = ""
    body_text = ""
    if work_note:
        # Split on first `:` outside parentheses if prefix looks like a title (not a job prefix like `034423:foo`).
        colon_idx = -1
        depth = 0
        for idx, ch in enumerate(work_note):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0 and idx >= 4:
                prefix = work_note[:idx]
                if not re.match(r"^\d{6}$", prefix.strip()):
                    colon_idx = idx
                    break
        if colon_idx != -1 and colon_idx <= 260:
            raw_head = work_note[:colon_idx].strip()
            body_text = work_note[colon_idx + 1 :].strip()
            # Clean noisy parenthetical operational telemetry from headline (e.g. `(--trace 2-repeat, KILN_PHASE=decode)`).
            cleaned_head = re.sub(r"\s*\([^)]*(?:AST hashes|KILN_PHASE|--trace|leaf parents|SHA\s+[0-9a-f]+)[^)]*\)", "", raw_head, flags=re.IGNORECASE).strip()
            headline = re.sub(r"\s{2,}", " ", cleaned_head) or raw_head
        else:
            headline = work_note[:160] + ("…" if len(work_note) > 160 else "")

    # Build structured optimization items
    items: list[dict[str, Any]] = []
    seen_item_names: set[str] = set()

    # 1. Gold standard: AST-parsed @kiln_patch list
    if ast_patches:
        for p in ast_patches:
            pname = str(p.get("name") or "").strip()
            if not pname:
                continue
            seen_item_names.add(pname.lower())
            items.append({
                "name": pname,
                "detail": "",
                "phase": str(p.get("phase") or phase or "all"),
                "targets": [str(t) for t in (p.get("targets") or ()) if t],
                "ref_job_id": None,
                "ref_job_known": False,
                "ref_job_speedup": None,
                "source": "ast",
            })

    # 2. Structured clauses parsed from `body_text` (or `work_note` if no AST patches)
    note_clause_source = body_text or (work_note if (not ast_patches and (" + " in work_note or " -> " in work_note)) else "")
    if note_clause_source:
        clause_body = re.sub(r"^(?:composes?|combines?|merges?|includes?)\s+", "", note_clause_source, flags=re.IGNORECASE).strip()
        # Split top-level on ` + `, ` -> `, or `; `
        raw_clauses = _split_top_level(clause_body, r"\s*(?:\+|->|;)\s*")
        # Only turn into structured bullets when there are >= 2 distinct clauses (or an explicit `HHMMSS:patch` reference)
        if len(raw_clauses) >= 2 or (len(raw_clauses) == 1 and JOB_COLON_PATCH_RE.match(raw_clauses[0])):
            for cl in raw_clauses:
                c = cl.strip().rstrip("!.,")
                if not c or len(c) < 3:
                    continue
                # Skip pure telemetry/meta suffixes
                if re.match(r"^(?:KILN_PHASE=|all \d+ patches|disk-backed|official \d+s)", c, re.IGNORECASE):
                    continue
                ref_tok: str | None = None
                name_part = c
                detail_part = ""

                # Handle `v27 w/ 034851:eagle_mamba_commit_overlap_v2 (171 hits)`
                m_with = re.match(r"^(v\d+\s+w/\s+)(\d{6}(?:-[0-9a-f]{6})?\s*:\s*.+)$", c, re.IGNORECASE)
                if m_with:
                    c = m_with.group(2)

                m_jc = JOB_COLON_PATCH_RE.match(c)
                if m_jc:
                    ref_tok = m_jc.group(1)
                    rest = m_jc.group(2).strip()
                    m_par = re.match(r"^([^\s(]+)\s*(.*)$", rest)
                    if m_par:
                        name_part = m_par.group(1).strip()
                        detail_part = m_par.group(2).strip()
                    else:
                        name_part = rest
                else:
                    # Extract optional parenthetical detail at end
                    m_end = re.match(r"^(.+?)\s*\(([^()]{2,80})\)\s*$", c)
                    if m_end and len(m_end.group(1).strip()) >= 3:
                        name_part = m_end.group(1).strip()
                        detail_part = m_end.group(2).strip()
                    m_ref = ANY_JOB_REF_RE.search(c)
                    if m_ref:
                        ref_tok = m_ref.group(1) or m_ref.group(2)

                # Don't duplicate items already listed from AST patches
                norm_k = name_part.lower()
                if norm_k in seen_item_names:
                    # Enrich existing AST item with note ref/detail if missing
                    for existing in items:
                        if existing["name"].lower() == norm_k:
                            if detail_part and not existing["detail"]:
                                existing["detail"] = detail_part
                            if ref_tok and not existing["ref_job_id"]:
                                rid, known, rspd = _resolve_ref(ref_tok)
                                existing["ref_job_id"] = rid
                                existing["ref_job_known"] = known
                                existing["ref_job_speedup"] = rspd
                            break
                    continue

                seen_item_names.add(norm_k)
                rid, known, rspd = _resolve_ref(ref_tok)
                items.append({
                    "name": name_part,
                    "detail": detail_part,
                    "phase": phase,
                    "targets": [],
                    "ref_job_id": rid,
                    "ref_job_known": known,
                    "ref_job_speedup": rspd,
                    "source": "note",
                })

    # 3. Additional named patch identifiers from `tags` (when no AST source was archived)
    named_tag_patches: list[str] = []
    if not ast_patches:
        for ptag in _extract_named_patch_tags(tags):
            if ptag.lower() not in seen_item_names:
                named_tag_patches.append(ptag)

    # Patch count estimate
    patch_count: int | None = None
    if ast_patches:
        patch_count = len(ast_patches)
    else:
        m_pc = PATCH_COUNT_RE.search(work_note)
        if m_pc:
            patch_count = int(m_pc.group(1))
        elif items:
            patch_count = len(items) + len(named_tag_patches)
        elif named_tag_patches:
            patch_count = len(named_tag_patches)

    # Related Shared Board messages mentioning this exact job ID (or unambiguous 6-digit prefix by same agent/verifier)
    related_board: list[dict[str, Any]] = []
    jid = str(job.get("id") or "")
    prefix6 = jid[:6] if len(jid) >= 6 and jid[:6].isdigit() else ""
    if board_messages and jid:
        unique_prefix = prefix6 and sum(key.startswith(prefix6) for key in jobs_map) == 1
        exact_hits: list[dict[str, Any]] = []
        prefix_hits: list[dict[str, Any]] = []
        for m in reversed(board_messages):
            txt = str(m.get("text") or "")
            if not txt:
                continue
            if jid in txt:
                exact_hits.append({"ts": _safe_float(m.get("ts")), "agent": str(m.get("agent") or ""), "text": txt})
                if len(exact_hits) >= 3:
                    break
            elif unique_prefix and len(exact_hits) < 2 and len(prefix_hits) < 2:
                mag = str(m.get("agent") or "")
                if mag in (job.get("agent"), "verifier") and re.search(rf"\b{re.escape(prefix6)}\b(?!-[0-9a-f])", txt):
                    prefix_hits.append({"ts": _safe_float(m.get("ts")), "agent": mag, "text": txt})
        related_board = (exact_hits or prefix_hits)[:2]

    all_targets = list(pi.get("targets") or ()) if pi else []
    subsystems = _detect_subsystems(
        tags,
        [it["name"] for it in items] + named_tag_patches,
        all_targets,
        work_note,
    )

    note_is_simple = bool(
        not items
        and not named_tag_patches
        and len(raw_note) <= 220
    )

    return {
        **_proposal_text(job, work_note, board_messages or [], jobs_map, micro_runs or []),
        "kind": kind,
        "kind_label": kind_label,
        "headline": job.get("title") or headline or work_note or "无实验备注",
        "phase": phase,
        "promoted_from": promoted_from,
        "patch_count": patch_count,
        "subsystems": subsystems,
        "build_triggers": list(pi.get("build_triggers") or ()) if pi else [],
        "items": items,
        "extra_patch_tags": named_tag_patches,
        "related_board": related_board,
        "raw_note": raw_note,
        "note_is_simple": note_is_simple,
    }
