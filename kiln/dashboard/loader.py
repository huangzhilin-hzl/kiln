"""Read-only data providers for Kiln Observatory (offline runs/, live JobManager, and remote server)."""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import yaml

from kiln.patches import inspect_candidate_source

from .job_records import AgentSources, read_agent_jobs
from .lineage_recovery import read_recovered_parents, recovery_stamp, verified_source
from .parser import (
    JID_HMS_RE,
    build_job_comparison,
    compute_archive_and_pareto,
    extract_agent_profiles,
    extract_proposal_summary,
    extract_tier_baselines,
    extract_topology_summary,
    parse_kernel_report,
    proposal_metadata,
    reconstruct_job_timestamps,
)

JOB_FILE_RE = re.compile(r"^job_(\d{6}-[0-9a-f]{4,})\.json$")
CANDIDATE_JSON_RE = re.compile(r"^(\d{6}-[0-9a-f]{4,})\.json$")
ANY_JID_RE = re.compile(r"(\d{6}-[0-9a-f]{6})")
HMS_PREFIX_RE = re.compile(r"^(\d{6})(?:_|-|$)")

SHALLOW_PATCH_RE = re.compile(r"@kiln_patch\(([^)]*)\)", re.MULTILINE | re.DOTALL)
SHALLOW_STR_KW_RE = re.compile(r"""(\w+)\s*=\s*["']([^"']+)["']""")
SHALLOW_LIST_KW_RE = re.compile(r"""(\w+)\s*=\s*[\(\[]([^)\]]*)[\)\]]""")
SHALLOW_QUOTED_RE = re.compile(r"""["']([^"']+)["']""")
SHALLOW_PHASE_RE = re.compile(r"""^KILN_PHASE\s*=\s*["']([^"']+)["']""", re.MULTILINE)

MAX_FULL_AST_BYTES = 450_000
DEFAULT_MAX_SOURCE_BYTES = 250_000
DEFAULT_MAX_DIFF_LINES = 1_600
_RECOVERY_FIELDS = ("lineage_recovered", "recovery_type", "parent_ids_known", "speedup_rounded", "status_at_capture")
_PROPOSAL_FIELDS = ("title", "subject", "base_version", "experiment_type")
_DAG_FIELDS = (
    "id", *_PROPOSAL_FIELDS, "agent", "tier", "status", "parent_ids", "speedup", "decode_tps", "is_ensemble", "certified",
    "submitted_at", "started_at", "finished_at", *_RECOVERY_FIELDS,
)


def _sf(val: Any) -> float | None:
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


def _si(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _read_json_safe(path: Path) -> Any:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw or raw[0] not in ("{", "["):
            return None
        return json.loads(raw)
    except Exception:
        return None


def _read_yaml_safe(path: Path) -> dict[str, Any] | None:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict) and ("engine" in data or "tiers" in data):
            return data
    except Exception:
        pass
    return None


def _read_board_file(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return []
    if not text:
        return []
    # JSON array or JSONL.
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                return [r for r in arr if isinstance(r, dict) and "text" in r]
        except Exception:
            pass
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "text" in obj:
                rows.append(obj)
        except Exception:
            continue
    return rows


def _shallow_inspect_source(source: str) -> dict[str, Any]:
    """Fast regex/line scanner for huge (>450KB) mega-ensemble files."""
    patches: list[dict[str, Any]] = []
    targets: list[str] = []
    seen_targets: set[str] = set()
    tags: list[str] = []
    seen_tags: set[str] = set()
    phases: list[str] = []
    seen_phases: set[str] = set()

    for m in SHALLOW_PATCH_RE.finditer(source):
        args_str = m.group(1)
        kw_str = dict(SHALLOW_STR_KW_RE.findall(args_str))
        kw_list: dict[str, list[str]] = {}
        for k, inner in SHALLOW_LIST_KW_RE.findall(args_str):
            kw_list[k] = SHALLOW_QUOTED_RE.findall(inner)

        name = kw_str.get("name")
        if not name:
            # First positional string arg if present.
            pos = SHALLOW_QUOTED_RE.search(args_str.split(",")[0])
            name = pos.group(1) if pos else f"patch_{len(patches) + 1}"
        phase = kw_str.get("phase") or "all"
        ptargets = kw_list.get("targets") or ([kw_str["targets"]] if "targets" in kw_str else [])
        ptags = kw_list.get("tags") or []
        regime = kw_str.get("regime")

        patches.append({
            "name": name,
            "phase": phase,
            "regime": regime,
            "targets": ptargets,
            "tags": ptags,
        })
        if phase and phase != "all" and phase not in seen_phases:
            seen_phases.add(phase)
            phases.append(phase)
        for t in ptargets:
            if t not in seen_targets:
                seen_targets.add(t)
                targets.append(t)
        for tg in ptags:
            if tg not in seen_tags:
                seen_tags.add(tg)
                tags.append(tg)

    m_ph = SHALLOW_PHASE_RE.search(source)
    eff_phase = m_ph.group(1) if m_ph else (phases[0] if len(phases) == 1 else "all")

    build_triggers: list[str] = []
    for key, token in (
        ("kiln_build", "kiln_build"),
        ("load_inline", "load_inline"),
        ("cpp_extension", "torch.utils.cpp_extension"),
        ("triton", "@triton.jit"),
        ("cuda_inline", "__global__"),
    ):
        if token in source:
            build_triggers.append(key)

    return {
        "syntax_ok": True,
        "shallow": True,
        "patches": patches,
        "targets": targets,
        "tags": tags,
        "phases": phases,
        "effective_phase": eff_phase,
        "needs_prebuild": bool(build_triggers),
        "build_triggers": build_triggers,
        "warnings": [],
    }


class _SourceInspectorCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def inspect(self, cache_key: str, source: str) -> dict[str, Any]:
        sha = hashlib.sha256(source.encode("utf-8", errors="replace")).hexdigest()[:16]
        key = (cache_key, sha)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
        if len(source) > MAX_FULL_AST_BYTES:
            res = _shallow_inspect_source(source)
        else:
            raw = inspect_candidate_source(source)
            res = {
                "syntax_ok": bool(raw.get("syntax_ok", True)),
                "shallow": False,
                "patches": list(raw.get("patches") or ()),
                "targets": list(raw.get("targets") or ()),
                "tags": list(raw.get("tags") or ()),
                "phases": list(raw.get("phases") or ()),
                "effective_phase": raw.get("effective_phase") or "all",
                "needs_prebuild": bool(raw.get("needs_prebuild", False)),
                "build_triggers": list(raw.get("build_triggers") or ()),
                "warnings": list(raw.get("warnings") or ()),
            }
        with self._lock:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = res
        return res


_INSPECTOR_CACHE = _SourceInspectorCache()


def _merge_job_records(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge two representations of the same job, keeping richer fields."""
    out = dict(existing)
    for k, v in incoming.items():
        if v is None:
            continue
        if k == "extra" and isinstance(v, dict):
            prev_ex = out.get("extra") if isinstance(out.get("extra"), dict) else {}
            if len(v) >= len(prev_ex):
                out["extra"] = {**prev_ex, **v}
            else:
                out["extra"] = {**v, **prev_ex}
        elif k in ("tags", "parent_ids", "certificates") and isinstance(v, list):
            prev_l = out.get(k) if isinstance(out.get(k), list) else []
            if len(v) > len(prev_l):
                out[k] = list(v)
        elif k == "kernel_report" and isinstance(v, str):
            prev_kr = out.get("kernel_report")
            if not isinstance(prev_kr, str) or len(v) > len(prev_kr):
                out["kernel_report"] = v
        elif k == "note" and isinstance(v, str):
            prev_n = out.get("note") or ""
            if len(v) > len(prev_n):
                out["note"] = v
        elif out.get(k) is None or out.get(k) == "":
            out[k] = v
        elif k == "status" and out.get("status") in ("queued", "running", None) and v not in ("queued", "running"):
            out[k] = v
    return out


def _with_metadata(rows: Any) -> list[dict[str, Any]]:
    """Enrich legacy records without recomputing their metrics."""
    if not isinstance(rows, list):
        return []
    return [
        row if row.get("missing") else {**row, **proposal_metadata(row)}
        for row in rows if isinstance(row, dict)
    ]


def normalize_job(raw: dict[str, Any], *, has_source: bool = False) -> dict[str, Any]:
    """Flatten nested `extra` metrics into a consistent lightweight job summary dict."""
    ex = raw.get("extra") if isinstance(raw.get("extra"), dict) else {}
    rf = ex.get("roofline") if isinstance(ex.get("roofline"), dict) else {}
    spec_ceil = rf.get("spec_ceiling") if isinstance(rf.get("spec_ceiling"), dict) else {}
    pre = ex.get("prebuild") if isinstance(ex.get("prebuild"), dict) else {}
    scr = ex.get("screening") if isinstance(ex.get("screening"), dict) else {}

    parent_ids = [str(x) for x in (raw.get("parent_ids") or ()) if x]
    parent_id = str(raw["parent_id"]) if raw.get("parent_id") else (parent_ids[0] if parent_ids else None)
    if parent_id and parent_id not in parent_ids:
        parent_ids.insert(0, parent_id)

    certs = raw.get("certificates") if isinstance(raw.get("certificates"), list) else []
    certified_count = _si(raw.get("certified_count")) or _si(raw.get("certs")) or len(certs)
    certified = bool(raw.get("certified") or certified_count > 0)

    bs = raw.get("bucket_speedups") or ex.get("bucket_speedups")
    bt = raw.get("bucket_tps") or ex.get("bucket_tps")
    t_step_wall_us = (
        _sf(raw.get("t_step_wall_us"))
        or _sf(ex.get("t_step_wall_us"))
        or _sf(spec_ceil.get("t_step_wall_us"))
    )

    roofline_flags = raw.get("roofline_flags") or rf.get("bottleneck_flags") or []
    kr = raw.get("kernel_report")
    has_kr = bool(isinstance(kr, str) and kr.strip())

    # If roofline wasn't structured in extra, note if kernel_report contains roofline section.
    has_roofline = bool(rf) or (has_kr and ("[Roofline Gap]" in kr or "[Spec Ceiling]" in kr))

    return {
        "id": str(raw.get("id", "")),
        "tier": str(raw.get("tier") or "fast"),
        "agent": str(raw.get("agent") or "unknown"),
        "status": str(raw.get("status") or "done"),
        "parent_id": parent_id,
        "parent_ids": parent_ids,
        "is_ensemble": len(parent_ids) > 1,
        "tags": [str(t) for t in (raw.get("tags") or ()) if t],
        **proposal_metadata(raw),
        "note": str(raw.get("note") or ""),
        "error": raw.get("error"),
        "submitted_at": _sf(raw.get("submitted_at")),
        "started_at": _sf(raw.get("started_at")),
        "finished_at": _sf(raw.get("finished_at")),
        "timestamp_inferred": bool(raw.get("timestamp_inferred", False)),
        "speedup": _sf(raw.get("speedup")),
        "steady_speedup": _sf(raw.get("steady_speedup")) or _sf(ex.get("steady_speedup")),
        "decode_tps": _sf(raw.get("decode_tps")),
        "steady_decode_tps": _sf(raw.get("steady_decode_tps")) or _sf(ex.get("steady_decode_tps")),
        "cold_repeat_tps": _sf(raw.get("cold_repeat_tps")) or _sf(ex.get("cold_repeat_tps")),
        "warmup_gap_pct": _sf(raw.get("warmup_gap_pct")) or _sf(ex.get("warmup_gap_pct")),
        "prefill_tps": _sf(raw.get("prefill_tps")),
        "output_tput": _sf(raw.get("output_tput")) or _sf(ex.get("output_tput")),
        "active_decode_tps": _sf(raw.get("active_decode_tps")) or _sf(ex.get("active_decode_tps")),
        "baseline_tps": _sf(raw.get("baseline_tps")),
        "variance_pct": _sf(raw.get("variance_pct")),
        "token_match": _sf(raw.get("token_match")),
        "max_logit_abs_diff": _sf(raw.get("max_logit_abs_diff")),
        "ttft_s": _sf(raw.get("ttft_s")) or _sf(ex.get("ttft_s")),
        "ttft_p50_ms": _sf(raw.get("ttft_p50_ms")) or _sf(ex.get("ttft_p50_ms")),
        "itl_p50_ms": _sf(raw.get("itl_p50_ms")) or _sf(ex.get("itl_p50_ms")),
        "itl_p90_ms": _sf(raw.get("itl_p90_ms")) or _sf(ex.get("itl_p90_ms")),
        "interactivity_p90": _sf(raw.get("interactivity_p90")) or _sf(ex.get("interactivity_p90")),
        "t_step_wall_us": t_step_wall_us,
        "spec_accept_length": (
            _sf(raw.get("spec_accept_length"))
            or _sf(ex.get("spec_accept_length"))
            or _sf(ex.get("spec_decode_mean_accept_len"))
        ),
        "spec_accept_rate": _sf(raw.get("spec_accept_rate")) or _sf(ex.get("spec_accept_rate")),
        "spec_accept_ratio": _sf(raw.get("spec_accept_ratio")) or _sf(ex.get("spec_accept_ratio")),
        "bucket_speedups": bs if isinstance(bs, dict) else None,
        "bucket_tps": bt if isinstance(bt, dict) else None,
        "roofline_flags": list(roofline_flags) if isinstance(roofline_flags, list) else [],
        "screen_stage": _si(raw.get("screen_stage")) or _si(scr.get("stage")),
        "certified": certified,
        "certified_count": certified_count,
        "engine_boot_id": raw.get("engine_boot_id"),
        "prebuild_s": _sf(pre.get("elapsed_s")),
        "has_kernel_report": has_kr,
        "has_roofline": has_roofline,
        "has_source": has_source,
        # Diffusion fallback metrics
        "throughput_rps": _sf(raw.get("throughput_rps")) or _sf(ex.get("throughput_rps")),
        "e2e_latency_s": _sf(raw.get("e2e_latency_s")) or _sf(ex.get("e2e_latency_s")),
        "denoise_step_ms": _sf(raw.get("denoise_step_ms")) or _sf(ex.get("denoise_step_ms")),
        "fps": _sf(raw.get("fps")) or _sf(ex.get("fps")),
        "rtf": _sf(raw.get("rtf")) or _sf(ex.get("rtf")),
        "latent_cosine": _sf(raw.get("latent_cosine")) or _sf(ex.get("latent_cosine")),
        "ssim": _sf(raw.get("ssim")) or _sf(ex.get("ssim")),
        "psnr_db": _sf(raw.get("psnr_db")) or _sf(ex.get("psnr_db")),
    }


def _add_overview(detail: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Use the same proposal and reference metrics for offline and live inspectors."""
    job = detail["job"]
    jobs = bundle["jobs_by_id"]
    topology = bundle.get("topology") or {}
    tier = next((t for t in topology.get("tiers", []) if t.get("name") == job["tier"]), {})
    baselines = bundle.get("tier_baselines")
    if baselines is None:
        baselines = extract_tier_baselines(
            status=bundle.get("status"), jobs=list(jobs.values()), raw_jobs=bundle.get("raw_jobs", {}),
        )
    baseline = dict(baselines.get(job["tier"], {}))
    if not baseline.get("metric"):
        baseline["metric"] = "agentx_total_tput_per_gpu" if tier.get("has_agentx") else tier.get("metric")
    raw_jobs = bundle.get("raw_jobs", {})
    parents = [
        {**jobs[pid], "extra": raw_jobs.get(pid, {}).get("extra") or {}}
        for pid in job["parent_ids"] if pid in jobs
    ]
    detail["proposal"] = extract_proposal_summary(
        job, patch_inspection=detail.get("patch_inspection"),
        board_messages=bundle.get("board"), jobs_by_id=jobs, micro_runs=bundle.get("micro"),
    )
    detail["comparison"] = build_job_comparison(
        job, tier_baseline=baseline,
        parent_jobs=parents,
        parsed_kernel_report=detail.get("parsed_kernel_report"),
        workload_kind=topology.get("workload_kind", "llm"),
    )
    return detail


def compute_lineage(jobs_by_id: dict[str, dict[str, Any]], jid: str) -> dict[str, Any]:
    """Compute ancestors, direct children, and lineage depth for `jid`."""
    root = jobs_by_id.get(jid)
    if root is None:
        return {"job": None, "depth": 0, "ancestors": [], "children": []}

    ancestors: list[dict[str, Any]] = []
    visited: set[str] = {jid}
    frontier: list[tuple[str, int]] = [(pid, 1) for pid in (root.get("parent_ids") or ())]
    max_depth = 0
    while frontier:
        pid, dist = frontier.pop(0)
        if pid in visited:
            continue
        visited.add(pid)
        max_depth = max(max_depth, dist)
        pjob = jobs_by_id.get(pid)
        if pjob is None:
            ancestors.append({"id": pid, "missing": True, "distance": dist})
            continue
        ancestors.append({
            "id": pjob["id"],
            **{k: pjob[k] for k in _PROPOSAL_FIELDS},
            "agent": pjob["agent"],
            "tier": pjob["tier"],
            "status": pjob["status"],
            "speedup": pjob["speedup"],
            "decode_tps": pjob["decode_tps"],
            "prefill_tps": pjob["prefill_tps"],
            "certified": pjob["certified"],
            "is_ensemble": pjob["is_ensemble"],
            "note": pjob["note"],
            "distance": dist,
        })
        for gp in (pjob.get("parent_ids") or ()):
            if gp not in visited:
                frontier.append((gp, dist + 1))

    children = [
        {
            "id": other["id"],
            **{k: other[k] for k in _PROPOSAL_FIELDS},
            "agent": other["agent"],
            "tier": other["tier"],
            "status": other["status"],
            "speedup": other["speedup"],
            "decode_tps": other["decode_tps"],
            "prefill_tps": other["prefill_tps"],
            "certified": other["certified"],
            "is_ensemble": other["is_ensemble"],
            "note": other["note"],
        }
        for other in sorted(
            jobs_by_id.values(),
            key=lambda x: ((x.get("submitted_at") or 0.0), x["id"]),
        )
        if other["id"] != jid and jid in (other.get("parent_ids") or ())
    ]
    return {"depth": max_depth, "ancestors": ancestors, "children": children}


def summarize_run(
    run_id: str,
    *,
    is_live: bool,
    topology: dict[str, Any],
    jobs: list[dict[str, Any]],
    status: dict[str, Any] | None,
    updated_at: float,
) -> dict[str, Any]:
    """Build compact run card metrics for `/api/dashboard/runs`."""
    done = [j for j in jobs if j.get("status") == "done"]
    scored = [j for j in done if j.get("speedup") is not None]
    best = max(scored, key=lambda j: j["speedup"]) if scored else None
    best_decode_job = max(
        (j for j in done if j.get("decode_tps") is not None),
        key=lambda j: j["decode_tps"],
        default=None,
    )
    best_prefill_job = max(
        (j for j in done if j.get("prefill_tps") is not None),
        key=lambda j: j["prefill_tps"],
        default=None,
    )
    best_spec_job = max(
        (j for j in done if j.get("spec_accept_length") is not None),
        key=lambda j: j["spec_accept_length"],
        default=None,
    )
    best_decode = best_decode_job["decode_tps"] if best_decode_job else None
    best_prefill = best_prefill_job["prefill_tps"] if best_prefill_job else None
    best_spec = best_spec_job["spec_accept_length"] if best_spec_job else None
    ts_list = [j["submitted_at"] for j in jobs if j.get("submitted_at")]
    duration_hours = (
        round((max(ts_list) - min(ts_list)) / 3600.0, 2)
        if len(ts_list) >= 2 and max(ts_list) > min(ts_list)
        else 0.0
    )

    tiers_seen: list[str] = []
    for t in (topology.get("tiers") or ()):
        tn = t.get("name")
        if tn and tn not in tiers_seen:
            tiers_seen.append(tn)
    for j in jobs:
        tn = j.get("tier")
        if tn and tn not in tiers_seen:
            tiers_seen.append(tn)

    reported_total = _si((status or {}).get("jobs"))
    total_jobs = max(len(jobs), reported_total or 0)
    terminal_statuses = {"done", "incorrect", "crashed", "invalid", "invalidated"}
    terminal_jobs = sum(1 for j in jobs if j.get("status") in terminal_statuses)
    pending_jobs = sum(1 for j in jobs if j.get("status") in ("queued", "running"))
    is_partial_snapshot = len(jobs) < total_jobs
    coverage_pct = round(100.0 * len(jobs) / total_jobs, 1) if total_jobs > 0 else 100.0
    loaded_pass_pct = round(100.0 * len(done) / terminal_jobs, 1) if terminal_jobs > 0 else None

    return {
        "id": run_id,
        "name": run_id,
        "is_live": is_live,
        "workload_kind": topology.get("workload_kind", "llm"),
        "engine_kind": topology.get("engine_kind", "unknown"),
        "model_short": topology.get("model_short", run_id),
        "chip": topology.get("chip"),
        "is_pd_disagg": bool(topology.get("is_pd_disagg")),
        "pd_label": (topology.get("pd") or {}).get("label"),
        "spec_method": (topology.get("speculative") or {}).get("method"),
        "tiers": tiers_seen,
        "loaded_jobs": len(jobs),
        "total_jobs": total_jobs,
        "terminal_jobs": terminal_jobs,
        "pending_jobs": pending_jobs,
        "is_partial_snapshot": is_partial_snapshot,
        "coverage_pct": coverage_pct,
        "loaded_pass_pct": loaded_pass_pct,
        "done_jobs": len(done),
        "certified_jobs": sum(1 for j in jobs if j.get("certified")),
        "ensemble_jobs": sum(1 for j in jobs if j.get("is_ensemble")),
        "crashed_jobs": sum(1 for j in jobs if j.get("status") in ("crashed", "invalid", "invalidated")),
        "incorrect_jobs": sum(1 for j in jobs if j.get("status") == "incorrect"),
        "best_speedup": round(best["speedup"], 4) if best else None,
        "best_job_id": best["id"] if best else None,
        "best_decode_tps": round(best_decode, 2) if best_decode is not None else None,
        "best_decode_job_id": best_decode_job["id"] if best_decode_job else None,
        "best_prefill_tps": round(best_prefill, 2) if best_prefill is not None else None,
        "best_prefill_job_id": best_prefill_job["id"] if best_prefill_job else None,
        "best_spec_accept_length": round(best_spec, 3) if best_spec is not None else None,
        "best_spec_job_id": best_spec_job["id"] if best_spec_job else None,
        "duration_hours": duration_hours,
        "updated_at": updated_at,
    }


def build_diff_payload(
    *,
    job_id: str,
    source: str | None,
    base_id: str | None,
    base_label: str,
    base_source: str | None,
    full: bool = False,
) -> dict[str, Any]:
    """Build bounded source + unified diff payload safe for 1.8MB+ mega-ensemble files."""
    if source is None:
        return {
            "job_id": job_id,
            "has_source": False,
            "base_id": base_id,
            "base_label": base_label,
            "has_base_source": False,
            "source_equal": False,
            "comparison_complete": True,
            "compared_lines": 0,
            "source": "",
            "source_truncated": False,
            "total_source_bytes": 0,
            "diff_lines": [],
            "diff_truncated": False,
            "total_diff_lines": 0,
            "added_lines": 0,
            "removed_lines": 0,
        }

    src_bytes = source.encode("utf-8", errors="replace")
    total_bytes = len(src_bytes)
    src_truncated = (not full) and total_bytes > DEFAULT_MAX_SOURCE_BYTES
    src_out = (
        src_bytes[:DEFAULT_MAX_SOURCE_BYTES].decode("utf-8", errors="ignore")
        if src_truncated
        else source
    )

    diff_lines: list[str] = []
    added = 0
    removed = 0
    diff_truncated = False
    total_diff_lines = 0
    source_equal = bool(base_source is not None and source == base_source)
    comparison_complete = True
    compared_lines: int | None = None

    if base_source is not None:
        a_lines = base_source.splitlines()
        b_lines = source.splitlines()
        # For huge files when not `full`, bound diff computation while reporting exact equality & completeness.
        if (not full) and (len(a_lines) + len(b_lines) > 60_000):
            comparison_complete = False
            compared_lines = 20_000
            a_cmp = a_lines[:20_000]
            b_cmp = b_lines[:20_000]
        else:
            comparison_complete = True
            compared_lines = max(len(a_lines), len(b_lines))
            a_cmp = a_lines
            b_cmp = b_lines
        raw_diff = list(
            difflib.unified_diff(
                a_cmp,
                b_cmp,
                fromfile=f"{base_label}.py",
                tofile=f"{job_id}.py",
                n=4,
                lineterm="",
            )
        )
        total_diff_lines = len(raw_diff)
        for ln in raw_diff:
            if ln.startswith("+") and not ln.startswith("+++"):
                added += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                removed += 1
        if (not full) and len(raw_diff) > DEFAULT_MAX_DIFF_LINES:
            diff_lines = raw_diff[:DEFAULT_MAX_DIFF_LINES]
            diff_truncated = True
        else:
            diff_lines = raw_diff

    return {
        "job_id": job_id,
        "has_source": True,
        "base_id": base_id,
        "base_label": base_label,
        "has_base_source": base_source is not None,
        "source_equal": source_equal,
        "comparison_complete": comparison_complete,
        "compared_lines": compared_lines,
        "source": src_out,
        "source_truncated": src_truncated,
        "total_source_bytes": total_bytes,
        "diff_lines": diff_lines,
        "diff_truncated": diff_truncated,
        "total_diff_lines": total_diff_lines,
        "added_lines": added,
        "removed_lines": removed,
    }


class BaseDashboardProvider:
    def list_runs(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def get_board(
        self, run_id: str, *, limit: int = 400, agent: str | None = None, q: str | None = None
    ) -> dict[str, Any] | None:
        raise NotImplementedError

    def get_job_detail(self, run_id: str, job_id: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def get_job_diff(
        self, run_id: str, job_id: str, *, base_id: str | None = None, full: bool = False
    ) -> dict[str, Any] | None:
        raise NotImplementedError


class OfflineRunsProvider(BaseDashboardProvider):
    """Fast, structured offline loader for `runs/` workspaces & exported snapshots."""

    def __init__(
        self,
        runs_dir: str | Path = "runs",
        configs_dir: str | Path | None = "configs",
        profiles_dir: str | Path | None = "profiles",
        candidates_dir: str | Path | None = "candidates",
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self.configs_dir = Path(configs_dir) if configs_dir else None
        self.profiles_dir = Path(profiles_dir) if profiles_dir else None
        self.candidates_dir = Path(candidates_dir) if candidates_dir else None
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _is_safe_path(self, path: Path) -> bool:
        try:
            rp = path.resolve()
        except OSError:
            return False
        for allowed in (self.runs_dir, self.candidates_dir, self.configs_dir, self.profiles_dir):
            if allowed is None:
                continue
            try:
                if rp.is_relative_to(allowed.resolve()):
                    return True
            except OSError:
                continue
        return False

    def _find_matching_config(self, run_dir: Path) -> tuple[Path | None, dict[str, Any] | None]:
        preferred = (
            "config_live.yaml",
            "config_pod.yaml",
            "config_runtime.yaml",
            "config_local.yaml",
        )
        for fname in preferred:
            p = run_dir / fname
            if p.is_file():
                cfg = _read_yaml_safe(p)
                if cfg is not None:
                    return p, cfg
        for p in sorted(run_dir.glob("config*.yaml")):
            cfg = _read_yaml_safe(p)
            if cfg is not None:
                return p, cfg

        if self.configs_dir and self.configs_dir.is_dir():
            def _norm(s: str) -> str:
                s = s.lower().replace("-", "_")
                for suffix in ("_agentx", "_sglang", "_live", "_vllm_omni", "_vllm"):
                    if s.endswith(suffix):
                        s = s[: -len(suffix)]
                return s

            rname_full = run_dir.name.lower().replace("-", "_")
            rname_norm = _norm(run_dir.name)
            best_match: tuple[int, Path, dict[str, Any]] | None = None
            for cp in sorted(self.configs_dir.glob("*.yaml")):
                stem = cp.stem.lower().replace("-", "_")
                score = 0
                if stem == rname_full:
                    score = 100
                elif _norm(cp.stem) == rname_norm:
                    score = 85
                elif stem in rname_full or rname_norm in stem:
                    score = 60 + min(len(stem), len(rname_norm))
                if score > 0 and (best_match is None or score > best_match[0]):
                    cfg = _read_yaml_safe(cp)
                    if cfg is not None:
                        best_match = (score, cp, cfg)
            if best_match is not None:
                return best_match[1], best_match[2]
        return None, None

    def _find_hw_profile(self, run_dir: Path, cfg: dict[str, Any] | None) -> dict[str, Any] | None:
        candidates: list[Path] = []
        if isinstance(cfg, dict) and cfg.get("hw_profile"):
            hp = Path(str(cfg["hw_profile"]))
            if hp.is_file() and self._is_safe_path(hp):
                candidates.append(hp)
        agent_hw = run_dir / "agents" / "agent_1" / "hw_profile.json"
        if agent_hw.is_file():
            candidates.append(agent_hw)

        hay = f"{run_dir.name} {(cfg or {}).get('name', '')}".lower()
        if self.profiles_dir and self.profiles_dir.is_dir():
            if "b300" in hay:
                candidates.append(self.profiles_dir / "b300_hw_profile.json")
            elif "h20" in hay:
                candidates.append(self.profiles_dir / "h20_3e_hw_profile.json")
        if (self.runs_dir / "hw_profile.json").is_file() and "b300" not in hay:
            candidates.append(self.runs_dir / "hw_profile.json")

        for p in candidates:
            if p.is_file():
                data = _read_json_safe(p)
                if isinstance(data, dict) and ("topology" in data or "bandwidth" in data):
                    return data
        return None

    def _snapshot_dirs(self, run_dir: Path) -> list[Path]:
        dirs = [run_dir]
        for sub in sorted(run_dir.iterdir()):
            if not sub.is_dir():
                continue
            n = sub.name
            if n in ("final_summary", "final_artifacts", "final_backup") or n.startswith(
                ("overnight", "finalists")
            ):
                dirs.append(sub)
        return dirs

    def _compute_run_mtime(self, run_dir: Path) -> float:
        mt = 0.0
        try:
            mt = max(mt, run_dir.stat().st_mtime)
        except OSError:
            return 0.0
        for sub_name in ("jobs", "board.jsonl", "micro", "final_summary", "final_artifacts", "final_backup",
                         "baseline_result.json", "baseline_summary.json"):
            p = run_dir / sub_name
            if p.exists():
                try:
                    mt = max(mt, p.stat().st_mtime)
                except OSError:
                    pass
        jobs_dir = run_dir / "jobs"
        if jobs_dir.is_dir():
            # Sample newest job dir mtime quickly.
            for child in jobs_dir.iterdir():
                try:
                    mt = max(mt, child.stat().st_mtime)
                except OSError:
                    pass
        return mt

    def _index_sources(self, run_dir: Path, snap_dirs: list[Path]) -> tuple[dict[str, Path], dict[str, list[Path]]]:
        exact: dict[str, Path] = {}
        by_hms: dict[str, list[Path]] = {}

        # Native jobs/<jid>/candidate.py
        jobs_dir = run_dir / "jobs"
        if jobs_dir.is_dir():
            for cp in jobs_dir.glob("*/candidate.py"):
                exact[cp.parent.name] = cp

        # Structured snapshot directories + final_summary/candidates/*.py
        py_search_dirs = list(snap_dirs)
        cand_sub = run_dir / "final_summary" / "candidates"
        if cand_sub.is_dir():
            py_search_dirs.append(cand_sub)

        for d in py_search_dirs:
            if d == run_dir:
                continue  # skip helper scripts like sched_keeper.py / submit_*.py at run root
            for pyf in sorted(d.glob("*.py")):
                stem = pyf.stem
                m_full = ANY_JID_RE.search(stem)
                if m_full:
                    exact.setdefault(m_full.group(1), pyf)
                m_hms = HMS_PREFIX_RE.match(stem)
                if m_hms:
                    by_hms.setdefault(m_hms.group(1), []).append(pyf)
        return exact, by_hms

    def _load_run_bundle(self, run_dir: Path) -> dict[str, Any] | None:
        run_id = run_dir.name
        mtime = self._compute_run_mtime(run_dir)
        stamp = recovery_stamp(run_dir)
        with self._lock:
            cached = self._cache.get(run_id)
            if cached is not None and cached[0] == mtime and cached[1]["recovery_stamp"] == stamp:
                return cached[1]

        snap_dirs = self._snapshot_dirs(run_dir)
        cfg_path, cfg = self._find_matching_config(run_dir)

        raw_jobs: dict[str, dict[str, Any]] = {}
        precomputed_archives: dict[str, dict[str, Any]] = {}
        status: dict[str, Any] | None = None
        board_messages: list[dict[str, Any]] = []
        micro_runs: list[dict[str, Any]] = []

        def _ingest_job(item: dict[str, Any], default_tier: str = "fast", default_status: str = "done") -> None:
            jid = item.get("id")
            if not jid or not isinstance(jid, str):
                return
            rec = dict(item)
            rec.setdefault("tier", default_tier)
            rec.setdefault("status", default_status)
            if jid in raw_jobs:
                raw_jobs[jid] = _merge_job_records(raw_jobs[jid], rec)
            else:
                raw_jobs[jid] = rec

        # 1. Native JobManager jobs/*/result.json
        jobs_dir = run_dir / "jobs"
        if jobs_dir.is_dir():
            for res_path in sorted(jobs_dir.glob("*/result.json")):
                obj = _read_json_safe(res_path)
                if isinstance(obj, dict) and obj.get("id"):
                    _ingest_job(obj, default_status="queued")

        # 2. Native micro/*/result.json
        micro_dir = run_dir / "micro"
        if micro_dir.is_dir():
            for mp in sorted(micro_dir.glob("*/result.json")):
                obj = _read_json_safe(mp)
                if isinstance(obj, dict) and obj.get("id"):
                    micro_runs.append(obj)
            micro_runs.sort(key=lambda r: float(r.get("created_at") or 0.0), reverse=True)

        # 3. Structured snapshot dirs: status, board, jobs lists, leaderboards, archives, rich single jobs
        found_bulk_jobs = bool(raw_jobs)
        for d in snap_dirs:
            # Status
            for sname in ("status_final.json", "status.json", "status.txt"):
                sp = d / sname
                if sp.is_file():
                    s_obj = _read_json_safe(sp)
                    if isinstance(s_obj, dict) and ("tiers" in s_obj or "jobs" in s_obj):
                        if status is None or (_si(s_obj.get("jobs")) or 0) >= (_si(status.get("jobs")) or 0):
                            status = s_obj

            # Board
            for bname in ("board.jsonl", "board_full.json", "board_all.json", "board_dump.json", "kiln_board.txt"):
                bp = d / bname
                if bp.is_file():
                    msgs = _read_board_file(bp)
                    if len(msgs) > len(board_messages):
                        board_messages = msgs

            # Bulk job lists
            for jname in ("jobs_all.json", "jobs.json", "jobs_recent.json"):
                jp = d / jname
                if jp.is_file():
                    arr = _read_json_safe(jp)
                    if isinstance(arr, list):
                        found_bulk_jobs = True
                        for item in arr:
                            if isinstance(item, dict):
                                _ingest_job(item)

            # Export summary champions (e.g. glm53 overnight_557_archive/export_summary.json)
            exp_p = d / "export_summary.json"
            if exp_p.is_file():
                exp_obj = _read_json_safe(exp_p)
                if isinstance(exp_obj, dict) and isinstance(exp_obj.get("champions"), dict):
                    for cid, cval in exp_obj["champions"].items():
                        if isinstance(cval, dict):
                            _ingest_job({"id": cid, **cval}, default_tier="fast", default_status="done")

            # final_leaderboard_snapshot.json (e.g. inkling2-mini-h20-3e-sglang)
            fls = d / "final_leaderboard_snapshot.json"
            if fls.is_file():
                snap = _read_json_safe(fls)
                if isinstance(snap, dict):
                    for key, tname in (("fast_leaderboard", "fast"), ("slow_leaderboard", "slow")):
                        if isinstance(snap.get(key), list):
                            for row in snap[key]:
                                if isinstance(row, dict):
                                    _ingest_job(row, default_tier=tname, default_status="done")
                    if isinstance(snap.get("summary"), dict) and status is None:
                        st = snap["summary"].get("status")
                        if isinstance(st, dict):
                            status = st

            # Leaderboard files
            for lp in sorted(d.glob("leaderboard_*.*")):
                if lp.suffix not in (".json", ".txt"):
                    continue
                arr = _read_json_safe(lp)
                if isinstance(arr, list):
                    t_guess = "slow" if "slow" in lp.stem else "fast"
                    for row in arr:
                        if isinstance(row, dict):
                            _ingest_job(row, default_tier=t_guess, default_status="done")

            # Archive files (keep richest per tier & harvest job rows)
            for ap in sorted(d.glob("archive_*.*")):
                if ap.suffix not in (".json", ".txt"):
                    continue
                arch = _read_json_safe(ap)
                if not isinstance(arch, dict) or "regimes" not in arch:
                    continue
                atier = str(arch.get("tier") or ("slow" if "slow" in ap.stem else "fast"))
                prev_arch = precomputed_archives.get(atier)
                if prev_arch is None or (_si(arch.get("total_done")) or 0) >= (_si(prev_arch.get("total_done")) or 0):
                    precomputed_archives[atier] = arch
                for row in (arch.get("overall") or ()):
                    if isinstance(row, dict):
                        _ingest_job(row, default_tier=atier, default_status="done")
                for reg in (arch.get("regimes") or {}).values():
                    if isinstance(reg, dict):
                        for row in (reg.get("top") or ()):
                            if isinstance(row, dict):
                                _ingest_job(row, default_tier=atier, default_status="done")
                for rows in (arch.get("submodules") or {}).values():
                    if isinstance(rows, list):
                        for row in rows:
                            if isinstance(row, dict):
                                _ingest_job(row, default_tier=atier, default_status="done")
                for row in (arch.get("stepping_stones") or ()):
                    if isinstance(row, dict):
                        _ingest_job(row, default_tier=atier, default_status="done")

            # Rich individual job_<jid>.json in snapshot dirs
            for jp in sorted(d.glob("job_*.json")):
                if JOB_FILE_RE.match(jp.name):
                    obj = _read_json_safe(jp)
                    if isinstance(obj, dict) and obj.get("id"):
                        _ingest_job(obj)

        # Rich candidate JSONs in final_summary/candidates/<jid>.json
        cand_dir = run_dir / "final_summary" / "candidates"
        if cand_dir.is_dir():
            for cj in sorted(cand_dir.glob("*.json")):
                if CANDIDATE_JSON_RE.match(cj.name):
                    obj = _read_json_safe(cj)
                    if isinstance(obj, dict) and obj.get("id"):
                        _ingest_job(obj)

        # Single-level fallback for work_*/job_<jid>.json and agents/*/job_<jid>.json
        # (only when no full jobs_all / native jobs/ was found, or for work_* verifier records)
        for pattern in ("work_*/job_*.json",):
            for jp in sorted(run_dir.glob(pattern)):
                if JOB_FILE_RE.match(jp.name):
                    obj = _read_json_safe(jp)
                    if isinstance(obj, dict) and obj.get("id"):
                        _ingest_job(obj)
        if not found_bulk_jobs and not precomputed_archives:
            for jp in sorted(run_dir.glob("agents/*/job_*.json")):
                if JOB_FILE_RE.match(jp.name):
                    obj = _read_json_safe(jp)
                    if isinstance(obj, dict) and obj.get("id"):
                        _ingest_job(obj)

        # Skip non-Kiln or empty scratch directories (no jobs, no local config, no board, no archive).
        has_local_cfg = cfg_path is not None and cfg_path.parent == run_dir
        if not raw_jobs and not has_local_cfg and not board_messages and not precomputed_archives:
            return None

        # Index local candidate .py sources.
        exact_src, hms_src = self._index_sources(run_dir, snap_dirs)
        source_map: dict[str, Path] = {}
        for jid, raw in raw_jobs.items():
            sp = exact_src.get(jid)
            if sp is None:
                m_h = HMS_PREFIX_RE.match(jid)
                if m_h and len(hms_src.get(m_h.group(1), ())) == 1:
                    sp = hms_src[m_h.group(1)][0]
            if sp is None and raw.get("candidate_path"):
                cand_p = Path(str(raw["candidate_path"]))
                if cand_p.is_file() and self._is_safe_path(cand_p):
                    sp = cand_p
            if sp is not None and sp.is_file() and self._is_safe_path(sp):
                source_map[jid] = sp

        # Normalize jobs & reconstruct missing timestamps.
        norm_jobs = [normalize_job(raw, has_source=(jid in source_map)) for jid, raw in raw_jobs.items()]
        board_ts = [_sf(m.get("ts")) for m in board_messages if _sf(m.get("ts"))]
        reconstruct_job_timestamps(norm_jobs, anchor_epochs=[t for t in board_ts if t], fallback_epoch=mtime)
        norm_jobs.sort(key=lambda j: ((j.get("submitted_at") or 0.0), j["id"]))

        # Sync inferred timestamps back onto raw_jobs for detail view consistency.
        for nj in norm_jobs:
            raw_jobs[nj["id"]]["submitted_at"] = nj["submitted_at"]

        hw = self._find_hw_profile(run_dir, cfg)
        topology = extract_topology_summary(run_id, cfg, norm_jobs, status=status, hw=hw)

        # Compute archives & Pareto frontiers per tier.
        tiers_present = sorted({j["tier"] for j in norm_jobs}) or [t["name"] for t in topology["tiers"]] or ["fast"]
        archives: dict[str, dict[str, Any]] = {}
        pareto_ids: dict[str, list[str]] = {}
        for tname in tiers_present:
            computed_arch, p_ids = compute_archive_and_pareto(norm_jobs, tier=tname, k=3)
            pareto_ids[tname] = p_ids
            if tname in precomputed_archives:
                pre_arch = dict(precomputed_archives[tname])
                # Merge full-pool tag_regime_matrix from loaded jobs while keeping precomputed suggestions.
                pre_arch.setdefault("merge_suggestions", [])
                pre_arch.setdefault("pd_pair_suggestions", [])
                pre_arch["tag_regime_matrix"] = computed_arch["tag_regime_matrix"]
                archives[tname] = pre_arch
            else:
                archives[tname] = computed_arch
        # Also include an `"all"` aggregate archive when multiple tiers exist.
        if len(tiers_present) > 1:
            all_arch, all_p = compute_archive_and_pareto(norm_jobs, tier=None, k=3)
            archives["all"] = all_arch
            pareto_ids["all"] = all_p

        summary = summarize_run(
            run_id,
            is_live=False,
            topology=topology,
            jobs=norm_jobs,
            status=status,
            updated_at=mtime,
        )

        cfg_yaml = ""
        if cfg_path is not None and cfg_path.is_file():
            try:
                cfg_yaml = cfg_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                cfg_yaml = ""
        elif cfg:
            cfg_yaml = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)

        agent_profiles = extract_agent_profiles(cfg, norm_jobs)

        # Keep the parent index out of all measured-job collections and aggregates.
        run_tiers = sorted(set(tiers_present) | {t["name"] for t in topology["tiers"]})
        recovered = read_recovered_parents(run_dir, norm_jobs, run_tiers) if stamp else {}
        lineage_jobs = {
            jid: {**normalize_job(record), **{k: record[k] for k in _RECOVERY_FIELDS}}
            for jid, record in recovered.items()
        }
        bundle = {
            "recovery_stamp": stamp,
            "recovered_records": recovered,
            "lineage_jobs": lineage_jobs,
            "tier_baselines": extract_tier_baselines(
                status=status, jobs=norm_jobs, raw_jobs=raw_jobs,
                baseline_result=_read_json_safe(run_dir / "baseline_result.json"),
                baseline_summary=_read_json_safe(run_dir / "baseline_summary.json"),
            ),
            "summary": summary,
            "status": status or {"run": run_id, "tiers": topology["tiers"], "jobs": summary["total_jobs"]},
            "config": cfg or {},
            "config_path": str(cfg_path) if cfg_path else None,
            "config_yaml": cfg_yaml,
            "topology": topology,
            "agent_profiles": agent_profiles,
            "hardware": hw,
            "jobs": norm_jobs,
            "jobs_by_id": {j["id"]: j for j in norm_jobs},
            "raw_jobs": raw_jobs,
            "source_map": source_map,
            "archives": archives,
            "pareto_ids": pareto_ids,
            "micro": _with_metadata(micro_runs),
            "board": board_messages,
        }
        with self._lock:
            self._cache[run_id] = (mtime, bundle)
        return bundle

    def _discover_run_dirs(self) -> list[Path]:
        if not self.runs_dir.is_dir():
            return []
        out: list[Path] = []
        for entry in sorted(self.runs_dir.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith((".", "_")) or entry.name == "traces":
                continue
            out.append(entry)
        return out

    def list_runs(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for d in self._discover_run_dirs():
            bundle = self._load_run_bundle(d)
            if bundle is not None:
                summaries.append(bundle["summary"])
        summaries.sort(
            key=lambda s: (
                1 if s["loaded_jobs"] > 0 else 0,
                1 if s["is_pd_disagg"] else 0,
                s["total_jobs"],
                s["updated_at"],
            ),
            reverse=True,
        )
        return summaries

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if "/" in run_id or "\\" in run_id or run_id.startswith("."):
            return None
        d = self.runs_dir / run_id
        if not d.is_dir():
            return None
        b = self._load_run_bundle(d)
        if b is None:
            return None
        return {
            "summary": b["summary"],
            "status": b["status"],
            "config": b["config"],
            "config_path": b["config_path"],
            "config_yaml": b["config_yaml"],
            "topology": b["topology"],
            "agent_profiles": b["agent_profiles"],
            "hardware": b["hardware"],
            "jobs": b["jobs"],
            "lineage_jobs": [{k: j[k] for k in _DAG_FIELDS} for j in b["lineage_jobs"].values()],
            "archives": b["archives"],
            "pareto_ids": b["pareto_ids"],
            "micro": b["micro"],
            "board_count": len(b["board"]),
        }

    def get_board(
        self, run_id: str, *, limit: int = 400, agent: str | None = None, q: str | None = None
    ) -> dict[str, Any] | None:
        d = self.runs_dir / run_id
        if not d.is_dir():
            return None
        b = self._load_run_bundle(d)
        if b is None:
            return None
        msgs = b["board"]
        agents = sorted({str(m.get("agent") or "unknown") for m in msgs})
        filtered = msgs
        if agent:
            filtered = [m for m in filtered if m.get("agent") == agent]
        if q:
            ql = q.lower()
            filtered = [
                m for m in filtered
                if ql in str(m.get("text", "")).lower() or ql in str(m.get("agent", "")).lower()
            ]
        return {
            "total": len(msgs),
            "matched": len(filtered),
            "agents": agents,
            "messages": filtered[-max(1, min(limit, 2000)):],
        }

    def _baseline_source_path(self, workload_kind: str) -> Path | None:
        if self.candidates_dir is None:
            return None
        fname = "baseline_diffusion_forward.py" if workload_kind == "diffusion" else "baseline_forward.py"
        p = self.candidates_dir / fname
        return p if p.is_file() else None

    def _detail_bundle(self, bundle: dict[str, Any], directory: Path) -> dict[str, Any]:
        # Agent exports can fill in rounded leaderboard rows and missing parents.
        # Keep the run's charts, rankings and coverage tied to its original snapshot.
        if "detail_records" not in bundle:
            raw_jobs = dict(bundle["raw_jobs"])
            jobs = dict(bundle["jobs_by_id"])
            for jid, record in read_agent_jobs(directory).items():
                if jid in bundle["lineage_jobs"] and bundle["lineage_jobs"][jid]["status"] != "done":
                    continue
                original = jobs.get(jid)
                if original:
                    if any(original[key] != record[key] for key in ("status", "tier", "agent")):
                        continue
                    record = _merge_job_records(record, raw_jobs[jid])
                raw_jobs[jid] = record
                jobs[jid] = normalize_job(record, has_source=jid in bundle["source_map"])
            bundle["detail_records"] = {
                "jobs_by_id": jobs, "raw_jobs": raw_jobs, "agent_sources": AgentSources(directory),
            }
        return {**bundle, **bundle["detail_records"]}

    def _with_lineage(self, b: dict, directory: Path, job_id: str, base_id: str | None = None) -> dict:
        jobs = {**b["jobs_by_id"], **b["lineage_jobs"]}
        records = {**b["raw_jobs"], **b["recovered_records"]}
        sources = dict(b["source_map"])
        matches = {}
        # Verify only the selected file and its possible diff bases, on demand.
        for jid in dict.fromkeys((job_id, base_id, *jobs.get(job_id, {}).get("parent_ids", []))):
            if jid not in records or jid in sources:
                continue
            if jid in b["recovered_records"]:
                path = verified_source(directory, records[jid])
            else:
                path = b["agent_sources"].find(jid, records[jid].get("source_sha256"))
            if path is not None:
                sources[jid] = path
                matches[jid] = "sha256" if records[jid].get("source_sha256") else "job_id"
        return {
            **b, "jobs_by_id": jobs, "source_map": sources,
            "raw_jobs": records, "source_matches": matches,
        }

    def get_job_detail(self, run_id: str, job_id: str) -> dict[str, Any] | None:
        d = self.runs_dir / run_id
        if not d.is_dir():
            return None
        b = self._load_run_bundle(d)
        if b is None:
            return None
        measured = self._detail_bundle(b, d)
        b = self._with_lineage(measured, d, job_id)
        if job_id not in b["jobs_by_id"]:
            return None
        norm = b["jobs_by_id"][job_id]
        raw = b["raw_jobs"][job_id]
        if norm.get("lineage_recovered"):
            norm = {
                **norm,
                "has_source": job_id in b["source_map"],
                "recovery_evidence": raw["recovery_evidence"],
                "invalidation_evidence": raw["invalidation_evidence"],
            }
        kr = raw.get("kernel_report")
        parsed_kr = parse_kernel_report(kr)
        lineage = compute_lineage(b["jobs_by_id"], job_id)

        src_path = b["source_map"].get(job_id)
        hashes = raw.get("func_ast_hashes")
        patch_names = [name[6:] for name in hashes if name.startswith("patch:")] if isinstance(hashes, dict) else []
        patch_inspection: dict[str, Any] | None = None
        source_bytes = 0
        if src_path is not None and src_path.is_file():
            try:
                text = src_path.read_text(encoding="utf-8", errors="replace")
                source_bytes = len(text.encode("utf-8", errors="replace"))
                patch_inspection = _INSPECTOR_CACHE.inspect(str(src_path), text)
            except OSError:
                pass

        diff_bases: list[dict[str, Any]] = []
        for pid in (norm.get("parent_ids") or ()):
            p_has = pid in b["source_map"]
            pjob = b["jobs_by_id"].get(pid)
            pspd = f" ({pjob['speedup']:.3f}x)" if pjob and pjob["status"] == "done" and pjob.get("speedup") else ""
            diff_bases.append({"id": pid, "label": f"Parent {pid}{pspd}", "has_source": p_has})
        base_p = self._baseline_source_path(b["topology"].get("workload_kind", "llm"))
        diff_bases.append({"id": "baseline", "label": "Baseline forward.py", "has_source": base_p is not None})

        return _add_overview({
            "job": {
                **norm,
                "has_source": src_path is not None,
                "extra": raw.get("extra") if isinstance(raw.get("extra"), dict) else {},
                "certificates": raw.get("certificates") if isinstance(raw.get("certificates"), list) else [],
                "source_sha256": raw.get("source_sha256"),
                "invalidated_reason": raw.get("invalidated_reason"),
            },
            "agent_profile": b["agent_profiles"].get(norm["agent"]),
            "kernel_report": kr,
            "parsed_kernel_report": parsed_kr,
            "lineage": lineage,
            "patch_inspection": patch_inspection,
            "recorded_patch_names": patch_names,
            "source_match": b["source_matches"].get(job_id),
            "has_source": src_path is not None,
            "source_bytes": source_bytes,
            "diff_bases": diff_bases,
        }, b if norm.get("lineage_recovered") else measured)

    def get_job_diff(
        self, run_id: str, job_id: str, *, base_id: str | None = None, full: bool = False
    ) -> dict[str, Any] | None:
        d = self.runs_dir / run_id
        if not d.is_dir():
            return None
        b = self._load_run_bundle(d)
        if b is None:
            return None
        b = self._with_lineage(self._detail_bundle(b, d), d, job_id, base_id)
        if job_id not in b["jobs_by_id"]:
            return None
        norm = b["jobs_by_id"][job_id]
        src_path = b["source_map"].get(job_id)
        source_text = src_path.read_text(encoding="utf-8", errors="replace") if (src_path and src_path.is_file()) else None

        chosen_base = base_id
        if not chosen_base:
            for pid in (norm.get("parent_ids") or ()):
                if pid in b["source_map"]:
                    chosen_base = pid
                    break
            if not chosen_base:
                chosen_base = "baseline"

        base_source: str | None = None
        base_label = chosen_base
        if chosen_base == "baseline":
            bp = self._baseline_source_path(b["topology"].get("workload_kind", "llm"))
            base_label = bp.stem if bp else "baseline_forward"
            if bp and bp.is_file():
                base_source = bp.read_text(encoding="utf-8", errors="replace")
        elif chosen_base in b["source_map"]:
            bp = b["source_map"][chosen_base]
            if bp.is_file():
                base_source = bp.read_text(encoding="utf-8", errors="replace")

        return build_diff_payload(
            job_id=job_id,
            source=source_text,
            base_id=chosen_base,
            base_label=base_label,
            base_source=base_source,
            full=full,
        )


class LiveJobManagerProvider(BaseDashboardProvider):
    """In-process read-only provider attached to an active `kiln serve` JobManager."""

    def __init__(self, mgr: Any, board: Any, micro: Any, run: Any, candidates_dir: str | Path = "candidates") -> None:
        self.mgr = mgr
        self.board = board
        self.micro = micro
        self.run = run
        self.candidates_dir = Path(candidates_dir)

    def _hw_profile(self) -> dict[str, Any] | None:
        try:
            path = self.run.resolve_hw_profile()
            if path is not None:
                from kiln.costmodel.probe import HardwareProfile
                return HardwareProfile.load(path).to_dict()
        except Exception:
            pass
        return None

    def _snapshot(self) -> dict[str, Any]:
        run_id = self.run.name
        cfg = self.run.model_dump()
        st = self.mgr.status()
        with self.mgr.lock:
            raw_jobs = {}
            for jid, job in self.mgr.jobs.items():
                d = asdict(job)
                for k in ("worker_id", "attempt_id", "lease_expires_at"):
                    d.pop(k, None)
                raw_jobs[jid] = d

        norm_jobs = [
            normalize_job(raw, has_source=bool(raw.get("candidate_path") and Path(raw["candidate_path"]).is_file()))
            for raw in raw_jobs.values()
        ]
        norm_jobs.sort(key=lambda j: ((j.get("submitted_at") or 0.0), j["id"]))
        hw = self._hw_profile()
        topology = extract_topology_summary(run_id, cfg, norm_jobs, status=st, hw=hw)

        tiers_present = [t.name for t in self.run.tiers] or ["fast"]
        archives: dict[str, dict[str, Any]] = {}
        pareto_ids: dict[str, list[str]] = {}
        for tname in tiers_present:
            live_arch = dict(self.mgr.archive(tier=tname, k=3))
            comp_arch, p_ids = compute_archive_and_pareto(norm_jobs, tier=tname, k=3)
            live_arch["tag_regime_matrix"] = comp_arch["tag_regime_matrix"]
            archives[tname] = live_arch
            pareto_ids[tname] = p_ids
        if len(tiers_present) > 1:
            all_arch, all_p = compute_archive_and_pareto(norm_jobs, tier=None, k=3)
            archives["all"] = all_arch
            pareto_ids["all"] = all_p

        board_msgs = self.board.read(0.0, 2000)
        micro_runs = self.micro.list_results(limit=50)
        summary = summarize_run(
            run_id,
            is_live=True,
            topology=topology,
            jobs=norm_jobs,
            status=st,
            updated_at=time.time(),
        )
        agent_profiles = extract_agent_profiles(cfg, norm_jobs)
        return {
            "summary": summary,
            "status": st,
            "config": cfg,
            "config_path": None,
            "topology": topology,
            "agent_profiles": agent_profiles,
            "hardware": hw,
            "jobs": norm_jobs,
            "jobs_by_id": {j["id"]: j for j in norm_jobs},
            "raw_jobs": raw_jobs,
            "archives": archives,
            "pareto_ids": pareto_ids,
            "micro": _with_metadata(micro_runs),
            "board": board_msgs,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        return [self._snapshot()["summary"]]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if run_id != self.run.name:
            return None
        snap = self._snapshot()
        return {
            "summary": snap["summary"],
            "status": snap["status"],
            "config": snap["config"],
            "config_path": None,
            "config_yaml": yaml.safe_dump(snap["config"], sort_keys=False, allow_unicode=True) if snap["config"] else "",
            "topology": snap["topology"],
            "agent_profiles": snap["agent_profiles"],
            "hardware": snap["hardware"],
            "jobs": snap["jobs"],
            "archives": snap["archives"],
            "pareto_ids": snap["pareto_ids"],
            "micro": snap["micro"],
            "board_count": len(snap["board"]),
        }

    def get_board(
        self, run_id: str, *, limit: int = 400, agent: str | None = None, q: str | None = None
    ) -> dict[str, Any] | None:
        if run_id != self.run.name:
            return None
        msgs = self.board.read(0.0, 2000)
        agents = sorted({str(m.get("agent") or "unknown") for m in msgs})
        filtered = msgs
        if agent:
            filtered = [m for m in filtered if m.get("agent") == agent]
        if q:
            ql = q.lower()
            filtered = [m for m in filtered if ql in str(m.get("text", "")).lower()]
        return {
            "total": len(msgs),
            "matched": len(filtered),
            "agents": agents,
            "messages": filtered[-max(1, min(limit, 2000)):],
        }

    def _read_job_source(self, jid: str) -> str | None:
        try:
            return str(self.mgr.get_job_source(jid)["source"])
        except Exception:
            return None

    def get_job_detail(self, run_id: str, job_id: str) -> dict[str, Any] | None:
        if run_id != self.run.name:
            return None
        snap = self._snapshot()
        if job_id not in snap["jobs_by_id"]:
            return None
        norm = snap["jobs_by_id"][job_id]
        raw = snap["raw_jobs"][job_id]
        kr = raw.get("kernel_report")
        src = self._read_job_source(job_id)
        patch_inspection = _INSPECTOR_CACHE.inspect(f"live:{run_id}:{job_id}", src) if src is not None else None

        diff_bases: list[dict[str, Any]] = []
        for pid in (norm.get("parent_ids") or ()):
            p_has = self._read_job_source(pid) is not None
            diff_bases.append({"id": pid, "label": f"Parent {pid}", "has_source": p_has})
        base_p = self.candidates_dir / ("baseline_diffusion_forward.py" if snap["topology"]["workload_kind"] == "diffusion" else "baseline_forward.py")
        diff_bases.append({"id": "baseline", "label": "Baseline forward.py", "has_source": base_p.is_file()})

        return _add_overview({
            "job": {
                **norm,
                "extra": raw.get("extra") if isinstance(raw.get("extra"), dict) else {},
                "certificates": raw.get("certificates") if isinstance(raw.get("certificates"), list) else [],
                "source_sha256": raw.get("source_sha256"),
                "invalidated_reason": raw.get("invalidated_reason"),
            },
            "agent_profile": snap["agent_profiles"].get(norm["agent"]),
            "kernel_report": kr,
            "parsed_kernel_report": parse_kernel_report(kr),
            "lineage": compute_lineage(snap["jobs_by_id"], job_id),
            "patch_inspection": patch_inspection,
            "has_source": src is not None,
            "source_bytes": len(src.encode("utf-8", errors="replace")) if src else 0,
            "diff_bases": diff_bases,
        }, snap)

    def get_job_diff(
        self, run_id: str, job_id: str, *, base_id: str | None = None, full: bool = False
    ) -> dict[str, Any] | None:
        if run_id != self.run.name:
            return None
        snap = self._snapshot()
        if job_id not in snap["jobs_by_id"]:
            return None
        norm = snap["jobs_by_id"][job_id]
        src = self._read_job_source(job_id)
        chosen = base_id or (norm["parent_ids"][0] if norm.get("parent_ids") else "baseline")
        base_src: str | None = None
        base_label = chosen
        if chosen == "baseline":
            bp = self.candidates_dir / ("baseline_diffusion_forward.py" if snap["topology"]["workload_kind"] == "diffusion" else "baseline_forward.py")
            base_label = bp.stem
            if bp.is_file():
                base_src = bp.read_text(encoding="utf-8", errors="replace")
        else:
            base_src = self._read_job_source(chosen)
        return build_diff_payload(
            job_id=job_id,
            source=src,
            base_id=chosen,
            base_label=base_label,
            base_source=base_src,
            full=full,
        )


class RemoteKilnServerProvider(BaseDashboardProvider):
    """Read-only HTTP client polling a live remote `kiln serve` instance."""

    def __init__(self, server_url: str, headers: dict[str, str] | None = None) -> None:
        self.server_url = server_url.rstrip("/").replace("://0.0.0.0:", "://127.0.0.1:")
        self._client = httpx.Client(trust_env=False, timeout=8.0, headers=headers or {})

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            r = self._client.get(f"{self.server_url}{path}", params=params)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return None

    def _remote_run_id(self) -> str | None:
        st = self._get("/status")
        if isinstance(st, dict) and st.get("run"):
            return str(st["run"])
        return None

    def list_runs(self) -> list[dict[str, Any]]:
        st = self._get("/status")
        if not isinstance(st, dict) or not st.get("run"):
            return []
        run_id = str(st["run"])
        jobs_raw = self._get("/jobs", {"limit": 500}) or []
        norm_jobs = [normalize_job(j, has_source=True) for j in jobs_raw if isinstance(j, dict)]
        hw_resp = self._get("/hardware") or {}
        hw = hw_resp.get("profile") if isinstance(hw_resp, dict) else None
        topo = extract_topology_summary(run_id, None, norm_jobs, status=st, hw=hw)
        return [
            summarize_run(
                run_id,
                is_live=True,
                topology=topo,
                jobs=norm_jobs,
                status=st,
                updated_at=time.time(),
            )
        ]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        # Prefer full dashboard bundle when the remote `kiln serve` mounts `/api/dashboard`.
        dash = self._get(f"/api/dashboard/runs/{run_id}")
        if isinstance(dash, dict) and isinstance(dash.get("summary"), dict):
            out = dict(dash)
            out["summary"] = {**dash["summary"], "is_live": True}
            for key in ("jobs", "lineage_jobs", "micro"):
                out[key] = _with_metadata(dash.get(key))
            return out

        st = self._get("/status")
        if not isinstance(st, dict) or str(st.get("run")) != run_id:
            return None
        jobs_raw = self._get("/jobs", {"limit": 500}) or []
        norm_jobs = [normalize_job(j, has_source=True) for j in jobs_raw if isinstance(j, dict)]
        norm_jobs.sort(key=lambda j: ((j.get("submitted_at") or 0.0), j["id"]))
        hw_resp = self._get("/hardware") or {}
        hw = hw_resp.get("profile") if isinstance(hw_resp, dict) else None
        topo = extract_topology_summary(run_id, None, norm_jobs, status=st, hw=hw)
        tiers = [t["tier"] for t in (st.get("tiers") or ()) if isinstance(t, dict) and t.get("tier")] or ["fast"]
        archives: dict[str, Any] = {}
        pareto_ids: dict[str, list[str]] = {}
        for t in tiers:
            a = self._get("/archive", {"tier": t, "k": 3})
            comp, p_ids = compute_archive_and_pareto(norm_jobs, tier=t, k=3)
            if isinstance(a, dict):
                merged_a = dict(a)
                merged_a["tag_regime_matrix"] = comp["tag_regime_matrix"]
                archives[t] = merged_a
            else:
                archives[t] = comp
            pareto_ids[t] = p_ids
        board = self._get("/board", {"limit": 200}) or []
        micro = self._get("/micro", {"limit": 50}) or []
        summary = summarize_run(
            run_id, is_live=True, topology=topo, jobs=norm_jobs, status=st, updated_at=time.time()
        )
        return {
            "summary": summary,
            "status": st,
            "config": {},
            "config_path": None,
            "config_yaml": "",
            "topology": topo,
            "agent_profiles": extract_agent_profiles(None, norm_jobs),
            "hardware": hw,
            "jobs": norm_jobs,
            "archives": archives,
            "pareto_ids": pareto_ids,
            "micro": _with_metadata(micro),
            "board_count": len(board) if isinstance(board, list) else 0,
        }

    def get_board(
        self, run_id: str, *, limit: int = 400, agent: str | None = None, q: str | None = None
    ) -> dict[str, Any] | None:
        if self._remote_run_id() != run_id:
            return None
        msgs = self._get("/board", {"limit": min(limit, 1000)}) or []
        if not isinstance(msgs, list):
            msgs = []
        agents = sorted({str(m.get("agent") or "unknown") for m in msgs if isinstance(m, dict)})
        filtered = [m for m in msgs if isinstance(m, dict)]
        if agent:
            filtered = [m for m in filtered if m.get("agent") == agent]
        if q:
            ql = q.lower()
            filtered = [m for m in filtered if ql in str(m.get("text", "")).lower()]
        return {"total": len(msgs), "matched": len(filtered), "agents": agents, "messages": filtered}

    def get_job_detail(self, run_id: str, job_id: str) -> dict[str, Any] | None:
        status = self._get("/status")
        if not isinstance(status, dict) or status.get("run") != run_id:
            return None
        dash = self._get(f"/api/dashboard/runs/{run_id}/jobs/{job_id}")
        if isinstance(dash, dict) and dash.get("proposal") and dash.get("comparison"):
            job = dash.get("job")
            if isinstance(job, dict):
                meta = proposal_metadata(job)
                dash["job"] = {**job, **meta}
                if not job.get("title") and meta["title"]:
                    dash["proposal"] = {**dash["proposal"], "headline": meta["title"]}
            lineage = dash.get("lineage")
            if isinstance(lineage, dict):
                for key in ("ancestors", "children"):
                    lineage[key] = _with_metadata(lineage.get(key))
            return dash
        raw = self._get(f"/jobs/{job_id}")
        if not isinstance(raw, dict):
            return None
        lin = self._get(f"/jobs/{job_id}/lineage") or {"depth": 0, "ancestors": [], "children": []}
        src_obj = self._get(f"/jobs/{job_id}/source")
        src = src_obj.get("source") if isinstance(src_obj, dict) else None
        norm = normalize_job(raw, has_source=src is not None)
        kr = raw.get("kernel_report")
        diff_bases = [
            {"id": pid, "label": f"Parent {pid}", "has_source": True}
            for pid in (norm.get("parent_ids") or ())
        ]
        jobs = {p["id"]: normalize_job(p) for p in lin.get("ancestors", [])
                if p.get("id") and p.get("tier") and not p.get("missing")}
        jobs[job_id] = norm
        return _add_overview({
            "job": {
                **norm,
                "extra": raw.get("extra") if isinstance(raw.get("extra"), dict) else {},
                "certificates": raw.get("certificates") if isinstance(raw.get("certificates"), list) else [],
                "source_sha256": raw.get("source_sha256"),
                "invalidated_reason": raw.get("invalidated_reason"),
            },
            "kernel_report": kr,
            "parsed_kernel_report": parse_kernel_report(kr),
            "lineage": {
                "depth": lin.get("depth", 0),
                "ancestors": _with_metadata(lin.get("ancestors")),
                "children": _with_metadata(lin.get("children")),
            },
            "patch_inspection": _INSPECTOR_CACHE.inspect(f"remote:{run_id}:{job_id}", src) if src else None,
            "has_source": src is not None,
            "source_bytes": len(src.encode("utf-8", errors="replace")) if src else 0,
            "diff_bases": diff_bases,
        }, {
            "status": status, "jobs_by_id": jobs, "raw_jobs": {job_id: raw},
            "topology": extract_topology_summary(run_id, None, list(jobs.values()), status=status),
        })

    def get_job_diff(
        self, run_id: str, job_id: str, *, base_id: str | None = None, full: bool = False
    ) -> dict[str, Any] | None:
        if self._remote_run_id() != run_id:
            return None
        raw = self._get(f"/jobs/{job_id}")
        if not isinstance(raw, dict):
            return None
        src_obj = self._get(f"/jobs/{job_id}/source")
        src = src_obj.get("source") if isinstance(src_obj, dict) else None
        norm = normalize_job(raw, has_source=src is not None)
        chosen = base_id or (norm["parent_ids"][0] if norm.get("parent_ids") else None)
        base_src = None
        if chosen and chosen != "baseline":
            b_obj = self._get(f"/jobs/{chosen}/source")
            base_src = b_obj.get("source") if isinstance(b_obj, dict) else None
        return build_diff_payload(
            job_id=job_id,
            source=src,
            base_id=chosen,
            base_label=chosen or "none",
            base_source=base_src,
            full=full,
        )


class CompositeDashboardProvider(BaseDashboardProvider):
    """Combines an optional primary live/remote provider with an offline `runs/` provider."""

    def __init__(
        self,
        live: BaseDashboardProvider | None = None,
        offline: BaseDashboardProvider | None = None,
    ) -> None:
        self.live = live
        self.offline = offline

    def list_runs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        if self.live is not None:
            for s in self.live.list_runs():
                out.append(s)
                seen.add(s["id"])
        if self.offline is not None:
            for s in self.offline.list_runs():
                if s["id"] not in seen:
                    out.append(s)
                    seen.add(s["id"])
        return out

    def _dispatch(self, method: str, run_id: str, *args: Any, **kwargs: Any) -> Any:
        if self.live is not None:
            res = getattr(self.live, method)(run_id, *args, **kwargs)
            if res is not None:
                return res
        if self.offline is not None:
            return getattr(self.offline, method)(run_id, *args, **kwargs)
        return None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        live_res = self.live.get_run(run_id) if self.live is not None else None
        if live_res is not None:
            if not live_res.get("config") and self.offline is not None:
                off_res = self.offline.get_run(run_id)
                if off_res is not None and off_res.get("config"):
                    live_res = dict(live_res)
                    live_res["config"] = off_res["config"]
                    live_res["config_path"] = off_res.get("config_path")
                    live_res["config_yaml"] = off_res.get("config_yaml", "")
                    if not live_res.get("hardware") and off_res.get("hardware"):
                        live_res["hardware"] = off_res["hardware"]
                    live_res["topology"] = extract_topology_summary(
                        run_id,
                        off_res["config"],
                        live_res.get("jobs") or [],
                        status=live_res.get("status"),
                        hw=live_res.get("hardware"),
                    )
                    live_res["agent_profiles"] = extract_agent_profiles(
                        off_res["config"], live_res.get("jobs") or []
                    )
            return live_res
        if self.offline is not None:
            return self.offline.get_run(run_id)
        return None

    def get_board(
        self, run_id: str, *, limit: int = 400, agent: str | None = None, q: str | None = None
    ) -> dict[str, Any] | None:
        return self._dispatch("get_board", run_id, limit=limit, agent=agent, q=q)

    def get_job_detail(self, run_id: str, job_id: str) -> dict[str, Any] | None:
        return self._dispatch("get_job_detail", run_id, job_id)

    def get_job_diff(
        self, run_id: str, job_id: str, *, base_id: str | None = None, full: bool = False
    ) -> dict[str, Any] | None:
        return self._dispatch("get_job_diff", run_id, job_id, base_id=base_id, full=full)
