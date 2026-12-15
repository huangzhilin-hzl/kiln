"""Read the offline parent index without adding observations to scored jobs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .job_records import _JOB_ID, _MAX_JOB_BYTES, _finite_float


_INDEX = Path("lineage_recovery/parents.json")
_MAX_INDEX_BYTES = 8 * 1024 * 1024


def recovery_stamp(directory: Path) -> tuple[int, int, int] | None:
    """Track changes separately from the run's measurement timestamps."""
    path = directory / _INDEX
    try:
        if directory.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        info = path.stat()
        return info.st_mtime_ns, info.st_ctime_ns, info.st_size
    except OSError:
        return None


def _read_object(path: Path, limit: int) -> dict[str, Any]:
    try:
        if not path.is_file() or path.stat().st_size > limit:
            return {}
        value = json.loads(path.read_bytes(), parse_float=_finite_float, parse_constant=_finite_float)
    except (ValueError, OSError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _agent_file(directory: Path, relative: Any) -> Path | None:
    """Resolve only local agent files, never absolute paths or linked subtrees."""
    if not isinstance(relative, str) or "\x00" in relative or "\\" in relative:
        return None
    parts = Path(relative).parts
    if len(parts) not in (3, 4) or parts[0] != "agents" or ".." in parts:
        return None
    if len(parts) == 4 and parts[2] != "candidates":
        return None
    path = directory
    for name in parts:
        path /= name
        if path.is_symlink():
            return None
    return path


def _reference(directory: Path, ref: Any) -> dict[str, Any] | None:
    if not isinstance(ref, dict) or type(ref.get("line")) is not int or ref["line"] < 1:
        return None
    path = _agent_file(directory, ref.get("path"))
    if path is None or path.suffix not in (".log", ".json"):
        return None
    return {"path": str(path.relative_to(directory)), "line": ref["line"]}


def _snapshot(directory: Path, ref: dict | None, row: dict) -> dict:
    """The index remains usable when the original single-job export is absent."""
    if not ref or row["record_type"] != "job_snapshot":
        return {}
    obj = _read_object(directory / ref["path"], _MAX_JOB_BYTES)
    if any(obj.get(key, directory.name) != directory.name for key in ("run", "run_id")):
        return {}
    if obj.get("id") != row["id"] or obj.get("agent") != row["agent"]:
        return {}
    if obj.get("status") != row["status_at_capture"] or not isinstance(obj.get("tier"), str):
        return {}
    if row.get("tier") and obj["tier"] != row["tier"]:
        return {}
    if row.get("parent_ids") is not None and obj.get("parent_ids") != row["parent_ids"]:
        return {}
    if not isinstance(obj.get("extra", {}), dict) or any(
        not isinstance(obj.get(key, []), list) for key in ("tags", "certificates")
    ):
        return {}
    obj.get("extra", {}).pop("export", None)
    return obj


def verified_source(directory: Path, record: dict) -> Path | None:
    """A review copy is usable only if its bytes match the recorded job hash."""
    try:
        path = _agent_file(directory, record.get("_source_path"))
        if path is None or path.suffix != ".py":
            return None
        if path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
            if hashlib.sha256(path.read_bytes()).hexdigest() == record["source_sha256"]:
                return path
    except (OSError, ValueError):
        pass
    return None


def _record(directory: Path, row: dict, default_tier: str) -> dict | None:
    if row.get("record_type") not in ("job_snapshot", "log_summary"):
        return None
    if not isinstance(row.get("agent"), str) or not row["agent"].strip():
        return None
    captured = row.get("status_at_capture")
    if captured not in ("done", "incorrect", "crashed", "invalid", "invalidated", "cancelled"):
        return None
    for key in ("speedup_at_capture", "decode_tps", "started_at", "finished_at"):
        value = row.get(key)
        if value is not None and (type(value) not in (int, float) or value < 0 or not math.isfinite(value)):
            return None
    refs = row.get("evidence")
    evidence = _reference(directory, refs[0]) if isinstance(refs, list) and refs else None
    invalid = _reference(directory, row.get("invalidation_evidence"))
    if row.get("invalidation_evidence") is not None and not invalid:
        return None
    obj = _snapshot(directory, evidence, row)
    parents = row.get("parent_ids")
    if parents is None:
        parents = obj.get("parent_ids")
    if parents is not None and (not isinstance(parents, list) or any(
        not isinstance(pid, str) or not _JOB_ID.fullmatch(pid) or pid == row["id"] for pid in parents
    )):
        return None
    source = row.get("source")
    if (
        isinstance(source, dict) and source.get("matched_job_sha256") is True
        and obj.get("source_sha256") and obj["source_sha256"] == source.get("sha256")
    ):
        obj["_source_path"] = source.get("path")
    else:
        obj.pop("_source_path", None)
    tier = obj.get("tier") or row.get("tier")
    obj.update(
        id=row["id"], agent=row["agent"], tier=tier if isinstance(tier, str) and tier else default_tier,
        status="invalidated" if invalid else captured, status_at_capture=captured,
        parent_id=parents[0] if parents else None, parent_ids=list(dict.fromkeys(parents or [])),
        parent_ids_known=parents is not None, lineage_recovered=True, recovery_type=row["record_type"],
        recovery_evidence=evidence, invalidation_evidence=invalid, speedup_rounded=row.get("speedup_rounded") is True,
    )
    for key in ("speedup", "decode_tps", "started_at", "finished_at"):
        if obj.get(key) is None:
            obj[key] = row.get("speedup_at_capture" if key == "speedup" else key)
    return obj


def read_recovered_parents(directory: Path, jobs: list[dict], tiers: list[str]) -> dict[str, dict]:
    """Follow only actual parent references, stopping at every original snapshot ID."""
    if recovery_stamp(directory) is None:
        return {}
    index = _read_object(directory / _INDEX, _MAX_INDEX_BYTES)
    if index.get("run") != directory.name or not isinstance(index.get("nodes"), list):
        return {}
    rows = {}
    for row in index["nodes"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not _JOB_ID.fullmatch(row["id"]):
            continue
        if any(row.get(key, directory.name) != directory.name for key in ("run", "run_id")):
            continue
        # A repeated ID cannot turn an invalidated observation back into a valid one.
        if row["id"] not in rows or row.get("invalidation_evidence") or row.get("status_at_capture") == "invalidated":
            rows[row["id"]] = row

    default_tier = tiers[0] if len(tiers) == 1 else "unknown"
    seen = {j["id"] for j in jobs}
    pending = [pid for j in jobs for pid in j["parent_ids"]]
    records = {}
    while pending:
        jid = pending.pop()
        if jid in seen or jid not in rows:
            continue
        seen.add(jid)
        try:
            record = _record(directory, rows[jid], default_tier)
        except (OSError, ValueError, OverflowError):
            continue
        if record:
            records[jid] = record
            pending.extend(record["parent_ids"])
    return records
