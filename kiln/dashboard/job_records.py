"""Supplement offline dashboard snapshots with completed jobs saved by agents."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path


_JOB_ID = re.compile(r"(?:[01][0-9]|2[0-3])[0-5][0-9][0-5][0-9]-[0-9a-f]{6}")
_MAX_JOB_BYTES = 1024 * 1024


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite job metric")
    return number


def read_agent_jobs(run_dir: Path) -> dict[str, dict]:
    """Read only single-job snapshots in this run, keyed by their complete server ID."""
    agents = run_dir / "agents"
    if run_dir.is_symlink() or agents.is_symlink() or not agents.is_dir():
        return {}

    records: dict[str, dict] = {}
    for folder in sorted(agents.glob("*")):
        if folder.is_symlink() or not folder.is_dir():
            continue
        # Some agents save a complete JSON result as candidates/<name>.log.
        # Never extract snippets from a transcript or from multi-job output.
        paths = sorted(folder.glob("*job*.json"))
        candidates = folder / "candidates"
        if not candidates.is_symlink() and candidates.is_dir():
            paths.extend(sorted(candidates.glob("*.json")))
            paths.extend(sorted(candidates.glob("*.log")))
        for path in paths:
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_JOB_BYTES:
                    continue
                data = json.loads(path.read_bytes(), parse_float=_finite_float, parse_constant=_finite_float)
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(data, dict) or data.get("status") != "done":
                continue
            if path.parent == candidates and not re.fullmatch(r"[0-9a-f]{64}", str(data.get("source_sha256"))):
                continue
            jid = data.get("id")
            if not isinstance(jid, str) or not _JOB_ID.fullmatch(jid):
                continue
            if any(data.get(key, run_dir.name) != run_dir.name for key in ("run", "run_id")):
                continue
            if any(not isinstance(data.get(k), str) or not data[k].strip() for k in ("agent", "tier")):
                continue
            if type(data.get("speedup")) not in (int, float) or data["speedup"] <= 0:
                continue
            if not isinstance(data.get("extra", {}), dict):
                continue
            if any(not isinstance(data.get(k, []), list) for k in ("parent_ids", "tags", "certificates")):
                continue

            # An agent may have saved another agent's result. Prefer the submitter's own copy.
            if jid not in records or data["agent"] == folder.name:
                data.pop("candidate_path", None)
                data.get("extra", {}).pop("export", None)
                records[jid] = data
    return records
