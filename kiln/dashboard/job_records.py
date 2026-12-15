"""Supplement offline dashboard snapshots with completed jobs saved by agents."""
from __future__ import annotations

import hashlib
import json
import math
import re
from functools import cached_property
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


class AgentSources:
    """Resolve local review copies without reading the whole archive at startup."""

    def __init__(self, run_dir: Path):
        self.root = run_dir

    def _directories(self):
        if self.root.is_symlink():
            return
        for folder in sorted(self.root.glob("work_*")):
            if not folder.is_symlink() and folder.is_dir():
                yield folder
        agents = self.root / "agents"
        if not agents.is_symlink():
            for folder in sorted(agents.glob("*")):
                if not folder.is_symlink() and folder.is_dir():
                    candidates = folder / "candidates"
                    if not candidates.is_symlink() and candidates.is_dir():
                        yield candidates
                    yield folder

    def _digest(self, path: Path) -> str | None:
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
                return None
            if not path.resolve().is_relative_to(self.root.resolve()):
                return None
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, RuntimeError):
            return None

    @cached_property
    def _by_hash(self) -> dict[str, Path]:
        # Arbitrary agent filenames are usable only with the original submission hash.
        index = {}
        for directory in self._directories():
            for path in sorted(directory.glob("*.py")):
                digest = self._digest(path)
                if digest:
                    index.setdefault(digest, path)
        return index

    def find(self, job_id: str, expected: str | None) -> Path | None:
        if not _JOB_ID.fullmatch(job_id):
            return None
        copies = {}
        for directory in self._directories():
            for name in (f"review_{job_id}.py", f"inspect_{job_id}.py", f"{job_id}.py"):
                path = directory / name
                digest = self._digest(path)
                if digest:
                    if digest == expected:
                        return path
                    copies[digest] = path
        if not expected:
            # Older leaderboard exports have only a job ID. Reject conflicting copies.
            return next(iter(copies.values())) if len(copies) == 1 else None
        if isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected):
            path = self._by_hash.get(expected)
            if path and self._digest(path) == expected:
                return path
        return None
