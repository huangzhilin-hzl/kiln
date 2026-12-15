"""Offline lineage may use recovered ancestors without changing the scored snapshot."""
import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kiln.dashboard.api import create_dashboard_app


RUN = "/api/dashboard/runs/demo"
CHILD = "002956-753e41"
PARENT = "001642-6ab88c"
ANCESTOR = "000412-c7246d"


@pytest.fixture
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KILN_TOKEN", raising=False)
    run = tmp_path / "demo"
    index = run / "lineage_recovery" / "parents.json"
    index.parent.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"jobs": 4, "tiers": [{"name": "fast"}]}))
    (run / "jobs.json").write_text(json.dumps([{
        "id": CHILD, "tier": "fast", "agent": "agent_5", "parent_ids": [PARENT],
        "status": "done", "speedup": 1.076, "submitted_at": 1797265796.1,
    }]))
    app = create_dashboard_app(runs_dir=tmp_path, configs_dir=None, profiles_dir=None, candidates_dir=None)
    with TestClient(app) as client:
        yield client, index


def _node(jid=PARENT, **fields):
    return {
        "id": jid, "record_type": "log_summary", "agent": "agent_4", "parent_ids": None,
        "status_at_capture": "done", "speedup_at_capture": 1.25, "speedup_rounded": True,
        **fields,
    }


def _write_index(index, *nodes):
    index.write_text(json.dumps({"run": "demo", "nodes": nodes}))


def test_recovery_only_adds_referenced_ancestors_and_refreshes_cached_details(dashboard):
    client, index = dashboard
    before = client.get(RUN).json()
    assert before["lineage_jobs"] == []
    assert client.get(f"{RUN}/jobs/{PARENT}").status_code == 404

    parent = _node(parent_ids=[ANCESTOR])
    unrelated = _node("005728-74fc6f", children_in_reconstruction=[CHILD])
    _write_index(index, unrelated, _node(CHILD), _node(ANCESTOR, scope="upstream"), parent, parent)
    after = client.get(RUN).json()
    for key in ("jobs", "summary", "archives", "pareto_ids", "agent_profiles"):
        assert after[key] == before[key]
    assert after["summary"]["coverage_pct"] == 25
    assert after["summary"]["best_job_id"] == CHILD
    assert sorted(job["id"] for job in after["lineage_jobs"]) == sorted([PARENT, ANCESTOR])
    assert client.get(f"{RUN}/jobs/{unrelated['id']}").status_code == 404

    child = client.get(f"{RUN}/jobs/{CHILD}").json()
    assert child["job"]["speedup"] == 1.076
    assert [(j["id"], j["distance"]) for j in child["lineage"]["ancestors"]] == [
        (PARENT, 1), (ANCESTOR, 2),
    ]
    detail = client.get(f"{RUN}/jobs/{ANCESTOR}").json()
    assert [j["id"] for j in detail["lineage"]["children"]] == [PARENT]
    job = detail["job"]
    assert job["lineage_recovered"] and job["recovery_type"] == "log_summary"
    assert job["speedup_rounded"] and job["speedup"] == 1.25
    assert job["submitted_at"] is None
    assert job["parent_ids"] == [] and job["parent_ids_known"] is False

    _write_index(index, _node(parent_ids=[]))
    root, = client.get(RUN).json()["lineage_jobs"]
    assert root["parent_ids"] == [] and root["parent_ids_known"] is True
    assert client.get(f"{RUN}/jobs/{ANCESTOR}").status_code == 404
    index.unlink()
    assert client.get(RUN).json()["lineage_jobs"] == []
    assert client.get(f"{RUN}/jobs/{PARENT}").status_code == 404


@pytest.mark.parametrize("path", ["agents/agent_4/candidates/parent_job.log", "agents/agent_4/parent_job.json"])
def test_invalidation_overrides_the_saved_result_in_graph_and_drawer(dashboard, path):
    client, index = dashboard
    run = index.parents[1]
    evidence = {"path": path, "line": 2}
    invalidation = {"path": "agents/agent_5/agent.log", "line": 1}
    record = run / evidence["path"]
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({
        "id": PARENT, "agent": "agent_4", "tier": "fast", "status": "done",
        "title": "Align MoE", "parent_ids": [], "speedup": 1.25, "extra": {"steady_decode_tps": 1750},
    }, indent=2))
    log = run / invalidation["path"]
    log.parent.mkdir()
    log.write_text(json.dumps([PARENT, "invalidated"]))
    _write_index(index, _node(
        record_type="job_snapshot", parent_ids=[], speedup_rounded=False,
        evidence=[evidence], invalidation_evidence=invalidation,
    ))
    graph_job, = client.get(RUN).json()["lineage_jobs"]
    detail = client.get(f"{RUN}/jobs/{PARENT}").json()
    for job in (graph_job, detail["job"]):
        assert job["title"] == "Align MoE"
        assert job["status_at_capture"] == "done" and job["status"] == "invalidated"
        assert job["speedup"] == 1.25 and job["recovery_type"] == "job_snapshot"
    assert detail["job"]["invalidation_evidence"] == invalidation
    assert detail["job"]["recovery_evidence"] == evidence
    assert detail["job"]["extra"]["steady_decode_tps"] == 1750
    child = client.get(f"{RUN}/jobs/{CHILD}").json()
    assert child["lineage"]["ancestors"][0]["status"] == "invalidated"
    assert child["lineage"]["ancestors"][0]["title"] == "Align MoE"
    assert child["diff_bases"][0]["label"] == f"Parent {PARENT}"
    assert detail["comparison"]["verdict"]["speedup"] is None
    assert child["comparison"]["vs_parents"] == []


@pytest.mark.parametrize("contents", [
    '{"run":', json.dumps({"run": "other", "nodes": [_node()]}),
    json.dumps({"run": "demo", "nodes": [None, {}, _node(agent=[]), _node("../parent")]}),
])
def test_broken_or_wrong_run_index_leaves_snapshot_readable(dashboard, contents):
    client, index = dashboard
    index.write_text(contents)
    run = client.get(RUN).json()
    assert run["lineage_jobs"] == [] and run["jobs"][0]["id"] == CHILD
    assert client.get(f"{RUN}/jobs/{PARENT}").status_code == 404


def test_recovery_cannot_read_evidence_from_another_run(dashboard):
    client, index = dashboard
    run = index.parents[1]
    outside = run.parent / "other" / "parent_job.log"
    outside.parent.mkdir()
    outside.write_text(json.dumps({
        "id": PARENT, "agent": "agent_4", "tier": "fast", "status": "done",
        "speedup": 1.25, "note": "private evidence from another run",
    }))
    link = run / "agents" / "agent_4" / "parent_job.log"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    for path in ("../other/parent_job.log", "agents/agent_4/parent_job.log"):
        _write_index(index, _node(record_type="job_snapshot", evidence=[{"path": path, "line": 1}]))
        detail = client.get(f"{RUN}/jobs/{PARENT}")
        assert detail.status_code == 200
        assert "private evidence" not in detail.text and path not in detail.text


def test_review_source_is_rechecked_against_the_original_job_hash(dashboard):
    client, index = dashboard
    run = index.parents[1]
    source = run / "agents" / "agent_4" / "candidates" / f"review_{PARENT}.py"
    source.parent.mkdir(parents=True)
    source.write_text("def make_forward(model):\n    return model\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    record = source.with_name("parent_job.log")
    record.write_text(json.dumps({
        "id": PARENT, "agent": "agent_4", "tier": "fast", "status": "done",
        "source_sha256": digest, "parent_ids": [], "speedup": 1.25,
    }))
    _write_index(index, _node(
        record_type="job_snapshot", parent_ids=[],
        evidence=[{"path": str(record.relative_to(run)), "line": 1}],
        source={"path": str(source.relative_to(run)), "sha256": digest, "matched_job_sha256": True},
    ))
    url = f"{RUN}/jobs/{PARENT}"
    assert client.get(url).json()["has_source"] is True
    assert client.get(f"{url}/diff").json()["source"] == source.read_text()
    source.write_text("# unrelated edit\n")
    assert client.get(url).json()["has_source"] is False
    diff = client.get(f"{url}/diff")
    assert diff.status_code == 200
    assert diff.json()["has_source"] is False and not diff.json()["source"]
