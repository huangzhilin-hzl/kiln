import json

import pytest
from fastapi.testclient import TestClient

from kiln.config import RunConfig
from kiln.dashboard.loader import OfflineRunsProvider, RemoteKilnServerProvider, normalize_job
from kiln.server.app import create_app


@pytest.mark.parametrize(("note", "version", "subject", "kind"), [
    ("v44 + 060648-fused KDA attention mHC MC+QKV TP8 shadow. Preserve original outputs.",
     "v44", "KDA mHC + QKV 融合", "影子验证"),
    ("v44 isolated production KDA mHC multicast TP8 QKV M6/12. 061955 live shadow exact.",
     "v44", "KDA mHC 多播 QKV M6/12", "生效验证"),
    ("v48 30-patch ALL-CERTIFIED LEAN CTA4+OPIPE depth-1 mega-ensemble",
     "v48", "30 个补丁集成", "集成实验"),
    ("v48 LIVE native-return shadow M6/12: fused KDA mHC C4 FP8 multicast mode2 after 063529 all-rank pairing.",
     "v48", "KDA mHC FP8 多播", "影子验证"),
    ("Private M18/24 paired TP8 QKV: pin native C4 quantizer per-rank. v44 incumbent native return.",
     "", "M18/24 TP8 QKV 配对", "独立探索"),
    ("v48 M18/24 QFL native-return local mHC + C4 FP8 shadow, TP8 paired gates.",
     "v48", "M18/24 QFL local mHC + C4 FP8", "影子验证"),
    ("120000-token context ablation vs 083651 baseline", "", "120000-token context", "消融实验"),
    ("Why: compare v44 | Evidence: previous shadow | Plan: tune QKV", "", "tune QKV", ""),
    ("Promote fast job 062928-d47ee4: v62 + 060648-18fdca + Fuse GELU shadow",
     "v62", "Fuse GELU", "影子验证"),
    ("", "", "", ""),
])
def test_legacy_labels_are_taken_from_the_change_not_the_evidence(note, version, subject, kind):
    job = normalize_job({"note": note, "parent_ids": ["p", "q"]})
    assert job["note"] == note
    assert (job["base_version"], job["subject"], job["experiment_type"]) == (version, subject, kind)
    assert normalize_job(job) == job


def test_structured_title_is_not_parsed_as_a_legacy_label():
    row = normalize_job({"title": "Private memory", "base_version": "v9", "note": "v8 shadow run"})
    assert (row["base_version"], row["subject"], row["experiment_type"]) == ("v9", "Private memory", "")


def test_live_and_saved_job_metadata(tmp_path):
    run = RunConfig(workdir=str(tmp_path))
    labels = {"title": "融合 MoE", "base_version": "v52", "experiment_type": "production"}
    with TestClient(create_app(run, local_tiers=set())) as client:
        row = client.post("/jobs", json={
            "agent": "a", "source": "SPEEDUP = 1.1", "note": "v30 native-return shadow replay", **labels,
        }).json()
        url = f"/api/dashboard/runs/{run.name}"
        live = client.get(url).json()["jobs"][0]
        detail = client.get(f"{url}/jobs/{row['id']}").json()["job"]

    saved = OfflineRunsProvider(tmp_path).get_run(run.name)["jobs"][0]
    for job in (live, detail, saved):
        assert {key: job[key] for key in labels} == labels
        assert job["subject"] == labels["title"]


def test_legacy_remote_and_micro_records_keep_explicit_metadata(monkeypatch):
    row = {"id": "m", "note": "v44 production QKV", "experiment_type": "ablation"}
    responses = {
        "/status": {"run": "demo"},
        "/api/dashboard/runs/demo": {"summary": {"id": "demo"}, "jobs": [row], "micro": [row]},
        "/api/dashboard/runs/demo/jobs/m": {
            "job": row, "proposal": {"plan": "QKV"}, "comparison": {"v": 1}, "lineage": {"children": [row]},
        },
    }
    provider = RemoteKilnServerProvider("http://testserver")
    monkeypatch.setattr(provider, "_get", responses.get)
    bundle = provider.get_run("demo")
    detail = provider.get_job_detail("demo", "m")
    expected = {**row, "title": row["note"], "base_version": "v44", "subject": "QKV"}
    assert detail["job"] == expected
    assert detail["lineage"]["children"] == bundle["jobs"] == bundle["micro"] == [expected]


def test_recovered_parent_uses_the_same_labels_in_graph_and_detail(tmp_path):
    root = tmp_path / "demo"
    child, parent = "123456-abcdef", "123455-abcdef"
    index = root / "lineage_recovery" / "parents.json"
    index.parent.mkdir(parents=True)
    (root / "jobs.json").write_text(json.dumps([{"id": child, "tier": "fast", "parent_ids": [parent]}]))
    record = root / "agents" / "a" / "job.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({
        "id": parent, "agent": "a", "tier": "fast", "status": "done", "parent_ids": [],
        "note": "v48 30-patch ALL-CERTIFIED LEAN CTA4+OPIPE depth-1 mega-ensemble",
    }))
    index.write_text(json.dumps({"run": "demo", "nodes": [{
        "id": parent, "agent": "a", "record_type": "job_snapshot", "status_at_capture": "done",
        "parent_ids": [], "evidence": [{"path": "agents/a/job.json", "line": 1}],
    }]}))
    provider = OfflineRunsProvider(tmp_path)
    graph, = provider.get_run("demo")["lineage_jobs"]
    ancestor, = provider.get_job_detail("demo", child)["lineage"]["ancestors"]
    for job in (graph, ancestor, provider.get_job_detail("demo", parent)["job"]):
        assert (job["base_version"], job["subject"], job["experiment_type"]) == ("v48", "30 个补丁集成", "集成实验")
