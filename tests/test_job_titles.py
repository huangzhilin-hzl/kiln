import json

import pytest
from fastapi.testclient import TestClient

from kiln import cli
from kiln.config import RunConfig
from kiln.dashboard.loader import OfflineRunsProvider, RemoteKilnServerProvider, normalize_job
from kiln.server.app import create_app


def test_title_survives_execution_promotion_and_restart(tmp_path, monkeypatch, capsys):
    run = RunConfig(workdir=str(tmp_path))
    title = "融合 MoE 归约"
    note = "Why: launch overhead | Plan: fuse the final reduction"
    source = tmp_path / "forward.py"
    source.write_text("SPEEDUP = 1.12")
    with TestClient(create_app(run, local_tiers=set())) as client:
        monkeypatch.setattr(cli, "http", client)
        cli.main(["submit", str(source), "--agent", "a1", "--title", " 融合  MoE\n归约 ", "--note", note])
        job = json.loads(capsys.readouterr().out)
        jid = job["id"]
        assert job["title"] == title
        assert client.get("/jobs").json()[0]["title"] == title
        cli.main(["checkout", jid, "-o", str(tmp_path / "copy.py")])
        assert json.loads(capsys.readouterr().out)["title"] == title
        claim = client.post("/workers/fast/claim", params={"worker_id": "w", "wait_s": 0}).json()["job"]
        assert claim["title"] == title and claim["note"] == note
        client.post("/workers/fast/complete", json={
            "id": jid, "worker_id": "w", "attempt_id": claim["attempt_id"], "status": "done", "speedup": 1.12,
        }).raise_for_status()
        assert client.get("/leaderboard?tier=fast").json()[0]["title"] == title
        dashboard = f"/api/dashboard/runs/{run.name}"
        assert client.get(dashboard).json()["jobs"][0]["title"] == title
        detail = client.get(f"{dashboard}/jobs/{jid}").json()
        assert detail["job"]["title"] == detail["proposal"]["headline"] == title
        assert detail["proposal"]["plan"] == "fuse the final reduction"
        assert detail["proposal"]["raw_note"] == note
        promoted = client.post(f"/jobs/{jid}/promote", json={"note": "slow replay"}).json()
        assert promoted["title"] == title
        pid = promoted["id"]
        for route, key in ((f"/jobs/{jid}/lineage", "children"), (f"/jobs/{pid}/lineage", "ancestors")):
            lineage = client.get(route).json()
            assert lineage["job"]["title"] == lineage[key][0]["title"] == title
        assert client.get(f"{dashboard}/jobs/{pid}").json()["lineage"]["ancestors"][0]["title"] == title

    offline = OfflineRunsProvider(tmp_path)
    assert {j["title"] for j in offline.get_run(run.name)["jobs"]} == {title}
    detail = offline.get_job_detail(run.name, jid)
    assert detail["proposal"]["headline"] == detail["lineage"]["children"][0]["title"] == title
    with TestClient(create_app(run, local_tiers=set())) as client:
        row = client.get(f"/jobs/{promoted['id']}").json()
        assert row["title"] == title and row["note"] == "slow replay" and row["parent_id"] == jid


def test_old_job_without_title_still_loads(tmp_path):
    run = RunConfig(workdir=str(tmp_path))
    folder = tmp_path / run.name / "jobs" / "old"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps({
        "id": "old", "agent": "a1", "tier": "fast", "note": "old note", "candidate_path": "", "status": "done",
    }))
    micro = tmp_path / run.name / "micro" / "old"
    micro.mkdir(parents=True)
    (micro / "result.json").write_text(json.dumps({"id": "old", "note": "Plan: tile GEMV"}))
    with TestClient(create_app(run, local_tiers=set())) as client:
        row = client.get("/jobs/old").json()
        assert row["title"] == "" and row["note"] == "old note"
        live = client.get(f"/api/dashboard/runs/{run.name}").json()
    for bundle in (live, OfflineRunsProvider(tmp_path).get_run(run.name)):
        assert bundle["jobs"][0]["title"] == "old note"
        assert bundle["micro"][0]["title"] == "tile GEMV"


@pytest.mark.parametrize(("note", "expected"), [
    ("Why: launch cost | Evidence: 2 kernels | Plan: fuse kernels | Result: pending", "fuse kernels"),
    ("动机：减少访存；方案：融合归约。保留精度。", "融合归约"),
    ("Promote fast job 052640-ccf5d3: Fuse QK norm. Verified.", "Fuse QK norm"),
    ("Auto-promoted idle slow from fast 052640-ccf5d3: Plan: Fuse MoE", "Fuse MoE"),
    ("A5 1CTA MoE alignment (KILN_PHASE=decode). Extra details.", "1CTA MoE alignment"),
    ("A5 V36 controlled vs 003754: PDL wait. Verified.", "PDL wait"),
    ("Synthesizer Certified Gen-9b (38/38 patches)", "Gen-9b"),
    ("", ""),
])
def test_dashboard_title_fallback_preserves_note(note, expected):
    job = normalize_job({"id": "example", "agent": "agent_5", "title": "  ", "note": note})
    assert (job["title"], job["note"]) == (expected, note)


def test_older_remote_dashboard_gets_title_without_recomputing_metrics(monkeypatch):
    job = {"id": "old", "note": "Why: launch cost | Plan: fuse MoE", "speedup": 1.17}
    parent = {"id": "parent", "note": "Plan: align MoE"}
    child = {"id": "child", "title": "Fuse gate", "note": "different note"}
    responses = {
        "/status": {"run": "demo"},
        "/api/dashboard/runs/demo": {
            "summary": {"id": "demo"}, "jobs": [job], "lineage_jobs": [parent],
            "micro": [{"id": "old", "note": "Plan: test SiLU"}],
        },
        "/api/dashboard/runs/demo/jobs/old": {
            "job": job, "proposal": {"plan": "fuse MoE"}, "comparison": {"v": 1},
            "lineage": {"ancestors": [parent], "children": [child]},
        },
    }
    provider = RemoteKilnServerProvider("http://testserver")
    monkeypatch.setattr(provider, "_get", responses.get)
    bundle = provider.get_run("demo")
    row, = bundle["jobs"]
    detail = provider.get_job_detail("demo", "old")
    unknown = {"base_version": "", "experiment_type": ""}
    assert row == detail["job"] == {**job, **unknown, "title": "fuse MoE", "subject": "fuse MoE"}
    assert detail["proposal"]["headline"] == row["title"]
    assert bundle["micro"][0]["title"] == "test SiLU"
    assert detail["lineage"]["ancestors"] == bundle["lineage_jobs"] == [
        {**parent, **unknown, "title": "align MoE", "subject": "align MoE"}
    ]
    assert detail["lineage"]["children"] == [{**child, **unknown, "subject": child["title"]}]


def test_remote_lineage_titles_without_dashboard_api(monkeypatch):
    missing = {"id": "missing", "missing": True, "distance": 2}
    responses = {
        "/status": {"run": "demo", "tiers": [{"tier": "fast"}]},
        "/jobs/j": {"id": "j", "tier": "fast", "parent_ids": ["p"]},
        "/jobs/j/lineage": {
            "depth": 2, "ancestors": [{"id": "p", "tier": "fast", "note": "Parent plan"}, missing],
            "children": [{"id": "c", "title": "", "note": "Child plan"}],
        },
        "/micro": [{"id": "j", "note": "Plan: measure norm"}],
    }
    provider = RemoteKilnServerProvider("http://testserver")
    monkeypatch.setattr(provider, "_get", lambda path, params=None: responses.get(path))
    assert provider.get_run("demo")["micro"][0]["title"] == "measure norm"
    lineage = provider.get_job_detail("demo", "j")["lineage"]
    assert lineage["ancestors"][0]["title"] == "Parent plan"
    assert lineage["ancestors"][1] == missing
    assert lineage["children"][0]["title"] == "Child plan"


def test_micro_title_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KILN_EXT_CACHE_ROOT", str(tmp_path / "cache"))
    source = tmp_path / "forward.py"
    source.write_text("def micro_bench(device): return [{'m': 1, 'correct': True, 'ref_ms': 2, 'cand_ms': 1}]")
    with TestClient(create_app(RunConfig(workdir=str(tmp_path)), local_tiers=set())) as client:
        monkeypatch.setattr(cli, "http", client)
        cli.main(["micro", str(source), "--title", " GEMV\t tiling ", "--no-ptxas", "--promote-fast"])
        row = json.loads(capsys.readouterr().out)
        assert row["status"] == "done" and row["title"] == "GEMV tiling"
        assert row["promoted_fast"]["title"] == row["title"]
        assert client.get(f"/micro/{row['id']}").json()["title"] == row["title"]
