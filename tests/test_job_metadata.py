import json

import pytest
from fastapi.testclient import TestClient

from kiln import cli
from kiln.config import RunConfig, TierConfig
from kiln.server.app import create_app


LABELS = {"base_version": "v44", "title": "融合 mHC 和 QKV", "experiment_type": "影子验证"}
ARGS = ["--base-version", "v44", "--title", "融合 mHC 和 QKV", "--experiment-type", "影子验证"]


def test_submission_through_worker_auto_promotion_and_restart(tmp_path, monkeypatch, capsys):
    run = RunConfig(workdir=str(tmp_path), tiers=[
        TierConfig(name="fast"),
        TierConfig(name="slow", idle_auto_promote_from="fast", idle_auto_promote_after_s=10),
    ])
    source = tmp_path / "forward.py"
    source.write_text("SPEEDUP = 1.1")
    with TestClient(create_app(run, local_tiers=set())) as client:
        monkeypatch.setattr(cli, "http", client)
        cli.main(["submit", str(source), *ARGS, "--note", "Plan: compare outputs"])
        submitted = json.loads(capsys.readouterr().out)
        jid = submitted["id"]
        assert LABELS.items() <= submitted.items()
        assert submitted["parent_ids"] == []
        cli.main(["checkout", jid, "-o", str(tmp_path / "copy.py")])
        assert LABELS.items() <= json.loads(capsys.readouterr().out).items()
        claim = client.post("/workers/fast/claim", params={"worker_id": "w", "wait_s": 0}).json()["job"]
        assert LABELS.items() <= claim.items()
        assert claim["source"] == source.read_text() and claim["note"] == "Plan: compare outputs"
        client.post("/workers/fast/complete", json={
            "id": jid, "worker_id": "w", "attempt_id": claim["attempt_id"], "status": "done", "speedup": 1.1,
        }).raise_for_status()
        assert LABELS.items() <= client.get("/leaderboard?tier=fast").json()[0].items()
        mgr = client.app.state.mgr
        promoted = mgr.maybe_auto_promote_idle_tier("slow", now_mono=mgr.tiers["slow"]._last_job_finished_mono + 11)
        assert promoted and promoted.parent_id == jid

    with TestClient(create_app(run, local_tiers=set())) as client:
        rows = client.get("/jobs").json()
        assert {row["id"] for row in rows} == {jid, promoted.id}
        assert all(LABELS.items() <= row.items() for row in rows)
        lineage = client.get(f"/jobs/{promoted.id}/lineage").json()
        assert LABELS.items() <= lineage["job"].items()
        assert LABELS.items() <= lineage["ancestors"][0].items()


def test_merge_and_promote_with_partial_override(tmp_path, monkeypatch, capsys):
    with TestClient(create_app(RunConfig(workdir=str(tmp_path)), local_tiers=set())) as client:
        monkeypatch.setattr(cli, "http", client)
        parents = [
            client.post("/jobs", json={"agent": "a", "source": f"SPEEDUP = {sp}"}).json()
            for sp in (1.1, 1.2)
        ]
        assert all(parents[0][field] == "" for field in LABELS)
        ids = [job["id"] for job in parents]
        cli.main(["merge", *ids, "-o", str(tmp_path / "merged.py"), "--submit", *ARGS])
        merged = json.loads(capsys.readouterr().out)["submitted"]
        assert LABELS.items() <= merged.items()
        assert merged["parent_ids"] == ids
        cli.main(["promote", merged["id"], "--experiment-type", "Production A/B"])
        promoted, = json.loads(capsys.readouterr().out)["promoted"]
        assert {**LABELS, "experiment_type": "Production A/B"}.items() <= promoted.items()
        assert LABELS.items() <= client.get(f"/jobs/{merged['id']}").json().items()


@pytest.mark.parametrize("mode", ["submit", "local", "remote"])
def test_micro_metadata_and_fast_promotion(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.setenv("KILN_EXT_CACHE_ROOT", str(tmp_path / "cache"))
    run = RunConfig(workdir=str(tmp_path))
    config = tmp_path / "config.yaml"
    config.write_text(run.model_dump_json())
    source = tmp_path / "forward.py"
    source.write_text("def micro_bench(device): return [{'m': 1, 'correct': True, 'ref_ms': 2, 'cand_ms': 1}]")
    with TestClient(create_app(run, local_tiers=set())) as client:
        monkeypatch.setattr(cli, "http", client)
        if mode == "submit":
            cli.main(["submit", str(source), "--tier", "micro", *ARGS])
        else:
            args = ["--local", "-c", str(config)] if mode == "local" else []
            cli.main(["micro", str(source), *args, *ARGS, "--no-ptxas", "--promote-fast"])
        record = json.loads(capsys.readouterr().out)
        assert LABELS.items() <= record.items()
        if mode != "submit":
            assert LABELS.items() <= record["promoted_fast"].items()
        assert LABELS.items() <= client.get(f"/micro/{record['id']}").json().items()
