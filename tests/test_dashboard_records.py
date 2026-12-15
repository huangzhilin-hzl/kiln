import json
from pathlib import Path

from kiln.dashboard.job_records import read_agent_jobs


def test_agent_jobs_by_full_id(tmp_path: Path):
    folder = tmp_path / "agents" / "agent_5"
    folder.mkdir(parents=True)
    job = {
        "id": "045717-ccb615", "status": "done", "agent": "agent_5", "tier": "fast",
        "speedup": 0.9687, "baseline_tps": 1637.07, "decode_tps": 1585.87,
        "parent_ids": ["023144-40a27d"], "extra": {"bucket_speedups": {"prefill_large": 1.0686}},
    }
    parent = {**job, "id": "023144-40a27d", "parent_ids": [], "decode_tps": 1748.84, "speedup": 1.0683}
    (folder / "pair_xor_job.json").write_text(json.dumps(job))
    (folder / "v19_post_job.json").write_text(json.dumps(parent))
    (folder / "job_other.json").write_text(json.dumps({**job, "id": "045717-000000"}))
    copy = folder.parent / "agent_6"
    copy.mkdir()
    (copy / "parent_job.json").write_text(json.dumps({**job, "decode_tps": 1586}))
    records = read_agent_jobs(tmp_path)
    assert len(records) == 3
    assert records[job["id"]] == job
    assert records[job["parent_ids"][0]] == parent


def test_agent_jobs_skip_invalid_files_and_symlinks(tmp_path: Path):
    run = tmp_path / "run"
    folder = run / "agents" / "agent_1"
    folder.mkdir(parents=True)
    base = {
        "id": "045717-ccb615", "status": "done", "agent": "agent_1", "tier": "fast",
        "speedup": 1.2, "decode_tps": 120,
    }
    for i, patch in enumerate((
        {"status": "running"}, {"id": "045717"}, {"id": "045717-ccb6"}, {"run_id": "other"},
        {"speedup": None}, {"agent": ""}, {"extra": {"metric": float("nan")}},
        {"note": "X" * 1_048_576},
    )):
        (folder / f"job_{i}.json").write_text(json.dumps({**base, **patch}))
    (folder / "partial_job.json").write_text('{"id":')
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "job.json").write_text(json.dumps(base))
    (folder / "job.json").symlink_to(outside / "job.json")
    (folder.parent / "agent_2").symlink_to(outside, target_is_directory=True)
    assert read_agent_jobs(run) == {}


def test_job_overview_uses_full_records_without_changing_rankings(tmp_path: Path):
    from kiln.dashboard.loader import OfflineRunsProvider

    run = tmp_path / "trial"
    folder = run / "agents" / "agent_5"
    folder.mkdir(parents=True)
    job = {
        "id": "045717-ccb615", "tier": "fast", "status": "done", "agent": "agent_5",
        "parent_ids": ["023144-40a27d"], "submitted_at": 2000,
        "note": "FFN 1x8. Replace independent reductions with XOR16. ABBA vs native.",
        "speedup": 0.9687, "decode_tps": 1585.87,
    }
    (run / "jobs_all.json").write_text(json.dumps([job]))
    (folder / "ffn_job.json").write_text(json.dumps({**job, "baseline_tps": 1637.07}))
    parent = {**job, "id": "023144-40a27d", "parent_ids": [], "speedup": 1.0683, "decode_tps": 1748.84}
    (folder / "parent_job.json").write_text(json.dumps(parent))
    msg = {"agent": "agent_5", "ts": 1900, "text": "023144 1x8 XOR16 proposal (40 to 16 shuffles)"}
    (run / "board_full.json").write_text(json.dumps([
        msg, {**msg, "ts": 2100, "text": "045717-ccb615 finished"},
    ]))
    provider = OfflineRunsProvider(tmp_path)
    detail = provider.get_job_detail(run.name, job["id"])
    assert detail["comparison"]["vs_baseline"]["rows"][0]["source"] == "job"
    assert detail["comparison"]["vs_parents"][0]["rows"][0]["pct_change"] == -9.32
    assert detail["proposal"]["motivation_source"] == "discussion"
    assert detail["proposal"]["context"] == msg["text"]
    assert "40" in detail["proposal"]["motivation"] and "16" in detail["proposal"]["motivation"]
    assert detail["proposal"]["plan"] == "FFN 1x8. Replace independent reductions with XOR16."
    assert "ABBA" in detail["proposal"]["raw_note"]
    assert detail["proposal"]["related_board"][0]["text"] == "045717-ccb615 finished"
    assert provider.get_job_detail(run.name, parent["id"])["job"]["id"] == parent["id"]
    assert [j["id"] for j in provider.get_run(run.name)["jobs"]] == [job["id"]]


def test_proposal_source_and_ambiguous_context():
    from kiln.dashboard.parser import extract_proposal_summary

    job = {
        "id": "045717-ccb615", "agent": "agent_5", "parent_ids": ["023144-40a27d"],
        "submitted_at": 2000, "note": "1x8 XOR16",
    }
    msg = {"agent": "agent_5", "ts": 1900, "text": "023144 1x8 XOR16 (40 to 16 shuffles)"}
    for messages in ([{**msg, "agent": "someone"}], [{**msg, "ts": 2100}], [msg, msg],
                     [{**msg, "text": "023144-ffccaa 1x8 XOR16 (40 to 16 shuffles)"}]):
        assert not extract_proposal_summary(job, board_messages=messages)["motivation"]
    assert not extract_proposal_summary(job, board_messages=[msg], jobs_by_id={"023144-ffccaa": {}})["motivation"]
    for note in ("Why: launch cost | Plan: fuse kernels", "动机：launch cost；方案：fuse kernels"):
        proposal = extract_proposal_summary({**job, "note": note}, board_messages=[msg])
        assert proposal["motivation"] == "launch cost"
        assert proposal["motivation_source"] == "note"
        assert proposal["plan"] == "fuse kernels"
    assert extract_proposal_summary({"note": "ablation of launch mode"})["motivation_source"] == "inferred"
    assert not extract_proposal_summary({"note": ""})["motivation"]


def test_parent_diagnosis_is_context_not_agent_intent():
    from kiln.dashboard.parser import extract_proposal_summary

    parent = {"status": "done", "tier": "fast", "roofline_flags": ["UNDERUTILIZED_HBM"]}
    job = {"id": "j", "tier": "fast", "parent_ids": ["p"], "note": "SM90 FP16"}
    summary = extract_proposal_summary(job, jobs_by_id={"p": parent})
    assert "HBM" in summary["parent_context"]
    assert not summary["motivation"]
    assert not extract_proposal_summary({**job, "tier": "slow"}, jobs_by_id={"p": parent})["parent_context"]
