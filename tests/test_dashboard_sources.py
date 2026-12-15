import hashlib
import json

from kiln.dashboard.job_records import AgentSources
from kiln.dashboard.loader import OfflineRunsProvider


JOB = "045717-ccb615"
PARENT = "023144-40a27d"


def test_detail_and_diff_use_verified_agent_sources(tmp_path):
    run = tmp_path / "trial"
    agent = run / "agents" / "agent_5"
    candidates = agent / "candidates"
    candidates.mkdir(parents=True)
    job = {
        "id": JOB, "tier": "fast", "status": "done", "agent": "agent_5",
        "parent_ids": [PARENT], "speedup": 0.9687,
    }
    (run / "jobs_all.json").write_text(json.dumps([job]))
    review = candidates / f"review_{JOB}.py"
    review.write_text(
        'from kiln.patches import kiln_patch\n'
        '@kiln_patch("audit_ffn_xor8", phase="decode", targets=["test"])\n'
        'def patch(m): return m\n'
    )
    (agent / "pair_job.json").write_text(json.dumps({
        **job, "source_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
        "func_ast_hashes": {"patch:audit_ffn_xor8": "abc", "helper": "def"},
        "extra": {"roofline": {"peak_hbm": 4371.91}},
    }))
    parent = candidates / "v19_post.py"
    parent.write_text("def patch(m): return None\n")
    (candidates / "parent.log").write_text(json.dumps({
        **job, "id": PARENT, "parent_ids": [], "speedup": 1.0683,
        "source_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
    }))

    provider = OfflineRunsProvider(tmp_path)
    diff = provider.get_job_diff(run.name, JOB)
    assert diff["base_id"] == PARENT and diff["has_base_source"]
    assert diff["source"] == review.read_text() and diff["diff_lines"]
    detail = provider.get_job_detail(run.name, JOB)
    assert detail["source_match"] == "sha256" and detail["job"]["has_source"]
    assert detail["patch_inspection"]["patches"][0]["name"] == "audit_ffn_xor8"
    assert detail["job"]["extra"]["roofline"]["peak_hbm"] == 4371.91
    assert detail["kernel_report"] is None

    # Never show a changed file using a previously verified digest.
    review.write_text("def unrelated(): pass\n")
    detail = provider.get_job_detail(run.name, JOB)
    assert not detail["has_source"] and detail["patch_inspection"] is None
    assert detail["recorded_patch_names"] == ["audit_ffn_xor8"]
    assert not provider.get_job_diff(run.name, JOB)["has_source"]


def test_unhashed_review_must_have_a_full_id_and_unambiguous_contents(tmp_path):
    work = tmp_path / "work_a"
    work.mkdir()
    sources = AgentSources(tmp_path)
    (work / "review_045717.py").write_text("short_id = True")
    review = work / f"review_{JOB}.py"
    review.symlink_to(work / "review_045717.py")
    assert sources.find(JOB, None) is None
    assert sources.find("045717", None) is None
    review.unlink()
    review.write_text("first = True")
    assert sources.find(JOB, None) == review
    other = work / f"inspect_{JOB}.py"
    other.write_text("second = True")
    assert sources.find(JOB, None) is None
    assert sources.find(JOB, hashlib.sha256(other.read_bytes()).hexdigest()) == other
