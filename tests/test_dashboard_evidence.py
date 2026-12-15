import pytest

from kiln.dashboard.parser import extract_proposal_summary


JOB = {
    "id": "045717-ccb615", "agent": "agent_5", "tier": "fast", "submitted_at": 2000,
    "parent_ids": ["023144-40a27d"], "tags": ["diagnostic"],
    "note": "Native-return 1x8 FFN. Replace independent reductions with XOR16.",
}
PARENT = {
    "id": JOB["parent_ids"][0], "agent": "agent_5", "tier": "fast", "status": "done",
    "finished_at": 800, "speedup": 1.0683,
}


def post(ts, text):
    return {"ts": ts, "text": text, "agent": JOB["agent"]}


BOARD = [
    post(900, "A5 023144-40a27d result. M6 5.652→3.383us and M12 8.023→4.894us."),
    post(1200, "023144 1x8 FFN eight-column XOR16/8/4/2/1 reduce-scatter (40 to 16 shuffles)"),
    post(1400, "Unrelated 043339-v27 -0.328ms. Offline new 1x8 FFN 0 spills, 21 vs 85 static SHFL."),
    post(2100, "A5 045717-ccb615 timing. Rotating 45 layers 3.870→3.466 µs M6, 5.331→4.297 M12."),
]


def summary(job=JOB, board=BOARD, parent=PARENT, **kwargs):
    return extract_proposal_summary(job, board_messages=board, jobs_by_id={PARENT["id"]: parent}, **kwargs)


def test_before_and_after_are_separate_and_keep_sources():
    result = summary(board=BOARD[::-1])
    assert result["native_return"]
    assert result["prior_reference"]["id"] == PARENT["id"]
    assert "3.383us" in result["prior_reference"]["excerpt"]
    intent, check = result["evidence"]
    assert intent["ts"] == 1200 and intent["agent"] == "agent_5"
    assert "8 × 5 = 40" in intent["estimate"] and "8 + 4 + 2 + 1 + 1 = 16" in intent["estimate"]
    assert check["text"] == "Offline new 1x8 FFN 0 spills, 21 vs 85 static SHFL."
    assert check["ts"] == 1400
    assert "3.466" not in str(result["evidence"])
    assert result["validation"]["ts"] == 2100 and "3.466" in result["validation"]["excerpt"]
    changed = {**BOARD[1], "text": BOARD[1]["text"].replace("16 shuffles", "15 shuffles")}
    assert not summary(board=[changed])["evidence"][0]["estimate"]


@pytest.mark.parametrize("update", [
    {"agent": "agent_1"}, {"ts": 2000}, {"ts": 1000}, {"ts": 2200},
    {"text": "Other 1x8 GEMM 0 spills."}, {"text": "Other 1x4 FFN 0 spills."},
    {"text": "Job 054433-666aaa 1x8 FFN 0 spills."},
])
def test_unrelated_checks_are_not_used(update):
    result = summary(board=[BOARD[1], {**BOARD[2], **update}])
    assert [item["kind"] for item in result["evidence"]] == ["discussion"]


def test_missing_or_reconstructed_times_cannot_establish_order():
    for patch in ({"submitted_at": None}, {"timestamp_inferred": True}):
        result = summary(job={**JOB, **patch})
        assert not result["evidence"] and not result["prior_reference"] and not result["validation"]
    for patch in ({"finished_at": 2000}, {"timestamp_inferred": True}, {"status": "invalidated"}, {"tier": "slow"}):
        assert not summary(parent={**PARENT, **patch})["prior_reference"]
    for patch in ({"agent": "agent_1"}, {"ts": 2000}, {"text": "045717 3.870→3.466 us M6"}):
        assert not summary(board=[{**BOARD[-1], **patch}])["validation"]


def test_note_evidence_and_completed_microbenchmarks():
    mid = "041500-222bbb"
    micro = {"id": mid, "agent": JOB["agent"], "status": "done", "geomean_speedup": 1.065,
             "created_at": 1800, "elapsed_s": 30}
    for note in (f"Why: launch overhead | Evidence: micro {mid} | Plan: fuse | Result: pending",
                 f"动机：launch overhead；判断依据：micro {mid}；方案：fuse；结果：pending"):
        job = {**JOB, "note": note}
        result = summary(job=job, micro_runs=[micro])
        assert result["motivation"] == "launch overhead" and result["plan"] == "fuse"
        measured, cited = result["evidence"]
        assert measured["ts"] == 1830 and "1.0650×" in measured["text"]
        assert cited["text"] == f"micro {mid}"
        for patch in ({"elapsed_s": 201}, {"agent": "agent_3"}, {"id": "041500-22cccc"}, {"status": "crashed"}):
            assert summary(job=job, micro_runs=[{**micro, **patch}])["evidence"] == [cited]
