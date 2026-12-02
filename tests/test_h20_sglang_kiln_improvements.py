"""Regression & feature tests for H20-3e SGLang / DSpark-8 Kiln framework improvements."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from kiln.bench.traffic import synth_traffic
from kiln.config import AgentConfig, AgentSlotConfig, EngineConfig, RunConfig, TierConfig


# --------------------------------------------------------------------------- Commit 1: Auditor-gated auto-promote, patch-selective merge, ensemble AST cascade & running-job taint
def test_auditor_slot_auto_enables_certified_auto_promote_and_respects_explicit_false():
    run_auto = RunConfig(
        name="auto-cert-gate",
        engine=EngineConfig(kind="mock"),
        tiers=[
            TierConfig(name="fast", repeats=2),
            TierConfig(name="slow", idle_auto_promote_from="fast", idle_auto_promote_after_s=60.0),
        ],
        agents=AgentConfig(slots=[
            AgentSlotConfig(provider="agy", model="gemini-4-neon-high", role="explorer"),
            AgentSlotConfig(provider="codex", model="gpt-6.2-sol", role="auditor"),
        ]),
    )
    assert run_auto.tiers[1].idle_auto_promote_require_certified is True

    # Explicit False must be honored even when auditor slots exist.
    run_explicit_false = RunConfig(
        name="explicit-false-gate",
        engine=EngineConfig(kind="mock"),
        tiers=[
            TierConfig(name="fast", repeats=2),
            TierConfig(
                name="slow",
                idle_auto_promote_from="fast",
                idle_auto_promote_after_s=60.0,
                idle_auto_promote_require_certified=False,
            ),
        ],
        agents=AgentConfig(slots=[
            AgentSlotConfig(provider="codex", model="gpt-6.2-sol", role="auditor"),
        ]),
    )
    assert run_explicit_false.tiers[1].idle_auto_promote_require_certified is False

    # Production H20-3e configs must also enforce certified auto-promote.
    assert RunConfig.load("configs/inkling2_mini_h20_3e_sglang.yaml").tiers[1].idle_auto_promote_require_certified is True
    assert RunConfig.load("configs/ergo_h20_3e.yaml").tiers[1].idle_auto_promote_require_certified is True


def test_patch_selective_merge_cherry_picks_non_conflicting_patches(tmp_path: Path):
    from kiln.patches import PatchConflictError, inspect_candidate_source, parse_merge_spec
    from kiln.server.jobs import JobManager

    assert parse_merge_spec("jobA") == ("jobA", None)
    assert parse_merge_spec("jobA:gemv,swiglu") == ("jobA", ["gemv", "swiglu"])
    with pytest.raises(ValueError):
        parse_merge_spec("jobA:")

    traffic = tmp_path / "traffic.jsonl"
    synth_traffic(str(traffic), n=2, isl=16, osl=8)
    run = RunConfig(
        name="selective-merge-test",
        engine=EngineConfig(kind="mock"),
        tiers=[TierConfig(name="fast", repeats=1)],
        traffic_file=str(traffic),
        workdir=str(tmp_path / "runs"),
    )
    mgr = JobManager(run, [], local_tiers=set())

    src_a = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("marlin_gemv", targets=["MoE.gemv"])
        def patch_gemv(model):
            model.applied.append("a:gemv")

        @kiln_patch("shared_swiglu", targets=["MoE.swiglu"])
        def patch_swiglu_old(model):
            model.applied.append("a:swiglu_old")

        make_forward, restore = make_composite_forward(globals())
    """)
    src_b = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("marlin_gemv", targets=["MoE.gemv"])
        def patch_gemv_regressed(model):
            model.applied.append("b:gemv_bad")

        @kiln_patch("cuda_swiglu", targets=["MoE.swiglu"])
        def patch_swiglu_new(model):
            model.applied.append("b:swiglu_new")

        make_forward, restore = make_composite_forward(globals())
    """)
    ja = mgr.submit("agent_1", "fast", src_a, note="cand2")
    jb = mgr.submit("agent_2", "fast", src_b, note="cand2_v7")

    # Full merge conflicts on both marlin_gemv and MoE.swiglu.
    with pytest.raises(PatchConflictError):
        mgr.compose_jobs([ja.id, jb.id])

    # Selective merge picks marlin_gemv from ja and cuda_swiglu from jb with zero conflicts.
    merged = mgr.compose_jobs([f"{ja.id}:marlin_gemv", f"{jb.id}:cuda_swiglu"])
    assert merged["conflicts"] == []
    assert merged["parent_ids"] == [ja.id, jb.id]

    info = inspect_candidate_source(merged["source"])
    assert info["syntax_ok"] is True
    assert {p["name"] for p in info["patches"]} == {"marlin_gemv", "cuda_swiglu"}

    ns: dict = {}
    exec(compile(merged["source"], "<merged>", "exec"), ns)

    class _DummyModel:
        def __init__(self):
            self.applied: list[str] = []

        def forward(self, x):
            return x

    m = _DummyModel()
    ns["make_forward"](m)
    assert m.applied == ["a:gemv", "b:swiglu_new"]


def test_ensemble_ast_cascade_invalidates_done_and_taints_running_slow_job(tmp_path: Path):
    from kiln.patches import extract_function_ast_hashes
    from kiln.server.jobs import JobManager

    traffic = tmp_path / "traffic.jsonl"
    synth_traffic(str(traffic), n=2, isl=16, osl=8)
    run = RunConfig(
        name="ensemble-taint-test",
        engine=EngineConfig(kind="mock"),
        tiers=[
            TierConfig(name="fast", repeats=2),
            TierConfig(
                name="slow",
                repeats=1,
                idle_auto_promote_from="fast",
                idle_auto_promote_after_s=5.0,
                idle_auto_promote_require_certified=False,
            ),
        ],
        traffic_file=str(traffic),
        workdir=str(tmp_path / "runs"),
    )
    mgr = JobManager(run, [], local_tiers=set())

    buggy_src = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("loop_ctrl", targets=["Loop.ctrl"])
        def patch_loop_buggy(model):
            return None

        make_forward, restore = make_composite_forward(globals())
    """)
    other_src = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("attn_fast", targets=["Attn.fwd"])
        def patch_attn(model):
            return None

        make_forward, restore = make_composite_forward(globals())
    """)
    j_buggy = mgr.submit("opt_attn", "fast", buggy_src, note="cand5_v5")
    j_other = mgr.submit("opt_moe", "fast", other_src, note="cand2")
    j_buggy.status, j_buggy.speedup = "done", 1.10
    j_other.status, j_other.speedup = "done", 1.15

    # Compose merged_v9 embedding j_buggy + j_other.
    merged = mgr.compose_jobs([j_buggy.id, j_other.id])
    # Embedded AST hashes must include patch:loop_ctrl from j_buggy!
    emb_hashes = extract_function_ast_hashes(merged["source"])
    assert "patch:loop_ctrl" in emb_hashes
    assert emb_hashes["patch:loop_ctrl"] == j_buggy.func_ast_hashes["patch:loop_ctrl"]

    j_merged_fast = mgr.submit("verifier", "fast", merged["source"], note="merged_v9")
    j_merged_fast.status, j_merged_fast.speedup = "done", 1.22

    # Simulate auto_promoter promoting merged_v9 to slow, and a remote worker claiming it into "running".
    j_slow = mgr.promote_job(j_merged_fast.id, target_tier="slow", agent="auto_promoter")
    claimed = mgr.claim_remote("slow", worker_id="w_slow", wait_s=0.1)
    assert claimed is not None and claimed["id"] == j_slow.id
    assert mgr.jobs[j_slow.id].status == "running"

    # Withdraw j_buggy with --cascade-ast loop_ctrl while j_slow is running!
    changed = mgr.invalidate_job(
        j_buggy.id,
        reason="T==1 Triton equal_to_1 crash",
        cascade_sha256=True,
        cascade_ast=["loop_ctrl"],
    )
    assert j_merged_fast.id in changed
    assert j_slow.id in changed
    assert mgr.jobs[j_merged_fast.id].status == "invalidated"
    assert mgr.jobs[j_slow.id].status == "running"
    assert "matched AST" in (mgr.jobs[j_slow.id].extra.get("tainted_by_withdrawn") or "")

    # When the running slow job later finishes with status="done", it must automatically flip to "invalidated"!
    mgr.complete_remote("slow", {
        "id": j_slow.id,
        "worker_id": "w_slow",
        "attempt_id": claimed["attempt_id"],
        "status": "done",
        "speedup": 1.0527,
        "decode_tps": 11600.0,
        "extra": {"metric": "agentx_total_tput_per_gpu", "submission_valid": True, "repeats": [{}]},
    })
    assert mgr.jobs[j_slow.id].status == "invalidated"
    assert "T==1 Triton equal_to_1 crash" in (mgr.jobs[j_slow.id].invalidated_reason or "")


def test_auto_promote_prefers_higher_steady_speedup_over_noisy_mean(tmp_path: Path):
    from kiln.server.jobs import JobManager

    traffic = tmp_path / "traffic.jsonl"
    synth_traffic(str(traffic), n=2, isl=16, osl=8)
    run = RunConfig(
        name="steady-promote-rank",
        engine=EngineConfig(kind="mock"),
        tiers=[
            TierConfig(name="fast", repeats=3),
            TierConfig(
                name="slow",
                repeats=1,
                idle_auto_promote_from="fast",
                idle_auto_promote_after_s=5.0,
                idle_auto_promote_require_certified=False,
            ),
        ],
        traffic_file=str(traffic),
        workdir=str(tmp_path / "runs"),
    )
    mgr = JobManager(run, [], local_tiers=set())
    j_noisy = mgr.submit("a1", "fast", "SPEEDUP=1.20\ndef make_forward(m): return m.forward\n")
    j_steady = mgr.submit("a2", "fast", "SPEEDUP=1.15\ndef f(): return 1\ndef make_forward(m): return m.forward\n")
    j_noisy.status, j_noisy.speedup, j_noisy.extra = "done", 1.20, {"steady_speedup": 1.05}
    j_steady.status, j_steady.speedup, j_steady.extra = "done", 1.15, {"steady_speedup": 1.28}

    now0 = mgr.tiers["slow"]._last_job_finished_mono
    promoted = mgr.maybe_auto_promote_idle_tier("slow", now_mono=now0 + 10.0)
    assert promoted is not None and promoted.parent_id == j_steady.id
