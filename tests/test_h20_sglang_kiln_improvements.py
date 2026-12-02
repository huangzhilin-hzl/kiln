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


# --------------------------------------------------------------------------- Commit 2: SGLang CUDA-graph-bypassed snapshot capture & deep refs_index
def test_sglang_snapshot_capture_bypasses_cuda_graphs_across_ranks_and_captures_draft(tmp_path: Path):
    from types import SimpleNamespace
    import numpy as np
    from kiln.engine.sglang_ext import SGLangHotReloadController, unwrap_sglang_snapshot_manifest

    class _Block:
        def forward(self, x):
            return x * 2.0

    class _TargetModel:
        def __init__(self):
            self.moe = _Block()
            self.short_conv = _Block()

        def named_modules(self):
            yield "", self
            yield "llm.layers.0.moe", self.moe
            yield "llm.layers.0.short_conv", self.short_conv

        def forward(self, x):
            return self.short_conv.forward(self.moe.forward(x))

    class _DraftModel:
        def __init__(self):
            self.self_attn = _Block()

        def named_modules(self):
            yield "", self
            yield "draft.layers.0.self_attn", self.self_attn

        def forward(self, x):
            return self.self_attn.forward(x)

    class _GraphRunner:
        def can_run(self, *_a, **_kw):
            return True

    def _make_ctrl(tp_rank: int):
        t_model = _TargetModel()
        d_model = _DraftModel()
        sa = SimpleNamespace(
            disable_cuda_graph=False,
            cuda_graph_backend_prefill="full",
            speculative_algorithm="DSPARK",
        )
        t_runner = SimpleNamespace(
            model=t_model,
            server_args=sa,
            tp_rank=tp_rank,
            prefill_cuda_graph_runner=_GraphRunner(),
            decode_cuda_graph_runner=_GraphRunner(),
            can_run_cuda_graph=lambda *a, **kw: True,
        )
        d_runner = SimpleNamespace(
            model=d_model,
            server_args=sa,
            tp_rank=tp_rank,
            decode_cuda_graph_runner=_GraphRunner(),
        )
        spec_worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=t_runner),
            draft_model_runner=d_runner,
            cuda_graph_runner=_GraphRunner(),
        )
        sched = SimpleNamespace(tp_worker=spec_worker, dp_rank=0, server_args=sa)
        return SGLangHotReloadController(sched), t_runner, d_runner, sa

    ctrl0, r0, dr0, sa0 = _make_ctrl(tp_rank=0)
    ctrl1, r1, dr1, sa1 = _make_ctrl(tp_rank=1)

    info0 = ctrl0.kiln_info()
    assert info0["has_prefill_cuda_graph"] is True
    assert info0["cuda_graph_backend_prefill"] == "full"
    assert info0["speculative_algorithm"] == "DSPARK"

    snap_dir = tmp_path / "micro_snapshots"
    en0 = ctrl0.kiln_enable_snapshot_capture(str(snap_dir), m_buckets=[1, 8, 32])
    en1 = ctrl1.kiln_enable_snapshot_capture(str(snap_dir), m_buckets=[1, 8, 32])
    assert en0["eager_guard"] is True and en1["eager_guard"] is True and en1["skipped"] is True

    # Both rank 0 and rank 1 must bypass CUDA graphs in lockstep during capture!
    for r, dr, sa in ((r0, dr0, sa0), (r1, dr1, sa1)):
        assert sa.disable_cuda_graph is True
        assert r.can_run_cuda_graph() is False
        assert r.prefill_cuda_graph_runner.can_run() is False
        assert r.decode_cuda_graph_runner.can_run() is False
        assert dr.decode_cuda_graph_runner.can_run() is False

    # Run eager forward on rank 0 target & draft models.
    x = np.ones((8, 16), dtype=np.float32)
    r0.model.forward(x)
    dr0.model.forward(x)

    fin0 = ctrl0.kiln_finish_snapshot_capture()
    fin1 = ctrl1.kiln_finish_snapshot_capture()

    # Guards must be fully restored on ALL ranks.
    for r, dr, sa in ((r0, dr0, sa0), (r1, dr1, sa1)):
        assert sa.disable_cuda_graph is False
        assert r.can_run_cuda_graph() is True
        assert r.prefill_cuda_graph_runner.can_run() is True
        assert r.decode_cuda_graph_runner.can_run() is True
        assert dr.decode_cuda_graph_runner.can_run() is True

    manifest = unwrap_sglang_snapshot_manifest([fin1, fin0])
    assert manifest is not None
    tags = {row["tag"] for row in manifest["snapshots"]}
    assert {"moe", "conv", "attention"}.issubset(tags)


def test_refs_index_matches_sglang_inkling2_common_and_kernels_ops(tmp_path: Path):
    from kiln.agents.refs_index import build_refs_index

    refs = tmp_path / "refs"
    models = refs / "sglang" / "srt" / "models"
    common = models / "inkling_common"
    k_attn = refs / "sglang" / "kernels" / "ops" / "attention"
    for d in (models, common, k_attn):
        d.mkdir(parents=True)

    (models / "inkling2.py").write_text(
        "from sglang.srt.models.inkling_common.inkling2_moe import Inkling2MoE\n"
        "class Inkling2ForConditionalGeneration:\n"
        + "    def forward(self, x):\n        return x\n"
        + "\n" * 20,
        encoding="utf-8",
    )
    (models / "inkling2_mtp.py").write_text(
        "class Inkling2ForConditionalGenerationMTP:\n"
        + "    def forward(self, x):\n        return x\n"
        + "\n" * 20,
        encoding="utf-8",
    )
    (common / "inkling2_moe.py").write_text(
        "from sglang.kernels.ops.attention.inkling2_attn_res import attn_res_fwd\n"
        "class Inkling2MoE:\n"
        + "    def forward(self, x):\n        return x\n"
        + "\n" * 20,
        encoding="utf-8",
    )
    (k_attn / "inkling2_attn_res.py").write_text(
        "def attn_res_fwd(q, k, v):\n"
        + "    out = q + k + v\n" * 16
        + "    return out\n",
        encoding="utf-8",
    )

    idx = build_refs_index(
        refs,
        model_hint="thinkingmachines/Inkling-2-Mini",
        engine_hint="sglang_server",
        max_lines=100,
    )
    assert "sglang/srt/models/inkling2.py" in idx
    assert "sglang/srt/models/inkling2_mtp.py" in idx
    assert "sglang/srt/models/inkling_common/inkling2_moe.py" in idx
    assert "sglang/kernels/ops/attention/inkling2_attn_res.py" in idx


# --------------------------------------------------------------------------- Commit 3: T=1 / sampled speculative probes & Triton/PDL static hazard linter
def test_detect_triton_and_pdl_hazards_catches_equal_to_1_and_early_pdl():
    from kiln.patches import detect_triton_and_pdl_hazards, inspect_candidate_source

    bad_triton = textwrap.dedent("""\
        import triton
        import triton.language as tl

        @triton.jit
        def loop_ctrl_kernel(x_ptr, T, BLOCK: tl.constexpr):
            # Crashes when T == 1 because Triton specializes T as Python int!
            t_i64 = T.to(tl.int64)
            offs = tl.arange(0, BLOCK)
            v = tl.load(x_ptr + offs)
            tl.store(x_ptr + offs, v + t_i64)

        def make_forward(m):
            return m.forward
    """)
    good_triton = textwrap.dedent("""\
        import triton
        import triton.language as tl

        @triton.jit
        def loop_ctrl_kernel(x_ptr, T, BLOCK: tl.constexpr):
            t_i64 = tl.zeros((), tl.int64) + T
            offs = tl.arange(0, BLOCK).to(tl.int64)
            v = tl.load(x_ptr + offs)
            tl.store(x_ptr + offs, v + t_i64)

        def make_forward(m):
            return m.forward
    """)
    w_bad = detect_triton_and_pdl_hazards(bad_triton)
    assert any("equal_to_1" in w and "`T`" in w for w in w_bad)
    assert any("equal_to_1" in w for w in inspect_candidate_source(bad_triton)["warnings"])
    assert detect_triton_and_pdl_hazards(good_triton) == []

    bad_cuda_pdl = textwrap.dedent("""\
        CUDA_SRC = r'''
        __global__ void swiglu_nvfp4_persist_kernel(float* out, const float* in, int N) {
            cudaTriggerProgrammaticLaunchCompletion();
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                out[i] = in[i] * 2.0f;
            }
        }
        '''
        def make_forward(m): return m.forward
    """)
    good_cuda_pdl = textwrap.dedent("""\
        CUDA_SRC = r'''
        __global__ void swiglu_nvfp4_persist_kernel(float* out, const float* in, int N) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                out[i] = in[i] * 2.0f;
            }
            cudaTriggerProgrammaticLaunchCompletion();
        }
        '''
        def make_forward(m): return m.forward
    """)
    w_pdl_bad = detect_triton_and_pdl_hazards(bad_cuda_pdl)
    assert any("griddepcontrol.wait" in w for w in w_pdl_bad)
    assert detect_triton_and_pdl_hazards(good_cuda_pdl) == []


def test_certify_job_surfaces_static_hazard_warnings(tmp_path: Path):
    from kiln.server.jobs import JobManager

    traffic = tmp_path / "traffic.jsonl"
    synth_traffic(str(traffic), n=2, isl=16, osl=8)
    run = RunConfig(
        name="certify-warn-test",
        engine=EngineConfig(kind="mock"),
        tiers=[TierConfig(name="fast", repeats=1)],
        traffic_file=str(traffic),
        workdir=str(tmp_path / "runs"),
    )
    mgr = JobManager(run, [], local_tiers=set())
    src = textwrap.dedent("""\
        import triton
        import triton.language as tl

        @triton.jit
        def bad_k(x_ptr, T):
            return T.to(tl.int64)

        def make_forward(m): return m.forward
    """)
    j = mgr.submit("agent_1", "fast", src, note="cand5_v5")
    j.status, j.speedup = "done", 1.12
    res = mgr.certify_job(j.id, agent="auditor_1", func="bad_k")
    assert "warnings" in res and any("equal_to_1" in w for w in res["warnings"])


def test_sglang_extra_correctness_probe_catches_t1_crash_and_sampled_spec_collapse():
    import json
    import httpx
    from kiln.engine.sglang_server import SGLangServerEngine

    mode = {"t1_crash": False, "sampled_acc_len": 4.2, "sampled_nan": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/flush_cache":
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/generate":
            body = json.loads(request.content.decode())
            ids_in = body["input_ids"]
            sp = body["sampling_params"]
            if len(ids_in) == 1 and mode["t1_crash"]:
                return httpx.Response(500, text="AttributeError: 'int' object has no attribute 'to'")
            n = int(sp["max_new_tokens"])
            out_ids = [100 + i for i in range(n)]
            lp_val = "nan" if (sp.get("temperature", 0.0) > 0 and mode["sampled_nan"]) else -0.25
            meta = {
                "completion_tokens": n,
                "output_token_logprobs": [[lp_val, tid, "t"] for tid in out_ids],
            }
            if sp.get("temperature", 0.0) > 0:
                meta["spec_accept_length"] = mode["sampled_acc_len"]
            return httpx.Response(200, json={"output_ids": out_ids, "meta_info": meta})
        return httpx.Response(404)

    cfg = EngineConfig(
        kind="sglang_server",
        model="dummy/model",
        extra_args={"speculative_algorithm": "DSPARK", "speculative_num_draft_tokens": 8},
    )
    eng = SGLangServerEngine(cfg, TierConfig(name="fast"))
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    try:
        # Healthy baseline records sampled_spec_accept_length
        ok, err, base_meta = eng.extra_correctness_probe([[10, 11, 12], [20, 21, 22]])
        assert ok is True and err == ""
        assert base_meta["sampled_spec_accept_length"] == pytest.approx(4.2)

        # T=1 crash (cand5_v5 scenario) caught immediately
        mode["t1_crash"] = True
        ok_t1, err_t1, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_t1 is False and "T=1 single-token probe failed" in err_t1
        mode["t1_crash"] = False

        # Sampled speculative collapse (cand1c scenario) caught immediately
        mode["sampled_acc_len"] = 1.0
        ok_col, err_col, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_col is False and "Sampled speculative probe collapsed" in err_col
        mode["sampled_acc_len"] = 4.2

        # Non-finite sampled logprob caught immediately
        mode["sampled_nan"] = True
        ok_nan, err_nan, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_nan is False and "non-finite" in err_nan.lower()
    finally:
        eng.http.close()


# --------------------------------------------------------------------------- Commit 4: Steady-speedup screening, M=65..128 verify bucket & GPU/co-tenant telemetry
def test_steady_speedup_screening_promotes_despite_cold_repeat1_dip(tmp_path: Path):
    from kiln.bench.traffic import Request
    from kiln.engine.base import Engine, MeasureResult
    from kiln.server.jobs import Job, TierWorker

    class _ColdDipEngine(Engine):
        def __init__(self):
            self.traced = False

        def start(self): pass
        def hot_reload(self, p): pass
        def teardown_candidate(self): pass
        def shutdown(self): pass
        def greedy_outputs(self, prompts, max_new_tokens):
            return [[1] * max_new_tokens for _ in prompts]

        def measure(self, requests, repeats, trace):
            # Baseline is steady 1000; candidate has cold repeat-1 JIT dip (820) then steady 1080, 1080.
            if getattr(self, "_is_cand", False):
                runs = [820.0, 1080.0, 1080.0][:repeats]
            else:
                runs = [1000.0] * repeats
                self._is_cand = True
            return MeasureResult(decode_tps=sum(runs) / len(runs), prefill_tps=5000.0, ttft_s=0.1, runs_decode_tps=runs)

        def measure_more(self, requests, repeats, trace):
            self.traced = self.traced or trace
            return MeasureResult(decode_tps=1080.0, prefill_tps=0.0, ttft_s=0.0, runs_decode_tps=[], kernel_report="traced")

    tier = TierConfig(name="fast", repeats=3, trace_kernels=True, trace_policy="on_improve", screen_min_speedup=1.02)
    run = RunConfig(name="steady-screen-test", tiers=[tier], workdir=str(tmp_path))
    reqs = [Request([1, 2, 3], 4)]
    worker = TierWorker(run, tier, reqs, tmp_path / "jobs", local=False, active_cotenant_fn=lambda: ["slow"])
    eng = _ColdDipEngine()
    worker.engine = eng
    worker._measure_baseline()

    cpath = tmp_path / "cand.py"
    cpath.write_text("def make_forward(m): return m.forward\n", encoding="utf-8")
    job = Job(id="j1", agent="a1", tier="fast", note="cold-jit", candidate_path=str(cpath))
    worker._run_job(job)

    assert job.status == "done"
    # Mean speedup is (820+1080+1080)/3 / 1000 = 0.9933 < 1.02, yet steady speedup is 1.08 >= 1.02 -> promoted & traced!
    assert job.extra["screening"]["promoted"] is True
    assert job.extra["screening"]["steady_stage1_speedup"] == pytest.approx(1.08, abs=1e-3)
    assert eng.traced is True
    assert job.extra["cotenant_running_tiers"] == ["slow"]


def test_decode_verify_65_128_bucket_and_gpu_telemetry(tmp_path: Path):
    from kiln.bench.traffic import Request
    from kiln.engine.base import build_server_replay_extra
    from kiln.server.jobs import JobManager, sample_gpu_telemetry

    # 16 requests x DSpark K=8 -> effective_batch_tokens = 128 -> decode_mid + decode_verify_65_128
    reqs = [Request([1, 2, 3, 4], 16) for _ in range(16)]
    extra = build_server_replay_extra(reqs, decode_tps=640.0, prefill_tps=70000.0, itl_samples_ms=[34.0], spec_tokens_per_req=8)
    assert extra["effective_batch_tokens"] == 128
    assert "decode_small" not in extra["bucket_tps"]
    assert extra["bucket_tps"]["decode_mid"] == pytest.approx(640.0)
    assert extra["bucket_tps"]["decode_verify_65_128"] == pytest.approx(640.0)

    # Archive & leaderboard expose decode_verify_65_128 sorting
    traffic = tmp_path / "traffic.jsonl"
    synth_traffic(str(traffic), n=2, isl=16, osl=8)
    run = RunConfig(name="verify-bucket-lb", engine=EngineConfig(kind="mock"), tiers=[TierConfig(name="fast", repeats=1)], traffic_file=str(traffic), workdir=str(tmp_path / "runs"))
    mgr = JobManager(run, [], local_tiers=set())
    j1 = mgr.submit("a1", "fast", "def make_forward(m): return m.forward\n")
    j2 = mgr.submit("a2", "fast", "def f(): return 1\ndef make_forward(m): return m.forward\n")
    j1.status, j1.speedup, j1.extra = "done", 1.10, {"bucket_speedups": {"decode_verify_65_128": 1.02}}
    j2.status, j2.speedup, j2.extra = "done", 1.05, {"bucket_speedups": {"decode_verify_65_128": 1.18}}
    lb = mgr.leaderboard("fast", sort_by="decode_verify_65_128")
    assert lb[0]["id"] == j2.id
    arch = mgr.archive("fast")
    assert "decode_verify_65_128" in arch["regimes"]
    assert arch["regimes"]["decode_verify_65_128"]["top"][0]["id"] == j2.id

    # GPU clock/power telemetry flags thermal/power throttling cleanly
    tel_throttled = sample_gpu_telemetry(
        [0, 1, 2, 3],
        runner=lambda *a, **kw: "1500, 1980, 480.0, 500.0\n1520, 1980, 485.0, 500.0\n",
    )
    assert tel_throttled is not None
    assert tel_throttled["clock_throttled"] is True
    assert tel_throttled["min_sm_clock_mhz"] == pytest.approx(1500.0)

    tel_ok = sample_gpu_telemetry(
        [0, 1],
        runner=lambda *a, **kw: "1920, 1980, 320.0, 500.0\n1950, 1980, 315.0, 500.0\n",
    )
    assert tel_ok is not None and tel_ok["clock_throttled"] is False


# --------------------------------------------------------------------------- Commit 5: SGLang auto-enable-metrics, AgentX offline local-path preflight & NVSwitch multicast probe
def test_sglang_server_auto_enables_metrics_and_respects_explicit_false(monkeypatch, tmp_path: Path):
    from types import SimpleNamespace
    import kiln.engine.sglang_server as ss

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILN_EXT_CACHE_ROOT", str(tmp_path / "ext_cache"))
    cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0
        def poll(self): return None

    def fake_popen(cmd, env=None, stdout=None, stderr=None, start_new_session=False):
        cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(ss.subprocess, "Popen", fake_popen)

    # 1. AgentX tier auto-enables --enable-metrics
    eng1 = ss.SGLangServerEngine(
        EngineConfig(kind="sglang_server", model="thinkingmachines/Inkling-2-Mini"),
        TierConfig(name="slow", port=31401, agentx={"benchmark_duration_s": 900}),
    )
    monkeypatch.setattr(eng1.http, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
    monkeypatch.setattr(eng1, "_rpc", lambda *a, **kw: {"ok": True})
    eng1.start()
    assert "--enable-metrics" in cmds[-1]

    # 2. Speculative tier auto-enables --enable-metrics
    eng2 = ss.SGLangServerEngine(
        EngineConfig(kind="sglang_server", model="m", extra_args={"speculative_algorithm": "DSPARK"}),
        TierConfig(name="fast", port=31400),
    )
    monkeypatch.setattr(eng2.http, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
    monkeypatch.setattr(eng2, "_rpc", lambda *a, **kw: {"ok": True})
    eng2.start()
    assert "--enable-metrics" in cmds[-1]

    # 3. Explicit enable_metrics: False is respected
    eng3 = ss.SGLangServerEngine(
        EngineConfig(kind="sglang_server", model="m", extra_args={"speculative_algorithm": "DSPARK"}),
        TierConfig(name="fast_off", port=31402, engine_overrides={"enable_metrics": False}),
    )
    monkeypatch.setattr(eng3.http, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
    monkeypatch.setattr(eng3, "_rpc", lambda *a, **kw: {"ok": True})
    eng3.start()
    assert "--enable-metrics" not in cmds[-1]


def test_offline_agentx_local_tokenizer_path_caught_in_doctor_and_preflight(tmp_path: Path):
    from kiln.agents.launcher import _validate_offline_model_paths
    from kiln.engine.sglang_server import SGLangServerEngine

    local_model = tmp_path / "Inkling-2-Mini"
    local_model.mkdir()

    run_bad = RunConfig(
        name="offline-ax-bad",
        engine=EngineConfig(kind="sglang_server", model=str(local_model)),
        tiers=[TierConfig(name="slow", agentx={"benchmark_duration_s": 900})],
    )
    errs = _validate_offline_model_paths(run_bad, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path / "hf")})
    assert any("HFValidationError" in e for e in errs)

    eng_bad = SGLangServerEngine(run_bad.engine, run_bad.tiers[0])
    with pytest.raises(RuntimeError, match="HFValidationError"):
        eng_bad._preflight_agentx(env={"HF_HUB_OFFLINE": "1"})

    # Setting engine.tokenizer to a cached HF repo ID resolves both checks cleanly.
    hf_cache = tmp_path / "hf_ok"
    (hf_cache / "models--thinkingmachines--Inkling-2-Mini").mkdir(parents=True)
    run_ok = RunConfig(
        name="offline-ax-ok",
        engine=EngineConfig(
            kind="sglang_server",
            model=str(local_model),
            tokenizer="thinkingmachines/Inkling-2-Mini",
        ),
        tiers=[TierConfig(name="slow", agentx={"benchmark_duration_s": 900})],
    )
    assert _validate_offline_model_paths(run_ok, env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(hf_cache)}) == []
    eng_ok = SGLangServerEngine(run_ok.engine, run_ok.tiers[0])
    eng_ok._preflight_agentx(env={"HF_HUB_OFFLINE": "1"})


def test_nvlink_multicast_fabric_probe_catches_rc401_and_passes_healthy():
    from kiln.costmodel.probe import _probe_nvlink_multicast_fabric

    class _FakeLibCuda:
        def __init__(self, bind_rc: int = 0, supported: int = 1):
            self.bind_rc = bind_rc
            self.supported = supported
            self.released: list[int] = []
            self.unbound = False

        def cuDeviceGetAttribute(self, out_ptr, attr, dev):
            out_ptr._obj.value = self.supported
            return 0

        def cuMulticastGetGranularity(self, out_ptr, prop_ptr, opt):
            out_ptr._obj.value = 2 * 1024 * 1024
            return 0

        def cuMulticastCreate(self, handle_ptr, prop_ptr):
            handle_ptr._obj.value = 101
            return 0

        def cuMulticastAddDevice(self, handle, dev):
            return 0

        def cuMemCreate(self, handle_ptr, size, prop_ptr, flags):
            handle_ptr._obj.value = 202
            return 0

        def cuMulticastBindMem(self, mc_h, mc_off, mem_h, mem_off, size, flags):
            return self.bind_rc

        def cuMulticastUnbind(self, mc_h, dev, off, size):
            self.unbound = True
            return 0

        def cuMemRelease(self, handle):
            self.released.append(int(handle.value))
            return 0

    # Broken node (e.g. node 003243): cuMulticastBindMem fails with rc=401 NV_ERR_FABRIC_STATE_OUT_OF_SYNC
    bad_drv = _FakeLibCuda(bind_rc=401)
    bad = _probe_nvlink_multicast_fabric(8, "NVLink/NVSwitch (NV18)", cuda_driver=bad_drv)
    assert bad is not None
    assert bad["supported"] is True and bad["ok"] is False
    assert bad["stage"] == "cuMulticastBindMem"
    assert bad["rc"] == 401
    assert bad["error_name"] == "NV_ERR_FABRIC_STATE_OUT_OF_SYNC"
    assert set(bad_drv.released) == {101, 202}

    # Healthy node: rc=0 and resources cleaned up
    ok_drv = _FakeLibCuda(bind_rc=0)
    ok = _probe_nvlink_multicast_fabric(8, "NVLink/NVSwitch (NV18)", cuda_driver=ok_drv)
    assert ok is not None
    assert ok["supported"] is True and ok["ok"] is True and ok["rc"] == 0
    assert ok_drv.unbound is True and set(ok_drv.released) == {101, 202}

    # Single-GPU / PCIe without driver skips cleanly
    assert _probe_nvlink_multicast_fabric(1, "Single-GPU") is None
    assert _probe_nvlink_multicast_fabric(4, "PCIe/SYS") is None


# --------------------------------------------------------------------------- Commit 6: Codified SM90 / SGLang agent guardrails
def test_agent_prompt_and_roles_codify_sm90_sglang_guardrails():
    from kiln.agents.launcher import PROMPT, ROLE_PROMPTS

    prompt_text = PROMPT.read_text(encoding="utf-8")
    for needle in (
        "cuda_graph_backend_prefill",
        "launch_dependents",
        "equal_to_1",
        "decode_verify_65_128",
        "kiln certify",
        "temperature=1.0",
    ):
        assert needle in prompt_text, f"Missing guardrail {needle!r} in prompt.md"

    assert "equal_to_1" in ROLE_PROMPTS["auditor"]
    assert "launch_dependents" in ROLE_PROMPTS["auditor"]
    assert "kiln certify" in ROLE_PROMPTS["auditor"]
    assert "--cascade-ast" in ROLE_PROMPTS["auditor"]
    assert ":patch1" in ROLE_PROMPTS["synthesizer"]
