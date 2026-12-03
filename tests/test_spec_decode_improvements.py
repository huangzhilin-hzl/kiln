"""Tests for first-class speculative decoding contracts, acceptance gates, and stage/ceiling modeling."""
from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


# --------------------------------------------------------------------------- Commit 1: SpecContext, draft rollback, spec phases & vLLM draft snapshots
def test_vllm_hot_reload_passes_spec_context_and_rolls_back_draft_without_restore(tmp_path: Path):
    from kiln.engine.vllm_ext import HotReloadExt
    from kiln.patches import current_spec_context

    class _DraftDecoder:
        def embed_block(self, x):
            return x + 10

        def forward(self, x):
            return self.embed_block(x)

    class _DraftModel:
        def __init__(self):
            self.decoder = _DraftDecoder()

        def named_modules(self):
            yield "", self
            yield "decoder", self.decoder

        def forward(self, x):
            return self.decoder.forward(x)

    class _Speculator:
        def __init__(self, model):
            self.model = model
            self.num_speculative_steps = 7

        def _sample_sequential(self, x):
            return x + self.num_speculative_steps

    class _TargetModel:
        def __init__(self):
            self.shared_lm_head = _DraftDecoder()

        def named_modules(self):
            yield "", self
            yield "shared_lm_head", self.shared_lm_head

        def forward(self, x):
            return x * 2

    class _Worker(HotReloadExt):
        def __init__(self):
            self.target = _TargetModel()
            self.draft = _DraftModel()
            self.spec = _Speculator(self.draft)
            self.model_runner = SimpleNamespace(
                get_model=lambda: self.target,
                speculator=self.spec,
                cudagraph_manager=SimpleNamespace(graphs={}),
            )
            self.model_config = SimpleNamespace(enforce_eager=True)
            self.vllm_config = SimpleNamespace(
                compilation_config=SimpleNamespace(mode="NONE", cudagraph_mode="NONE"),
                speculative_config={"method": "dspark", "num_speculative_tokens": 7},
            )
            self.rebuilds = 0

        def _kiln_rebuild(self):
            self.rebuilds += 1

        def _kiln_release_graphs(self):
            pass

    w = _Worker()
    info = w.kiln_info()
    assert info["has_speculator"] is True
    assert info["speculator_cls"] == "_Speculator"
    assert info["draft_model_cls"] == "_DraftModel"

    # Candidate 1: 2-arg make_forward(model, spec_ctx) mutates draft forward, class methods, and scalar config WITHOUT restore()
    cand1 = tmp_path / "cand_two_arg.py"
    cand1.write_text(
        textwrap.dedent("""\
            from kiln.patches import current_spec_context

            def make_forward(model, spec_ctx):
                assert spec_ctx is not None
                assert spec_ctx is current_spec_context(model)
                assert spec_ctx.engine == "vllm"
                spec_ctx.speculator.num_speculative_steps = 3
                type(spec_ctx.speculator)._sample_sequential = lambda self, x: x + 99
                type(spec_ctx.draft_model.decoder).embed_block = lambda self, x: x + 500
                spec_ctx.draft_model.decoder.forward = lambda x: x + 777
                return lambda x: x * 3
        """),
        encoding="utf-8",
    )

    w.kiln_hot_reload(str(cand1))
    assert w.target.forward(2) == 6
    assert w.spec.num_speculative_steps == 3
    assert w.spec._sample_sequential(1) == 100
    assert w.draft.decoder.embed_block(1) == 501
    assert w.draft.forward(1) == 778

    # Teardown must restore target forward, draft submodule forward, monkey-patched class methods, and scalar knobs!
    w.kiln_teardown()
    assert current_spec_context(w.target) is None
    assert w.target.forward(2) == 4
    assert w.spec.num_speculative_steps == 7
    assert w.spec._sample_sequential(1) == 8
    assert w.draft.decoder.embed_block(1) == 11
    assert w.draft.forward(1) == 11

    # Candidate 2: legacy 1-arg @kiln_patch + 2-arg @kiln_patch(phase="draft") via make_composite_forward
    cand2 = tmp_path / "cand_composite.py"
    cand2.write_text(
        textwrap.dedent("""\
            from kiln.patches import current_spec_context, kiln_patch, make_composite_forward

            @kiln_patch("target_one_arg", phase="verify")
            def patch_target(model):
                assert current_spec_context(model) is not None
                orig = model.forward
                return (lambda x: orig(x) + 1), None

            @kiln_patch("draft_two_arg", phase="draft")
            def patch_draft(model, spec_ctx):
                assert spec_ctx.draft_model is not None
                spec_ctx.speculator.num_speculative_steps = 5

            make_forward, restore = make_composite_forward(globals())
        """),
        encoding="utf-8",
    )
    w.kiln_hot_reload(str(cand2))
    assert w.target.forward(2) == 5
    assert w.spec.num_speculative_steps == 5
    w.kiln_teardown_lazy()
    assert w.target.forward(2) == 4
    assert w.spec.num_speculative_steps == 7


def test_sglang_hot_reload_spec_context_rollback_and_pd_phase_skip(tmp_path: Path):
    from kiln.engine.sglang_ext import SGLangHotReloadController
    from kiln.patches import inspect_candidate_source, patch_matches_pd_role, PatchSpec

    class _DraftBlock:
        def propose_step(self, x):
            return x + 1

        def forward(self, x):
            return self.propose_step(x)

    class _DraftModel:
        def __init__(self):
            self.markov_head = _DraftBlock()

        def named_modules(self):
            yield "", self
            yield "markov_head", self.markov_head

        def forward(self, x):
            return self.markov_head.forward(x)

    class _TargetModel:
        def named_modules(self):
            yield "", self

        def forward(self, x):
            return x

    class _SpecWorker:
        def __init__(self, target_runner, draft_runner):
            self.target_worker = SimpleNamespace(model_runner=target_runner)
            self.draft_model_runner = draft_runner
            self.speculative_num_steps = 8

        def verify(self, x):
            return x + self.speculative_num_steps

    sa = SimpleNamespace(disable_cuda_graph=True, speculative_algorithm="DSPARK", disaggregation_mode="null")
    t_model = _TargetModel()
    d_model = _DraftModel()
    t_runner = SimpleNamespace(model=t_model, server_args=sa, tp_rank=0)
    d_runner = SimpleNamespace(model=d_model, server_args=sa, tp_rank=0)
    spec_worker = _SpecWorker(t_runner, d_runner)
    sched = SimpleNamespace(tp_worker=spec_worker, dp_rank=0, server_args=sa)
    ctrl = SGLangHotReloadController(sched)
    rebuilds = {"n": 0}
    ctrl._rebuild = lambda: rebuilds.__setitem__("n", rebuilds["n"] + 1)

    # PD role matching for draft / verify / spec_policy phases
    for phase in ("decode", "draft", "verify", "spec_policy"):
        ps = PatchSpec(name="p", phase=phase)
        assert patch_matches_pd_role(ps, "both") is True
        assert patch_matches_pd_role(ps, "decode") is True
        assert patch_matches_pd_role(ps, "prefill") is False
    assert patch_matches_pd_role(PatchSpec(name="p", phase="prefill"), "prefill") is True
    assert patch_matches_pd_role(PatchSpec(name="p", phase="prefill"), "decode") is False

    # Pure draft-phase composite candidate skips graph rebuild on a prefill PD role
    draft_cand = tmp_path / "draft_only.py"
    draft_src = textwrap.dedent("""\
        from kiln.patches import kiln_patch, make_composite_forward

        @kiln_patch("dspark_fast_markov", phase="draft", targets=["markov_head"])
        def patch_dspark(model, spec_ctx):
            assert spec_ctx.engine == "sglang"
            spec_ctx.speculator.speculative_num_steps = 4
            type(spec_ctx.speculator).verify = lambda self, x: x + 42
            type(spec_ctx.draft_model.markov_head).propose_step = lambda self, x: x + 77

        make_forward, restore = make_composite_forward(globals())
    """)
    draft_cand.write_text(draft_src, encoding="utf-8")

    info = inspect_candidate_source(draft_src)
    assert info["effective_phase"] == "draft"
    assert "dspark" in info["tags"]

    # On prefill role: patch skipped AND graph rebuild skipped
    ctrl.kiln_hot_reload(str(draft_cand), pd_role="prefill")
    assert ctrl._kiln_last_skipped_graph_rebuild is True
    assert rebuilds["n"] == 0
    assert spec_worker.speculative_num_steps == 8
    ctrl.kiln_teardown_lazy()

    # On decode role: patch applies cleanly and auto-rolls back without manual restore()
    ctrl.kiln_hot_reload(str(draft_cand), pd_role="decode")
    assert ctrl._kiln_last_skipped_graph_rebuild is False
    assert rebuilds["n"] == 1
    assert spec_worker.speculative_num_steps == 4
    assert spec_worker.verify(1) == 43
    assert d_model.forward(1) == 78

    ctrl.kiln_teardown_lazy()
    assert spec_worker.speculative_num_steps == 8
    assert spec_worker.verify(1) == 9
    assert d_model.forward(1) == 2


def test_vllm_snapshot_capture_records_both_target_and_draft_submodules(tmp_path: Path):
    from kiln.engine.vllm_ext import HotReloadExt

    class _Block:
        def forward(self, x):
            return x * 2.0

    class _Target:
        def __init__(self):
            self.moe = _Block()

        def named_modules(self):
            yield "", self
            yield "layers.0.moe", self.moe

        def forward(self, x):
            return self.moe.forward(x)

    class _Draft:
        def __init__(self):
            self.markov_head = _Block()

        def named_modules(self):
            yield "", self
            yield "dspark.markov_head", self.markov_head

        def forward(self, x):
            return self.markov_head.forward(x)

    class _Worker(HotReloadExt):
        def __init__(self):
            self.rank = 0
            self.target = _Target()
            self.draft = _Draft()
            self.model_runner = SimpleNamespace(
                get_model=lambda: self.target,
                speculator=SimpleNamespace(model=self.draft),
            )
            self.vllm_config = SimpleNamespace(speculative_config={"method": "dspark"})

    w = _Worker()
    snap_dir = tmp_path / "snaps"
    en = w.kiln_enable_snapshot_capture(str(snap_dir), m_buckets=[1, 8, 32])
    attached_tags = {row["tag"] for row in en["attached"]}
    assert {"moe", "dspark"}.issubset(attached_tags)

    x = np.ones((8, 16), dtype=np.float32)
    w.target.forward(x)
    w.draft.forward(x)
    manifest = w.kiln_finish_snapshot_capture()
    snap_tags = {row["tag"] for row in manifest["snapshots"]}
    assert {"moe", "dspark"}.issubset(snap_tags)


# --------------------------------------------------------------------------- Commit 2: vLLM window-delta spec metrics, seeded probes & fast-tier spec acceptance gate
def test_vllm_server_window_delta_metrics_and_seeded_extra_probe():
    import json
    import httpx
    from kiln.bench.traffic import Request
    from kiln.config import EngineConfig, TierConfig
    from kiln.engine.vllm_server import VLLMServerEngine, _compute_spec_metrics_delta

    # Cumulative counter delta overrides stale lifetime gauges
    delta = _compute_spec_metrics_delta(
        {
            "spec_decode_accepted_tokens": 20000.0,
            "spec_decode_num_drafts": 10000.0,
            "spec_accept_length": 3.0,
        },
        {
            "spec_decode_accepted_tokens": 20010.0,
            "spec_decode_num_drafts": 10100.0,
            "spec_accept_length": 2.98,
        },
    )
    assert delta["spec_decode_accepted_tokens"] == pytest.approx(10.0)
    assert delta["spec_decode_num_drafts"] == pytest.approx(100.0)
    assert delta["spec_decode_acc_per_draft"] == pytest.approx(0.10)
    assert delta["spec_accept_length"] == pytest.approx(1.10)

    state = {
        "t1_crash": False,
        "sampled_nan": False,
        "acc_total": 20000.0,
        "drafts_total": 10000.0,
        "delta_acc_per_req": 25.0,
        "delta_drafts_per_req": 10.0,
        "seen_seeds": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/reset_prefix_cache":
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/metrics":
            body = (
                f"vllm:spec_decode_num_accepted_tokens_total {state['acc_total']}\n"
                f"vllm:spec_decode_num_drafts_total {state['drafts_total']}\n"
                "vllm:spec_decode_mean_acceptance_length 3.5\n"
            )
            return httpx.Response(200, text=body)
        if request.url.path == "/v1/completions":
            req = json.loads(request.content.decode())
            prompt = req["prompt"]
            if len(prompt) == 1 and state["t1_crash"]:
                return httpx.Response(500, text="Triton equal_to_1 crash")
            if req.get("temperature", 0.0) > 0:
                if "seed" in req:
                    state["seen_seeds"].append(req["seed"])
                state["acc_total"] += state["delta_acc_per_req"]
                state["drafts_total"] += state["delta_drafts_per_req"]
            n = int(req["max_tokens"])
            toks = [100 + i for i in range(n)]
            lp_val = "nan" if (req.get("temperature", 0.0) > 0 and state["sampled_nan"]) else -0.2
            if req.get("stream"):
                chunk = {
                    "choices": [{"text": "x", "token_ids": toks}],
                    "usage": {"completion_tokens": n},
                }
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "text": "ok",
                            "token_ids": toks,
                            "logprobs": {"token_logprobs": [lp_val] * n},
                        }
                    ],
                    "usage": {"completion_tokens": n},
                },
            )
        return httpx.Response(404)

    cfg = EngineConfig(
        kind="vllm_server",
        model="dummy/model",
        extra_args={"speculative_config": {"method": "dspark", "num_speculative_tokens": 7}},
    )
    eng = VLLMServerEngine(cfg, TierConfig(name="fast"))
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    try:
        assert eng._spec_verify_width() == 8

        # Healthy baseline records seeded sampled_spec_accept_length = 1 + 25/10 = 3.5
        ok, err, base_meta = eng.extra_correctness_probe([[10, 11, 12], [20, 21, 22]], spec_probe_seed=77)
        assert ok is True and err == ""
        assert base_meta["sampled_spec_accept_length"] == pytest.approx(3.5)
        assert base_meta["spec_probe_seed"] == 77
        assert state["seen_seeds"] == [77, 77]

        # T=1 crash caught immediately
        state["t1_crash"] = True
        ok_t1, err_t1, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_t1 is False and "T=1 single-token probe failed" in err_t1
        state["t1_crash"] = False

        # Non-finite sampled logprob caught immediately
        state["sampled_nan"] = True
        ok_nan, err_nan, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_nan is False and "non-finite" in err_nan.lower()
        state["sampled_nan"] = False

        # Sampled speculative collapse caught even with 20,000 historical healthy accepts in cumulative counters
        state["delta_acc_per_req"] = 0.0
        state["delta_drafts_per_req"] = 10.0
        ok_col, err_col, _ = eng.extra_correctness_probe([[10, 11, 12]], baseline_meta=base_meta)
        assert ok_col is False and "Sampled speculative probe collapsed" in err_col

        # measure_requests passes verify_width=8 -> decode_verify_65_128 for 16 requests
        reqs = [Request([1, 2, 3, 4], 8) for _ in range(16)]
        res = eng.measure_requests(reqs, repeats=1, trace=False, skip_prefill=True)
        assert res.extra["effective_batch_tokens"] == 128
        assert "decode_verify_65_128" in res.extra["bucket_tps"]
    finally:
        eng.http.close()


def test_fast_tier_spec_acceptance_gate_blocks_silent_degradation_and_honors_spec_policy(tmp_path: Path):
    from kiln.bench.traffic import Request
    from kiln.config import EngineConfig, RunConfig, TierConfig
    from kiln.engine.mock import MockEngine
    from kiln.server.jobs import Job, TierWorker

    tier = TierConfig(
        name="fast",
        repeats=3,
        screen_repeats=1,
        screen_min_speedup=1.02,
        trace_kernels=True,
        trace_policy="on_improve",
        engine_overrides={"speculative_algorithm": "DSPARK", "mock_baseline_spec_accept_length": 3.6},
    )
    run = RunConfig(
        name="spec-gate-test",
        engine=EngineConfig(kind="mock"),
        tiers=[tier],
        workdir=str(tmp_path),
    )
    reqs = [Request([1, 2, 3, 4], 8) for _ in range(4)]
    worker = TierWorker(run, tier, reqs, tmp_path / "jobs", local=False)
    eng = MockEngine(tier)
    worker.engine = eng
    worker._measure_baseline()
    assert worker.baseline_extra["spec_accept_length"] == pytest.approx(3.6)

    # 1. Pure kernel patch silently degrades accept_length 3.6 -> 2.4 (ratio 0.667 < 0.90) despite 1.25x speedup:
    #    must fail immediately at Stage-1 screening as "incorrect" without running Stage-2 trace!
    bad_kernel = tmp_path / "bad_kernel.py"
    bad_kernel.write_text(
        "SPEEDUP = 1.25\nSPEC_ACCEPT_LENGTH = 2.4\ndef make_forward(m): return m.forward\n",
        encoding="utf-8",
    )
    j_bad = Job(id="j_bad", agent="a1", tier="fast", note="broken-draft-kernel", candidate_path=str(bad_kernel))
    worker._run_job(j_bad)
    assert j_bad.status == "incorrect"
    assert "Speculative acceptance degraded" in (j_bad.error or "")
    assert j_bad.kernel_report is None
    assert j_bad.extra["spec_policy_exempt"] is False
    assert j_bad.extra["spec_accept_ratio"] == pytest.approx(2.4 / 3.6, abs=1e-3)

    # 2. Explicit spec_policy patch with 2.4 accept_length (ratio 0.667 >= 0.35 floor) passes cleanly
    policy_ok = tmp_path / "policy_ok.py"
    policy_ok.write_text(
        textwrap.dedent("""\
            from kiln.patches import kiln_patch, make_composite_forward
            SPEEDUP = 1.18
            SPEC_ACCEPT_LENGTH = 2.4

            @kiln_patch("dyn_cutoff", phase="spec_policy")
            def patch_policy(model, spec_ctx=None):
                return None

            make_forward, restore = make_composite_forward(globals())
        """),
        encoding="utf-8",
    )
    j_pol = Job(id="j_pol", agent="a2", tier="fast", note="adaptive-cutoff", candidate_path=str(policy_ok))
    worker._run_job(j_pol)
    assert j_pol.status == "done"
    assert j_pol.extra["spec_policy_exempt"] is True
    assert j_pol.extra["spec_accept_ratio"] == pytest.approx(2.4 / 3.6, abs=1e-3)

    # 3. Even an explicit spec_policy patch that collapses acceptance to 1.0 (AR) is rejected below collapse floor
    policy_col = tmp_path / "policy_collapse.py"
    policy_col.write_text(
        "KILN_ALLOW_SPEC_DROP = True\nSPEEDUP = 1.10\nSPEC_ACCEPT_LENGTH = 1.0\ndef make_forward(m): return m.forward\n",
        encoding="utf-8",
    )
    j_col = Job(id="j_col", agent="a3", tier="fast", note="collapsed-policy", candidate_path=str(policy_col))
    worker._run_job(j_col)
    assert j_col.status == "incorrect"
    assert "collapsed acceptance below floor" in (j_col.error or "")


# --------------------------------------------------------------------------- Commit 3: Speculative CostModel N* search & Profiler stage / 3-factor ceiling attribution
def test_costmodel_spec_step_time_and_batch_dependent_budget_search(capsys):
    import json
    import kiln.cli as cli_mod
    from kiln.costmodel.model import (
        CHIPS,
        MODELS,
        ParallelConfig,
        expected_accept_length,
        search_spec_budget,
        spec_step_time,
    )
    from kiln.costmodel.probe import HardwareProfile

    m_ink = MODELS["inkling2-mini"]
    assert expected_accept_length(m_ink, 0) == pytest.approx(1.0)
    assert expected_accept_length(m_ink, m_ink.spec_draft_tokens) == pytest.approx(m_ink.mtp_accept)
    assert expected_accept_length(m_ink, 1) > 1.0
    assert expected_accept_length(m_ink, 12) >= expected_accept_length(m_ink, m_ink.spec_draft_tokens)

    # Analytical verification width inflates MoE expert activation at B=1 and amortizes strongly at B=16
    b300 = HardwareProfile.load("profiles/b300_hw_profile.json").to_chip_spec()
    c1 = ParallelConfig(1, 1, 1, 1)
    s0_b1 = spec_step_time(m_ink, c1, b300, batch=1, ctx_len=8192, draft_tokens=0)
    s7_b1 = spec_step_time(m_ink, c1, b300, batch=1, ctx_len=8192, draft_tokens=7)
    assert s0_b1["t_draft_s"] == 0.0 and s0_b1["speedup_vs_ar"] == pytest.approx(1.0)
    assert s7_b1["t_draft_s"] > 0.0
    assert s7_b1["t_verify_s"] > s0_b1["t_verify_s"]
    assert s7_b1["verify_width"] == 8

    s7_b16 = spec_step_time(m_ink, c1, b300, batch=16, ctx_len=8192, draft_tokens=7)
    assert s7_b16["speedup_vs_ar"] > 2.5

    # As batch scales into compute/MoE saturation on H20-3e, optimal draft budget N* shrinks cleanly
    h20 = HardwareProfile.load("profiles/h20_3e_hw_profile.json").to_chip_spec()
    m_dsv = MODELS["deepseek-v4.1-flash"]
    c8 = ParallelConfig(8, 1, 1, 8)
    low_b = search_spec_budget(m_dsv, c8, h20, batch=1, ctx_len=9216, max_draft_tokens=10)
    high_b = search_spec_budget(m_dsv, c8, h20, batch=128, ctx_len=9216, max_draft_tokens=10)
    assert low_b["optimal_draft_tokens"] > 0
    assert low_b["optimal_speedup_vs_ar"] > 1.3
    assert low_b["optimal_draft_tokens"] >= high_b["optimal_draft_tokens"]
    assert low_b["optimal_speedup_vs_ar"] > high_b["optimal_speedup_vs_ar"]

    # CLI `--spec-search --json` outputs sweep across batch sizes
    cli_mod.main([
        "costmodel",
        "--model", "inkling2-mini",
        "-p", "profiles/b300_hw_profile.json",
        "--max-chips", "1",
        "--spec-search",
        "--max-draft-tokens", "8",
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "spec_search"
    assert out["model"] == "inkling2-mini"
    assert len(out["sweeps"]) == 7
    assert all("optimal_draft_tokens" in row and "optimal_speedup_vs_ar" in row for row in out["sweeps"])


def test_profiler_spec_stage_attribution_and_three_factor_ceiling():
    from kiln.costmodel.probe import HardwareProfile
    from kiln.engine.vllm_profiler import (
        analyze_trace_events,
        compute_roofline_attribution,
        diff_traces,
        format_trace_report,
    )

    # Trace combining CPU user_annotation spans + CUDA-graph kernel naming (draft / verify / sample_bookkeeping)
    base_events = [
        {"ph": "X", "cat": "user_annotation", "name": "dspark_propose_step", "ts": 0.0, "dur": 400.0},
        {"ph": "X", "cat": "kernel", "name": "cutlass_fp8_gemm_small", "ts": 10.0, "dur": 180.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "dspark_embed_block_kernel", "ts": 200.0, "dur": 150.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "gumbel_rejection_sample_kernel", "ts": 410.0, "dur": 90.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "flashinfer_mla_verify_attn", "ts": 600.0, "dur": 500.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "humming_moe_grouped_gemm", "ts": 1120.0, "dur": 680.0, "args": {"stream": 7}},
    ]
    cand_events = [
        {"ph": "X", "cat": "user_annotation", "name": "dspark_propose_step", "ts": 0.0, "dur": 250.0},
        {"ph": "X", "cat": "kernel", "name": "cutlass_fp8_gemm_small", "ts": 10.0, "dur": 120.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "dspark_embed_block_kernel", "ts": 140.0, "dur": 60.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "gumbel_rejection_sample_kernel", "ts": 260.0, "dur": 40.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "flashinfer_mla_verify_attn", "ts": 350.0, "dur": 500.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "humming_moe_grouped_gemm", "ts": 860.0, "dur": 640.0, "args": {"stream": 7}},
    ]

    base_ana = analyze_trace_events(base_events, trace_path="base.json")
    cand_ana = analyze_trace_events(cand_events, trace_path="cand.json")
    assert base_ana is not None and cand_ana is not None

    # Annotation span assigned `cutlass_fp8_gemm_small` inside `dspark_propose_step` to "draft"!
    assert base_ana.stage_us["draft"] == pytest.approx(330.0)
    assert base_ana.stage_us["sample_bookkeeping"] == pytest.approx(90.0)
    assert base_ana.stage_us["verify"] == pytest.approx(1180.0)
    assert base_ana.stage_launches == {"draft": 2, "sample_bookkeeping": 1, "verify": 2}

    # Round-trip serialization preserves stage breakdown
    restored = type(cand_ana).from_dict(cand_ana.to_dict())
    assert restored.stage_us == pytest.approx(cand_ana.stage_us)
    assert restored.stage_launches == cand_ana.stage_launches

    td = diff_traces(cand_ana, base_ana)
    assert td["stage_delta_ms"]["draft"] == pytest.approx(-0.15)
    assert td["stage_delta_ms"]["sample_bookkeeping"] == pytest.approx(-0.05)
    assert td["stage_delta_ms"]["verify"] == pytest.approx(-0.04)

    hw = HardwareProfile.load("profiles/b300_hw_profile.json")
    rf = compute_roofline_attribution(
        cand_ana,
        hw,
        model_name="inkling2-mini",
        tp_size=1,
        decode_tps=2400.0,
        prefill_tps=80_000.0,
        batch_size=16,
        spec_accept_length=3.6,
        spec_verify_tokens=8,
    )
    assert rf is not None
    sc = rf["spec_ceiling"]
    assert sc is not None
    assert sc["tau"] == pytest.approx(3.6)
    assert sc["tau_best"] == pytest.approx(8.0)
    assert sc["f_tau"] == pytest.approx(8.0 / 3.6, rel=1e-3)
    assert sc["f_kernel"] >= 1.0
    assert sc["f_engine"] >= 1.0
    assert sc["f_ceiling"] == pytest.approx(sc["f_tau"] * sc["f_kernel"] * sc["f_engine"], rel=1e-2)
    assert sc["primary_direction"] in ("spec_policy_or_drafter", "kernel", "engine_or_graph")
    assert set(sc["stage_share_pct"]) == {"draft", "verify", "sample_bookkeeping"}

    rep = format_trace_report(cand_ana, base_ana, rf)
    assert "[Spec Stages]" in rep
    assert "[Spec Ceiling]" in rep
    assert "focus=" in rep
