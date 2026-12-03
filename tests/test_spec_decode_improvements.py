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
