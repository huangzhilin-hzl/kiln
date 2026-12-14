"""Mocked unit tests for Commit 3: vLLM-Omni hot-reload extension, serving engine, and factory."""
from __future__ import annotations

import base64
import io
import json
import sys
import textwrap
import threading
import time
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from kiln.bench.correctness import MediaContract, evaluate_diffusion_correctness
from kiln.bench.traffic import MediaRequest
from kiln.config import CorrectnessConfig, EngineConfig, TierConfig
from kiln.engine.factory import make_engine
from kiln.engine.vllm_omni_ext import (
    OmniHotReloadExt,
    decode_probe_value,
    serialize_probe_value,
)
from kiln.engine.vllm_omni_server import (
    VLLMOmniOfflineEngine,
    VLLMOmniServerEngine,
    _omni_cli_args,
    validate_vllm_omni_args,
)
from kiln.micro.snapshots import DIFFUSION_SEQ_BUCKETS


# --------------------------------------------------------------------------- Helpers / Fakes
class _PoisonOffloadPlaceholder:
    """Simulates a meta / zero-storage layerwise-offloaded weight placeholder that crashes on touch."""

    def __init__(self, shape=(4096, 4096)):
        self.shape = shape
        self.is_meta = True
        self.device = SimpleNamespace(type="meta")

    def numel(self) -> int:
        prod = 1
        for d in self.shape:
            prod *= d
        return prod

    def untyped_storage(self):
        return SimpleNamespace(nbytes=0)

    @property
    def data(self):
        raise AssertionError("Offload placeholder `.data` must never be dereferenced!")

    def cpu(self):
        raise AssertionError("Offload placeholder `.cpu()` must never be called!")

    def numpy(self):
        raise AssertionError("Offload placeholder `.numpy()` must never be called!")

    def __getitem__(self, idx):
        raise AssertionError("Offload placeholder must never be indexed!")


class _FakeSubmodule:
    def __init__(self, name: str, *, with_offload: bool = False):
        self.name = name
        self.scale = 1.0
        self.exact_projection_cache: dict[str, Any] = {}
        self.reference_kv_cache: dict[str, Any] = {}
        self._forward_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._forward_hooks: OrderedDict[int, Any] = OrderedDict()
        self._parameters: dict[str, Any] = {}
        if with_offload:
            self._parameters["weight"] = _PoisonOffloadPlaceholder()
            self.weight = self._parameters["weight"]
            self._forward_pre_hooks[1] = lambda m, inp: None
            self._forward_hooks[2] = lambda m, inp, out: None

    def named_modules(self, prefix: str = ""):
        yield prefix, self

    def forward(self, x):
        return x * self.scale


class _FakeDiT:
    def __init__(self, tag: str = "dit_base", *, with_offload: bool = False):
        self.tag = tag
        self.block0 = _FakeSubmodule("dit_block", with_offload=with_offload)
        self.adaln = _FakeSubmodule("adaln_mod", with_offload=with_offload)
        self.prompt_embeds_cache: dict[str, Any] = {}
        self.teacache_state: dict[str, Any] = {}

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        p0 = f"{prefix}.blocks.0.dit_block" if prefix else "blocks.0.dit_block"
        yield p0, self.block0
        p1 = f"{prefix}.blocks.0.adaln" if prefix else "blocks.0.adaln"
        yield p1, self.adaln

    def forward(self, x):
        return self.block0.forward(x)


class _FakeComponent:
    def __init__(self, sub_name: str):
        self._sub_name = sub_name
        self.prompt_embedding_cache: dict[str, Any] = {}
        self.sub = _FakeSubmodule(sub_name)

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        child = f"{prefix}.{self._sub_name}" if prefix else self._sub_name
        yield child, self.sub

    def forward(self, x):
        return self.sub.forward(x)


class _FakeCacheBackend:
    def __init__(self):
        self.threshold = 0.12
        self.entries = {"step0": [1, 2, 3]}
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1
        self.entries.clear()


class _FakeScheduler:
    def __init__(self):
        self.order = 2

    def step(self, x):
        return x


class _FakeGenerator:
    def __init__(self):
        self.seeds: list[int] = []

    def manual_seed(self, seed: int):
        self.seeds.append(int(seed))
        return self


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        *,
        json_body: Any = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._json_body = json_body
        if content is not None:
            self.content = content
        elif json_body is not None:
            self.content = json.dumps(json_body).encode("utf-8")
        else:
            self.content = b""
        self.headers = headers or ({"content-type": "application/json"} if json_body is not None else {})

    def json(self):
        if self._json_body is None:
            raise ValueError("No JSON body")
        return self._json_body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _make_textured_video(t_len: int = 6, h: int = 24, w: int = 24) -> np.ndarray:
    t_idx = np.arange(t_len, dtype=np.float32)[:, None, None]
    y_idx = np.arange(h, dtype=np.float32)[None, :, None]
    x_idx = np.arange(w, dtype=np.float32)[None, None, :]
    r = 128.0 + 45.0 * np.sin(2.0 * np.pi * (x_idx - 2.0 * t_idx) / 8.0) + 20.0 * np.cos(2.0 * np.pi * y_idx / 9.0)
    g = 120.0 + 40.0 * np.cos(2.0 * np.pi * (y_idx + 1.5 * t_idx) / 9.0) + 20.0 * np.sin(2.0 * np.pi * x_idx / 8.0)
    b = 132.0 + 35.0 * np.sin(2.0 * np.pi * (x_idx + y_idx - t_idx) / 10.0)
    frames = np.stack([r, g, b], axis=-1).astype(np.float32)
    for ti in range(t_len):
        x0 = (3 + 2 * ti) % (w - 6)
        y0 = (3 + ti) % (h - 6)
        frames[ti, y0 : y0 + 6, x0 : x0 + 6, :] = np.array([225.0, 50.0, 40.0], dtype=np.float32)
    return np.clip(frames, 0.0, 255.0)


def _make_audio(n: int = 2048, sr: int = 24000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)


def _make_worker_fixture(*, with_offload: bool = True, enforce_eager: bool = False):
    events: list[str] = []
    dit = _FakeDiT("fl2va_main", with_offload=with_offload)
    dit_ref2va = _FakeDiT("ref2va_var", with_offload=with_offload)
    text_encoder = _FakeComponent("qwen_vl_attention")
    video_vae = _FakeComponent("video_vae_conv3d")
    audio_vae = _FakeComponent("audio_vae_vocoder")
    scheduler = _FakeScheduler()
    cache_backend = _FakeCacheBackend()
    offload_manager = SimpleNamespace(mode="dlo", prefetch_depth=2)
    gen = _FakeGenerator()

    class _FakeCGManager:
        def __init__(self):
            self.graphs = {1: "g0"}
            self.pool = "pool_0"

        def release_graphs(self):
            events.append("cg_mgr:release_graphs")
            self.graphs.clear()

    cg_mgr = _FakeCGManager()

    class _FakePipeline:
        def __init__(self):
            self.transformer = dit
            self.fl2va = dit
            self.ref2va = dit_ref2va
            self.text_encoder = text_encoder
            self.video_vae = video_vae
            self.audio_vae = audio_vae
            self.scheduler = scheduler
            self.cache_backend = cache_backend
            self.offload_manager = offload_manager
            self.generator = gen
            self.prompt_cache = {"p1": [0.1, 0.2]}
            self.exact_projection_cache = {"k": "v"}
            self.reference_kv_cache = {"ref": "kv"}

        def release_denoise_graphs_after_denoise(self):
            events.append("pipe:release_denoise_graphs_after_denoise")

        def reset_prefix_cache(self):
            raise AssertionError("LLM reset_prefix_cache must NEVER be called on vLLM-Omni!")

    pipeline = _FakePipeline()

    class _FakeRunner:
        def __init__(self):
            self.pipeline = pipeline
            self.model = dit
            self.cudagraph_manager = cg_mgr
            self.stage_id = 1
            self.model_role = "denoise"
            self.enforce_eager = enforce_eager
            self.rng_resets = 0

        def get_model(self):
            return dit

        def invalidate_denoise_graphs(self):
            events.append("runner:invalidate_denoise_graphs")

        def switch_to_fresh_graph_pool(self):
            events.append("runner:fresh_pool")

        def capture_denoise_graphs(self):
            val = dit.forward(2.0)
            events.append(f"runner:capture:{val}")
            cg_mgr.graphs = {1: f"graph:{val}"}

        def reset_rng(self, seed: int = 42):
            self.rng_resets += 1
            events.append(f"runner:reset_rng:{seed}")

        def reset_prefix_cache(self):
            raise AssertionError("LLM reset_prefix_cache must NEVER be called on vLLM-Omni!")

    runner = _FakeRunner()
    ext = OmniHotReloadExt()
    ext.rank = 0
    ext.model_runner = runner
    return ext, runner, pipeline, dit, dit_ref2va, events


# --------------------------------------------------------------------------- 1. CLI args & validation
def test_omni_cli_args_and_validate_gb10_and_cfg_distilled():
    cli = _omni_cli_args(
        {
            "task_type": "fl2va",
            "num_gpus": 4,
            "usp": 4,
            "ring": 1,
            "tensor_parallel_size": 1,
            "text_encoder_tp_size": 4,
            "vae_patch_parallel_size": 4,
            "vae_parallel_mode": "patch",
            "vae_use_tiling": True,
            "cfg_parallel_size": 1,
            "quantization": "fp8",
            "enable_distributed_layerwise_offload": True,
            "dlo_no_use_allgather": True,
            "diffusion_attention_backend": "FLASH_ATTN",
            "cache_backend": "cache_dit",
            "trust_remote_code": True,
            "enable_cpu_offload": False,
            # Kiln-internal / LLM-only keys must NOT be emitted
            "unified_memory": False,
            "max_model_len": 8192,
            "max_concurrency": 2,
            "media_endpoint": "/v1/videos/sync",
            "unused_none": None,
        }
    )
    assert "--task-type" in cli and cli[cli.index("--task-type") + 1] == "fl2va"
    assert "--num-gpus" in cli and cli[cli.index("--num-gpus") + 1] == "4"
    assert "--usp" in cli and cli[cli.index("--usp") + 1] == "4"
    assert "--ring" in cli and cli[cli.index("--ring") + 1] == "1"
    assert "--tensor-parallel-size" in cli
    assert "--text-encoder-tp-size" in cli and cli[cli.index("--text-encoder-tp-size") + 1] == "4"
    assert "--vae-patch-parallel-size" in cli
    assert "--vae-parallel-mode" in cli and cli[cli.index("--vae-parallel-mode") + 1] == "patch"
    assert "--vae-use-tiling" in cli
    assert "--cfg-parallel-size" in cli and cli[cli.index("--cfg-parallel-size") + 1] == "1"
    assert "--quantization" in cli and cli[cli.index("--quantization") + 1] == "fp8"
    assert "--enable-distributed-layerwise-offload" in cli
    assert "--dlo-no-use-allgather" in cli
    assert "--diffusion-attention-backend" in cli and cli[cli.index("--diffusion-attention-backend") + 1] == "FLASH_ATTN"
    assert "--cache-backend" in cli and cli[cli.index("--cache-backend") + 1] == "cache_dit"
    assert "--trust-remote-code" in cli
    assert "--enable-cpu-offload" not in cli
    assert "--no-enable-cpu-offload" not in cli
    assert "--unified-memory" not in cli
    assert "--max-model-len" not in cli
    assert "--max-concurrency" not in cli
    assert "--media-endpoint" not in cli

    # GB10 unified-memory DLO / CPU offload rejection
    with pytest.raises(ValueError, match="OOM killer"):
        validate_vllm_omni_args(
            {"unified_memory": True, "enable_distributed_layerwise_offload": True}
        )
    with pytest.raises(ValueError, match="OOM killer"):
        validate_vllm_omni_args(
            {"unified_memory": True, "enable_cpu_offload": True}
        )
    with pytest.raises(ValueError, match="OOM killer"):
        validate_vllm_omni_args(
            {"--enable-distributed-layerwise-offload": True},
            env={"KILN_UNIFIED_MEMORY": "1"},
        )
    assert (
        validate_vllm_omni_args(
            {"unified_memory": False, "enable_distributed_layerwise_offload": True}
        )
        == []
    )

    # CFG-distilled warning when cfg_parallel_size > 1
    warns = validate_vllm_omni_args(
        {"model": "MiniMaxAI/MiniMax-H3", "task_type": "fl2va", "cfg_parallel_size": 2}
    )
    assert len(warns) == 1
    assert "cfg_parallel_size=2" in warns[0]
    assert "CFG-distilled" in warns[0]

    # No warning when cfg_parallel_size == 1 or non-distilled model
    assert (
        validate_vllm_omni_args(
            {"model": "MiniMaxAI/MiniMax-H3", "task_type": "fl2va", "cfg_parallel_size": 1}
        )
        == []
    )
    assert (
        validate_vllm_omni_args(
            {"model": "Wan-AI/Wan2.2-T2V-14B", "cfg_parallel_size": 2}
        )
        == []
    )

    # Invalid parallel degrees rejected
    with pytest.raises(ValueError):
        validate_vllm_omni_args({"usp": 0})
    with pytest.raises(ValueError):
        validate_vllm_omni_args({"num_gpus": -2})


# --------------------------------------------------------------------------- 2. OmniHotReloadExt lifecycle & offload safety
def test_omni_ext_context_reload_lazy_teardown_offload_and_cache_reset(tmp_path: Path, monkeypatch):
    ext, runner, pipeline, dit, dit_ref2va, events = _make_worker_fixture(with_offload=True)

    # Also register fake `vllm_omni.diffusion.graph` module and fake torch.compiler.reset
    graph_mod = types.ModuleType("vllm_omni.diffusion.graph")
    graph_mod.invalidate_denoise_graphs = lambda pipe: events.append(f"mod:invalidate:{type(pipe).__name__}")
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", graph_mod)

    compiler_resets: list[str] = []
    try:
        import torch

        if hasattr(torch, "compiler") and hasattr(torch.compiler, "reset"):
            monkeypatch.setattr(torch.compiler, "reset", lambda: compiler_resets.append("reset"))
    except ImportError:
        pass

    ctx = ext._kiln_build_omni_context()
    assert ctx.engine == "vllm_omni"
    assert ctx.pipeline is pipeline
    assert ctx.dit is dit
    assert "fl2va" in ctx.dit_variants and "ref2va" in ctx.dit_variants
    assert ctx.text_encoder is pipeline.text_encoder
    assert ctx.video_vae is pipeline.video_vae
    assert ctx.audio_vae is pipeline.audio_vae
    assert ctx.scheduler is pipeline.scheduler
    assert ctx.cache_backend is pipeline.cache_backend
    assert ctx.offload_manager is pipeline.offload_manager
    assert ctx.stage_id == 1
    assert ctx.model_role == "denoise"

    # Snapshot references to offload hooks & poisoned placeholder before reload
    orig_pre_hooks = dit.block0._forward_pre_hooks
    orig_post_hooks = dit.block0._forward_hooks
    orig_pre_fn = orig_pre_hooks[1]
    orig_post_fn = orig_post_hooks[2]
    orig_weight = dit.block0._parameters["weight"]

    # Populate all Omni caches to verify `_kiln_reset_omni_state` clears them all
    dit.block0.exact_projection_cache["a"] = 1
    dit.block0.reference_kv_cache["b"] = 2
    dit.prompt_embeds_cache["c"] = 3
    dit.teacache_state["d"] = 4
    pipeline.text_encoder.prompt_embedding_cache["e"] = 5

    cand1 = tmp_path / "cand1.py"
    cand1.write_text(
        textwrap.dedent(
            """\
            def make_forward(model, omni_ctx):
                assert omni_ctx is not None
                assert omni_ctx.engine == "vllm_omni"
                model.block0.scale = 3.0
                omni_ctx.dit_variants["ref2va"].block0.scale = 5.0
                omni_ctx.cache_backend.threshold = 0.33
                return lambda x: model.block0.forward(x) + 1.0
            """
        ),
        encoding="utf-8",
    )

    secs = ext.kiln_hot_reload(str(cand1))
    assert secs >= 0.0
    assert dit.forward(2.0) == 7.0
    assert dit_ref2va.block0.scale == 5.0
    assert pipeline.cache_backend.threshold == 0.33

    # Verify DiT denoise graph invalidation, module hook, cudagraph_manager, fresh pool, capture
    assert "runner:invalidate_denoise_graphs" in events
    assert "pipe:release_denoise_graphs_after_denoise" in events
    assert "mod:invalidate:_FakePipeline" in events
    assert "cg_mgr:release_graphs" in events
    assert "runner:fresh_pool" in events
    assert "runner:capture:7.0" in events
    if "torch" in sys.modules:
        assert len(compiler_resets) >= 1

    # Verify all Omni caches cleared & RNG reset (and poisoned reset_prefix_cache was NOT called!)
    assert pipeline.cache_backend.reset_calls >= 1
    assert pipeline.cache_backend.entries == {}
    assert pipeline.prompt_cache == {}
    assert pipeline.exact_projection_cache == {}
    assert pipeline.reference_kv_cache == {}
    assert dit.block0.exact_projection_cache == {}
    assert dit.block0.reference_kv_cache == {}
    assert dit.prompt_embeds_cache == {}
    assert dit.teacache_state == {}
    assert pipeline.text_encoder.prompt_embedding_cache == {}
    assert runner.rng_resets >= 1
    assert pipeline.generator.seeds[-1] == 42

    # Offload hooks & poisoned placeholder remain completely intact
    assert dit.block0._forward_pre_hooks is orig_pre_hooks
    assert dit.block0._forward_hooks is orig_post_hooks
    assert dit.block0._forward_pre_hooks[1] is orig_pre_fn
    assert dit.block0._forward_hooks[2] is orig_post_fn
    assert dit.block0._parameters["weight"] is orig_weight

    # Lazy teardown restores bindings and drops candidate graphs WITHOUT recapturing baseline
    events.clear()
    td_lazy = ext.kiln_teardown_lazy()
    assert td_lazy["baseline_graphs_valid"] is False
    assert dit.forward(2.0) == 2.0
    assert dit.block0.scale == 1.0
    assert dit_ref2va.block0.scale == 1.0
    assert pipeline.cache_backend.threshold == 0.12
    assert "runner:invalidate_denoise_graphs" in events
    assert not any(e.startswith("runner:capture:") for e in events)

    # Back-to-back candidate captures directly without extra baseline recapture
    cand2 = tmp_path / "cand2.py"
    cand2.write_text("def make_forward(model):\n    return lambda x: x * 4.0\n", encoding="utf-8")
    events.clear()
    ext.kiln_hot_reload(str(cand2))
    assert dit.forward(2.0) == 8.0
    assert events.count("runner:capture:8.0") == 1
    assert "runner:invalidate_denoise_graphs" not in events  # already released in lazy teardown

    # ensure_baseline restores baseline and recaptures baseline graphs once
    events.clear()
    ens = ext.kiln_ensure_baseline()
    assert ens["rebuilt"] is True
    assert ens["baseline_graphs_valid"] is True
    assert dit.forward(2.0) == 2.0
    assert "runner:capture:2.0" in events

    # Second ensure_baseline is a no-op
    events.clear()
    ens2 = ext.kiln_ensure_baseline()
    assert ens2["rebuilt"] is False
    assert events == []

    # Verify offload hooks & placeholder STILL completely untouched after full cycle
    assert dit.block0._forward_pre_hooks[1] is orig_pre_fn
    assert dit.block0._forward_hooks[2] is orig_post_fn
    assert dit.block0._parameters["weight"] is orig_weight


def test_omni_ext_stage_exempt_eager_skip_and_fail_closed_rollback(tmp_path: Path):
    # 1. Stage-exempt (`vae_decode`) skips DiT denoise graph rebuild
    ext, runner, pipeline, dit, _, events = _make_worker_fixture(with_offload=False, enforce_eager=False)
    vae_cand = tmp_path / "cand_vae.py"
    vae_cand.write_text(
        textwrap.dedent(
            """\
            from kiln.patches import kiln_patch, make_composite_forward

            @kiln_patch("fast_vae", phase="vae_decode", targets=["video_vae"])
            def patch_vae(model, omni_ctx):
                omni_ctx.video_vae.sub.scale = 2.5
                return None

            make_forward, restore = make_composite_forward(globals())
            """
        ),
        encoding="utf-8",
    )
    ext.kiln_hot_reload(str(vae_cand), stage="vae_decode")
    assert pipeline.video_vae.forward(2.0) == 5.0
    assert not any(e.startswith("runner:capture:") for e in events)
    assert ext.kiln_info()["last_skipped_graph_rebuild"] is True
    assert ext.kiln_info()["baseline_graphs_valid"] is True
    ext.kiln_teardown()
    assert pipeline.video_vae.forward(2.0) == 2.0

    # 2. enforce_eager=True skips graph recapture even for general candidates
    ext_eager, _, _, dit_e, _, ev_eager = _make_worker_fixture(enforce_eager=True)
    gen_cand = tmp_path / "cand_gen.py"
    gen_cand.write_text("def make_forward(model):\n    return lambda x: x + 10.0\n", encoding="utf-8")
    ext_eager.kiln_hot_reload(str(gen_cand))
    assert dit_e.forward(1.0) == 11.0
    assert not any(e.startswith("runner:capture:") for e in ev_eager)
    assert ext_eager.kiln_info()["enforce_eager"] is True
    assert ext_eager.kiln_info()["last_skipped_graph_rebuild"] is True
    ext_eager.kiln_teardown()
    assert dit_e.forward(1.0) == 1.0

    # 3. Candidate error rolls back cleanly without dirtying worker
    bad_cand = tmp_path / "cand_bad.py"
    bad_cand.write_text(
        textwrap.dedent(
            """\
            def make_forward(model):
                model.block0.scale = 99.0
                raise ValueError("broken candidate")
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="broken candidate"):
        ext.kiln_hot_reload(str(bad_cand))
    assert dit.block0.scale == 1.0
    assert ext._kiln_dirty is False

    # 4. Rollback failure marks worker dirty (fail-closed)
    dirty_cand = tmp_path / "cand_dirty_restore.py"
    dirty_cand.write_text(
        textwrap.dedent(
            """\
            def make_forward(model):
                model.block0.scale = 4.0
                return lambda x: x * 4.0
            def restore(model):
                raise RuntimeError("catastrophic restore error")
            """
        ),
        encoding="utf-8",
    )
    ext.kiln_hot_reload(str(dirty_cand))
    with pytest.raises(RuntimeError, match="rollback failed"):
        ext.kiln_teardown()
    assert ext._kiln_dirty is True
    assert dit.block0.scale == 1.0  # bindings were still restored inside inner finally!
    # Fail-closed on subsequent calls
    with pytest.raises(RuntimeError, match="restart the engine"):
        ext.kiln_hot_reload(str(gen_cand))
    with pytest.raises(RuntimeError, match="restart the engine"):
        ext.kiln_teardown_lazy()
    with pytest.raises(RuntimeError, match="restart the engine"):
        ext.kiln_ensure_baseline()


# --------------------------------------------------------------------------- 3. OmniHotReloadExt probe, snapshots, profiler RPC
def test_omni_ext_probe_snapshots_and_worker_profiler(tmp_path: Path, monkeypatch):
    # Bare runner without direct probe callable gracefully returns {"supported": False}
    bare_ext = OmniHotReloadExt()
    bare_ext.model_runner = SimpleNamespace(model=_FakeDiT())
    assert bare_ext.kiln_omni_probe(json.dumps({"prompt": "test"}), seed=42, steps=4) == {
        "supported": False
    }

    # Runner with probe_denoise returns JSON-serializable latents, controls, stage_ms
    ext, runner, pipeline, dit, _, _ = _make_worker_fixture(with_offload=True)
    lat_video = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 2, 2)
    lat_audio = np.linspace(-0.5, 0.5, 16, dtype=np.float32).reshape(1, 2, 8)
    runner.probe_denoise = lambda req, seed=42, steps=None: {
        "latents": {"video": lat_video, "audio": lat_audio},
        "stage_ms": {"text_encode": 42.0, "denoise": 310.5},
        "controls": {"task": req.get("task", "fl2va"), "seed": seed, "steps": steps or 8},
    }
    probe_out = ext.kiln_omni_probe(
        json.dumps({"task": "fl2va", "width": 768, "height": 512, "num_frames": 49, "fps": 24}),
        seed="77",
        steps="8",
    )
    # Must be strictly JSON-serializable across `/collective_rpc`
    roundtripped = json.loads(json.dumps(probe_out))
    assert roundtripped["supported"] is True
    assert roundtripped["controls"]["seed"] == 77
    assert roundtripped["controls"]["steps"] == 8
    assert roundtripped["stage_ms"]["denoise"] == pytest.approx(310.5)
    decoded_lats = decode_probe_value(roundtripped["latents"])
    assert np.allclose(decoded_lats["video"], lat_video)
    assert np.allclose(decoded_lats["audio"], lat_audio)

    # Snapshot capture across dit, text_encoder, video_vae, audio_vae on rank 0
    snap_dir = tmp_path / "omni_snaps"
    en = ext.kiln_enable_snapshot_capture(str(snap_dir))
    assert en["rank"] == 0
    assert en["m_buckets"] == list(DIFFUSION_SEQ_BUCKETS)
    attached_mods = {a["module"] for a in en["attached"]}
    assert any(m.startswith("dit.") for m in attached_mods)
    assert any(m.startswith("text_encoder.") for m in attached_mods)
    assert any(m.startswith("video_vae.") for m in attached_mods)
    assert any(m.startswith("audio_vae.") for m in attached_mods)

    # Trigger 3D & 5D forward passes matching DIFFUSION_SEQ_BUCKETS (256, 1024, 4096)
    dit.forward(np.ones((1, 256, 16), dtype=np.float32))
    pipeline.video_vae.forward(np.ones((1, 4, 4, 8, 8), dtype=np.float32))  # M = 4*8*8 = 256
    pipeline.audio_vae.forward(np.ones((1, 1024, 8), dtype=np.float32))
    manifest = ext.kiln_finish_snapshot_capture()
    assert (snap_dir / "manifest.json").is_file()
    assert len(manifest["snapshots"]) >= 2

    # Non-zero rank skips snapshot capture
    ext_r1 = OmniHotReloadExt()
    ext_r1.rank = 1
    ext_r1.model_runner = runner
    assert ext_r1.kiln_enable_snapshot_capture(str(snap_dir)) == {"rank": 1, "skipped": True}

    # Worker-side profiler RPC fallback exports Chrome trace JSON to trace_dir
    prof_dir = tmp_path / "worker_trace"
    fake_trace_payload = {
        "traceEvents": [
            {"cat": "kernel", "name": "dit_flash_attn_kernel", "ts": 0.0, "dur": 1200.0, "args": {"stream": 7}},
            {"cat": "kernel", "name": "vae_conv3d_kernel", "ts": 1300.0, "dur": 400.0, "args": {"stream": 7}},
        ]
    }

    class _FakeTorchProfiler:
        def __init__(self, activities=None, record_shapes=False):
            self.started = False
            self.stopped = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def export_chrome_trace(self, path: str):
            Path(path).write_text(json.dumps(fake_trace_payload), encoding="utf-8")

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_torch.profiler = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"),
        profile=_FakeTorchProfiler,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    st = ext.kiln_omni_profile_start(str(prof_dir))
    assert st["started"] is True
    sp = ext.kiln_omni_profile_stop()
    assert sp["stopped"] is True
    assert sp["trace_path"] and Path(sp["trace_path"]).is_file()
    assert Path(sp["trace_path"]).name.endswith(".trace.json")


# --------------------------------------------------------------------------- 4. VLLMOmniServerEngine launch, quiesce, measure, probe, factory
def test_vllm_omni_server_launch_spec_health_and_quiesce_drain(tmp_path: Path, monkeypatch):
    cfg = EngineConfig(
        kind="vllm_omni_server",
        model="MiniMaxAI/MiniMax-H3",
        max_model_len=8192,  # LLM-only field must NEVER leak into Omni CLI!
        extra_args={
            "task_type": "fl2va",
            "num_gpus": 4,
            "usp": 4,
            "text_encoder_tp_size": 4,
            "vae_patch_parallel_size": 4,
            "cfg_parallel_size": 1,
            "quantization": "fp8",
            "diffusion_attention_backend": "FLASH_ATTN",
            "trust_remote_code": True,
        },
        env={"CUSTOM_OMNI_FLAG": "1"},
    )
    tier = TierConfig(name="fast", port=8310, gpus=[0, 1, 2, 3], trace_kernels=True)
    eng = VLLMOmniServerEngine(cfg, tier)
    assert eng.is_diffusion is True

    with pytest.raises(NotImplementedError, match="diffusion_probe"):
        eng.greedy_outputs([[1, 2, 3]], 4)

    cmd, env, warnings = eng._build_launch_spec()
    assert warnings == []
    assert cmd[1:4] == ["serve", "MiniMaxAI/MiniMax-H3", "--omni"]
    assert "--max-model-len" not in cmd
    assert "--worker-extension-cls" in cmd
    assert cmd[cmd.index("--worker-extension-cls") + 1] == "kiln.engine.vllm_omni_ext.OmniHotReloadExt"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8310"
    assert "--usp" in cmd and cmd[cmd.index("--usp") + 1] == "4"
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert env["VLLM_SERVER_DEV_MODE"] == "1"
    assert env["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["CUSTOM_OMNI_FLAG"] == "1"

    # Reject unified_memory + DLO at launch spec build
    bad_cfg = EngineConfig(
        kind="vllm_omni_server",
        model="MiniMaxAI/MiniMax-H3",
        extra_args={"unified_memory": True, "enable_distributed_layerwise_offload": True},
    )
    with pytest.raises(ValueError, match="OOM killer"):
        VLLMOmniServerEngine(bad_cfg, TierConfig(name="gb10"))._build_launch_spec()

    # health_probe checks process alive + GET /health == 200
    assert eng.health_probe() is False
    eng.proc = SimpleNamespace(poll=lambda: None)
    eng.http = SimpleNamespace(
        get=lambda url, timeout=5: _FakeResponse(200 if url.endswith("/health") else 404)
    )
    assert eng.health_probe() is True
    eng.http = SimpleNamespace(get=lambda url, timeout=5: _FakeResponse(503))
    assert eng.health_probe() is False
    eng.proc = SimpleNamespace(poll=lambda: 1)
    assert eng.health_probe() is False

    # Quiesce / in-flight drain: hot_reload MUST wait until active media request completes
    order: list[str] = []
    req_entered = threading.Event()
    allow_req_finish = threading.Event()
    rpc_urls: list[str] = []

    class _QuiesceHTTP:
        def post(self, url: str, **kwargs):
            rpc_urls.append(url)
            if url.endswith("/reset_prefix_cache"):
                raise AssertionError("VLLMOmniServerEngine must NEVER call /reset_prefix_cache!")
            if url.endswith("/collective_rpc"):
                order.append(f"rpc:{kwargs['json']['method']}")
                return _FakeResponse(200, json_body={"results": [0.05]})
            raise AssertionError(f"Unexpected POST {url}")

    eng.proc = SimpleNamespace(poll=lambda: None)
    eng.http = _QuiesceHTTP()

    def _active_media_worker():
        with eng._track_inflight():
            order.append("req_start")
            req_entered.set()
            allow_req_finish.wait(timeout=5.0)
            order.append("req_end")

    t_req = threading.Thread(target=_active_media_worker)
    t_req.start()
    assert req_entered.wait(timeout=2.0)

    cand_file = tmp_path / "dummy_cand.py"
    cand_file.write_text("def make_forward(m): return None\n", encoding="utf-8")

    reload_done = threading.Event()

    def _run_reload():
        eng.hot_reload(str(cand_file))
        reload_done.set()

    t_rel = threading.Thread(target=_run_reload)
    t_rel.start()
    time.sleep(0.08)
    assert not reload_done.is_set()  # still waiting for active media request to drain!

    allow_req_finish.set()
    t_req.join(timeout=2.0)
    t_rel.join(timeout=2.0)
    assert reload_done.is_set()
    assert order == ["req_start", "req_end", "rpc:kiln_hot_reload"]
    assert not any("/reset_prefix_cache" in u for u in rpc_urls)

    # _drain_inflight raises TimeoutError if a request never finishes
    eng._inflight_count = 1
    try:
        with pytest.raises(TimeoutError, match="in-flight"):
            eng._drain_inflight(timeout_s=0.05)
    finally:
        eng._inflight_count = 0


def test_vllm_omni_server_measure_probe_trace_fallback_and_snapshots(tmp_path: Path, monkeypatch):
    cfg = EngineConfig(
        kind="vllm_omni_server",
        model="MiniMaxAI/MiniMax-H3",
        extra_args={"task_type": "fl2va"},
    )
    tier = TierConfig(
        name="fast",
        port=8320,
        workload_kind="diffusion",
        num_inference_steps_override=8,
        resolution_override=[512, 320],
        num_frames_override=24,
        skip_vae_decode=True,
        trace_kernels=True,
    )
    eng = VLLMOmniServerEngine(cfg, tier)
    eng.proc = SimpleNamespace(poll=lambda: None)
    eng._trace_dir = str(tmp_path / "traces")
    Path(eng._trace_dir).mkdir(parents=True, exist_ok=True)

    posted_endpoints: list[str] = []
    posted_payloads: list[dict[str, Any]] = []
    rpc_calls: list[tuple[str, list[Any]]] = []

    lat_vid = np.random.default_rng(7).standard_normal((1, 4, 2, 4, 4)).astype(np.float32)
    frames = _make_textured_video()
    audio = _make_audio()

    class _FakeOmniHTTP:
        def post(self, url: str, **kwargs):
            posted_endpoints.append(url)
            if url.endswith("/reset_prefix_cache"):
                raise AssertionError("Must NEVER call /reset_prefix_cache on vLLM-Omni!")
            if url.endswith("/start_profile"):
                # Simulate HTTP /start_profile unavailable -> triggers RPC fallback!
                return _FakeResponse(404)
            if url.endswith("/collective_rpc"):
                body = kwargs["json"]
                method = body["method"]
                args = body.get("args", [])
                rpc_calls.append((method, args))
                if method == "kiln_omni_profile_start":
                    return _FakeResponse(200, json_body={"results": [{"started": True}]})
                if method == "kiln_omni_profile_stop":
                    trace_file = Path(eng._trace_dir) / "omni_rpc_fallback.trace.json"
                    trace_file.write_text(
                        json.dumps(
                            {
                                "traceEvents": [
                                    {
                                        "cat": "kernel",
                                        "name": "minimax_dit_adaln_kernel",
                                        "ts": 0.0,
                                        "dur": 2500.0,
                                        "args": {"stream": 7},
                                    }
                                ]
                            }
                        ),
                        encoding="utf-8",
                    )
                    return _FakeResponse(200, json_body={"results": [{"stopped": True, "trace_path": str(trace_file)}]})
                if method == "kiln_omni_probe":
                    return _FakeResponse(
                        200,
                        json_body={
                            "results": [
                                {
                                    "supported": True,
                                    "latents": {"video": serialize_probe_value(lat_vid)},
                                    "controls": {"seed": 42, "steps": 8},
                                    "stage_ms": {"denoise": 1600.0},
                                }
                            ]
                        },
                    )
                if method == "kiln_enable_snapshot_capture":
                    return _FakeResponse(200, json_body={"results": [{"rank": 0, "attached": []}]})
                if method == "kiln_finish_snapshot_capture":
                    return _FakeResponse(200, json_body={"results": [{"snapshots": [{"id": "dit_block_M4096"}]}]})
                return _FakeResponse(200, json_body={"results": [{"secs": 0.01, "baseline_graphs_valid": True}]})

            # Media endpoints (multipart for video endpoints, JSON for image endpoint)
            if "files" in kwargs:
                payload: dict[str, Any] = {}
                for fname, fval in kwargs["files"]:
                    if isinstance(fval, tuple) and len(fval) == 2 and fval[0] is None:
                        payload[fname] = fval[1]
                if "extra_params" in payload:
                    payload["extra_params_parsed"] = json.loads(payload["extra_params"])
            else:
                payload = kwargs.get("json", {})
            posted_payloads.append(payload)
            if url.endswith("/v1/videos/sync"):
                return _FakeResponse(
                    200,
                    json_body={
                        "stage_ms": {"text_encode": 100.0, "denoise": 1600.0, "vae_decode": 0.0},
                        "num_steps": int(payload.get("num_inference_steps", 8)),
                        "video_frames": serialize_probe_value(frames),
                        "audio": serialize_probe_value(audio),
                        "media_contract": {
                            "width": int(payload["width"]),
                            "height": int(payload["height"]),
                            "fps": float(payload["fps"]),
                            "frames": int(payload["num_frames"]),
                            "audio_sample_rate": 24000,
                            "audio_channels": 1,
                        },
                    },
                )
            if url.endswith("/v1/images/generations"):
                return _FakeResponse(
                    200,
                    json_body={"stage_ms": {"denoise": 400.0}, "denoise_step_ms": 50.0},
                )
            raise AssertionError(f"Unexpected URL {url}")

    eng.http = _FakeOmniHTTP()

    # Deterministic latencies via monkeypatched `replay_media_request` wrapper preserving HTTP call
    from kiln.engine import vllm_omni_server as srv_mod

    orig_replay = srv_mod.replay_media_request
    lat_seq = iter([2.0, 2.2, 2.1, 2.0, 2.0, 2.0])

    def _timed_replay(*args, **kwargs):
        res = orig_replay(*args, **kwargs)
        if res["status_code"] == 200:
            res["latency_s"] = next(lat_seq, 2.0)
        return res

    monkeypatch.setattr(srv_mod, "replay_media_request", _timed_replay)

    reqs = [
        MediaRequest(
            task="fl2va",
            prompt="neon rain alley",
            width=768,
            height=512,
            num_frames=49,
            fps=24,
            num_inference_steps=20,
            seed=42,
        )
    ]
    m = eng.measure(reqs, repeats=3, trace=True)
    # Tier overrides honored in outgoing multipart payload
    sync_payloads = [
        p for p in posted_payloads if p.get("extra_params_parsed", {}).get("task") == "fl2va"
    ]
    assert sync_payloads
    assert int(sync_payloads[0]["num_inference_steps"]) == 8
    assert int(sync_payloads[0]["width"]) == 512 and int(sync_payloads[0]["height"]) == 320
    assert int(sync_payloads[0]["num_frames"]) == 24
    assert sync_payloads[0]["extra_params_parsed"]["skip_vae_decode"] is True
    assert sync_payloads[0]["extra_params_parsed"]["output_type"] == "latent"

    # Metrics: median of [2.0, 2.2, 2.1] == 2.1s; media_dur_s = 24 / 24 = 1.0s
    assert m.runs_latency_s == pytest.approx([2.0, 2.2, 2.1])
    assert m.e2e_latency_s == pytest.approx(2.1)
    assert m.denoise_step_ms == pytest.approx(200.0)  # 1600ms / 8 steps
    assert m.throughput_rps == pytest.approx(1.0 / 2.1, rel=1e-4)
    assert m.fps == pytest.approx(24.0 / 2.1, rel=1e-4)
    assert m.rtf == pytest.approx(2.1 / 1.0, rel=1e-4)
    assert m.stage_ms["text_encode"] == pytest.approx(100.0)
    assert m.stage_ms["denoise"] == pytest.approx(1600.0)
    assert "fl2va_512x320_24f" in m.extra["bucket_latencies"]
    assert m.extra["bucket_latencies"]["denoise_step_ms"] == pytest.approx(200.0)

    # Trace fallback used RPC `kiln_omni_profile_start` / `kiln_omni_profile_stop`
    rpc_names = [name for name, _ in rpc_calls]
    assert "kiln_omni_profile_start" in rpc_names
    assert "kiln_omni_profile_stop" in rpc_names
    assert m.kernel_report is not None and "minimax_dit_adaln_kernel" in m.kernel_report
    assert m.trace_analysis is not None

    # Image task routes to `/v1/images/generations`
    img_req = [MediaRequest(task="t2i", prompt="sunset", width=512, height=512, num_frames=1, fps=1)]
    m_img = eng.measure_more(img_req, repeats=1, trace=False)
    assert any(u.endswith("/v1/images/generations") for u in posted_endpoints)
    assert m_img.denoise_step_ms == pytest.approx(50.0)

    # diffusion_probe integrates RPC latents + HTTP frames/audio and passes evaluate_diffusion_correctness
    p_base = eng.diffusion_probe(reqs, seed=42, steps=8)
    p_cand = eng.diffusion_probe(reqs, seed=42, steps=8)
    assert "latents" in p_base and "video_frames" in p_base and "audio" in p_base
    corr = evaluate_diffusion_correctness(p_base, p_cand, CorrectnessConfig())
    assert corr.ok is True, corr.detail
    assert corr.latent_cosine == pytest.approx(1.0, abs=1e-5)
    assert corr.ssim == pytest.approx(1.0, abs=1e-4)

    # capture_snapshots RPC
    snap_res = eng.capture_snapshots(str(tmp_path / "snaps"), None)
    assert snap_res == {"snapshots": [{"id": "dit_block_M4096"}]}
    en_call = next(args for name, args in rpc_calls if name == "kiln_enable_snapshot_capture")
    assert json.loads(en_call[1]) == list(DIFFUSION_SEQ_BUCKETS)


def test_factory_make_engine_and_vllm_omni_offline_contract(tmp_path: Path):
    tier = TierConfig(name="fast", port=8399)

    e_srv = make_engine(EngineConfig(kind="vllm_omni_server", model="MiniMaxAI/MiniMax-H3"), tier)
    assert isinstance(e_srv, VLLMOmniServerEngine)
    assert e_srv.is_diffusion is True

    e_alias = make_engine(EngineConfig(kind="vllm_omni", model="MiniMaxAI/MiniMax-H3"), tier)
    assert isinstance(e_alias, VLLMOmniServerEngine)
    assert e_alias.is_diffusion is True

    e_off = make_engine(EngineConfig(kind="vllm_omni_offline", model="MiniMaxAI/MiniMax-H3"), tier)
    assert isinstance(e_off, VLLMOmniOfflineEngine)
    assert e_off.is_diffusion is True

    with pytest.raises(NotImplementedError, match="diffusion_probe"):
        e_off.greedy_outputs([[1, 2]], 4)

    # Mocked offline Omni driver exercises reload, lazy teardown, measure, and diffusion_probe
    rpc_log: list[str] = []
    lat = np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(1, 2, 8)

    class _FakeOfflineOmni:
        def collective_rpc(self, method, args=(), timeout=None):
            rpc_log.append(method)
            if method == "kiln_teardown_lazy":
                return [{"secs": 0.01, "baseline_graphs_valid": False}]
            if method == "kiln_ensure_baseline":
                return [{"secs": 0.02, "rebuilt": True, "baseline_graphs_valid": True}]
            if method == "kiln_omni_probe":
                return [
                    {
                        "supported": True,
                        "latents": {"video": serialize_probe_value(lat)},
                        "controls": {"seed": 42, "steps": 4},
                        "stage_ms": {"denoise": 400.0},
                    }
                ]
            return [0.01]

        def generate(self, payload):
            return {
                "latency_s": 1.5,
                "stage_ms": {"denoise": 1200.0},
                "denoise_step_ms": 150.0,
            }

        def close(self):
            rpc_log.append("close")

    e_off.omni = _FakeOfflineOmni()
    assert e_off.health_probe() is True
    cand = tmp_path / "off_cand.py"
    cand.write_text("def make_forward(m): return None\n", encoding="utf-8")
    e_off.hot_reload(str(cand))
    e_off.teardown_candidate_lazy()
    assert e_off.needs_baseline_rebuild() is True

    req = [MediaRequest(task="fl2va", width=768, height=512, num_frames=48, fps=24, num_inference_steps=8)]
    m = e_off.measure(req, repeats=2, trace=False)
    assert "kiln_ensure_baseline" in rpc_log
    assert m.e2e_latency_s == pytest.approx(1.5)
    assert m.denoise_step_ms == pytest.approx(150.0)
    assert m.rtf == pytest.approx(1.5 / 2.0)

    p1 = e_off.diffusion_probe(req, seed=42, steps=4)
    p2 = e_off.diffusion_probe(req, seed=42, steps=4)
    assert evaluate_diffusion_correctness(p1, p2, CorrectnessConfig()).ok is True

    e_off.shutdown()
    assert e_off.health_probe() is False
    assert "close" in rpc_log


def test_vllm_omni_server_concurrent_measure_http_profile_and_rpc_unsupported_probe(
    tmp_path: Path, monkeypatch
):
    cfg = EngineConfig(
        kind="vllm_omni_server",
        model="MiniMaxAI/MiniMax-H3",
        extra_args={"max_concurrency": 2, "task_type": "fl2va"},
    )
    tier = TierConfig(name="slow", port=8330, workload_kind="diffusion", trace_kernels=True)
    eng = VLLMOmniServerEngine(cfg, tier)
    eng.proc = SimpleNamespace(poll=lambda: None)
    eng._trace_dir = str(tmp_path / "http_traces")
    Path(eng._trace_dir).mkdir(parents=True, exist_ok=True)

    http_profile_events: list[str] = []
    lat_http = np.linspace(-0.5, 0.5, 32, dtype=np.float32).reshape(1, 2, 2, 2, 4)

    class _ConcurrentHTTP:
        def post(self, url: str, **kwargs):
            if url.endswith("/start_profile"):
                http_profile_events.append("start")
                return _FakeResponse(200)
            if url.endswith("/stop_profile"):
                http_profile_events.append("stop")
                tf = Path(eng._trace_dir) / "http_prof.trace.json"
                tf.write_text(
                    json.dumps(
                        {
                            "traceEvents": [
                                {
                                    "cat": "kernel",
                                    "name": "ulysses_alltoall_kernel",
                                    "ts": 0.0,
                                    "dur": 900.0,
                                    "args": {"stream": 9},
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                return _FakeResponse(200)
            if url.endswith("/collective_rpc"):
                method = kwargs["json"]["method"]
                if method == "kiln_omni_probe":
                    # Simulate bare worker returning supported=False -> HTTP latents still work!
                    return _FakeResponse(200, json_body={"results": [{"supported": False}]})
                return _FakeResponse(200, json_body={"results": [{}]})
            if url.endswith("/v1/videos/sync"):
                form_map = {
                    fname: fval[1]
                    for fname, fval in kwargs.get("files", ())
                    if isinstance(fval, tuple) and len(fval) == 2 and fval[0] is None
                }
                return _FakeResponse(
                    200,
                    json_body={
                        "stage_ms": {"denoise": 1000.0},
                        "num_steps": int(form_map.get("num_inference_steps", 10)),
                        "latents": {"video": serialize_probe_value(lat_http)},
                    },
                )
            raise AssertionError(f"Unexpected URL {url}")

    eng.http = _ConcurrentHTTP()

    from kiln.engine import vllm_omni_server as srv_mod

    orig_replay = srv_mod.replay_media_request

    def _bucket_timed_replay(*args, **kwargs):
        res = orig_replay(*args, **kwargs)
        req = args[2]
        res["latency_s"] = 1.0 if req.width == 512 else 3.0
        return res

    monkeypatch.setattr(srv_mod, "replay_media_request", _bucket_timed_replay)

    reqs = [
        MediaRequest(task="fl2va", width=512, height=320, num_frames=24, fps=24, num_inference_steps=10),
        MediaRequest(task="fl2va", width=768, height=512, num_frames=48, fps=24, num_inference_steps=10),
    ]
    m = eng.measure(reqs, repeats=2, trace=True)
    assert http_profile_events == ["start", "stop"]
    assert m.kernel_report is not None and "ulysses_alltoall_kernel" in m.kernel_report
    assert m.e2e_latency_s == pytest.approx(2.0)  # mean of (1.0, 3.0)
    assert m.extra["bucket_latencies"]["fl2va_512x320_24f"] == pytest.approx(1.0)
    assert m.extra["bucket_latencies"]["fl2va_768x512_48f"] == pytest.approx(3.0)
    # Concurrent batch wall = max(1.0, 3.0) = 3.0s for 2 reqs -> 2/3 rps
    assert m.throughput_rps == pytest.approx(2.0 / 3.0, rel=1e-3)

    # Probe succeeds using HTTP latents when RPC probe returns {"supported": False}
    p1 = eng.diffusion_probe(reqs, seed=42, steps=10)
    p2 = eng.diffusion_probe(reqs, seed=42, steps=10)
    assert "latents" in p1
    assert evaluate_diffusion_correctness(p1, p2, CorrectnessConfig()).ok is True

