"""Unit tests for Commit 4: SGLang Diffusion hot-reload hook, controller, and serving engine."""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import subprocess
import sys
import threading
import time
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from kiln.bench.correctness import evaluate_diffusion_correctness
from kiln.bench.traffic import MediaRequest
from kiln.config import CorrectnessConfig, EngineConfig, TierConfig
from kiln.engine import make_engine
from kiln.engine.sglang_diffusion_ext import (
    KILN_RPC_PREFIX,
    SGLangDiffusionHotReloadController,
    bootstrap_diffusion_env,
    decode_rpc,
    encode_rpc,
    install_sglang_diffusion_hooks,
    is_offload_or_dtensor,
    parse_rpc_message,
    patch_diffusion_frontend_cls,
    patch_diffusion_module,
    patch_diffusion_worker_cls,
    serialize_probe_value,
)
from kiln.engine.sglang_diffusion_server import (
    SGLangDiffusionOfflineEngine,
    SGLangDiffusionServerEngine,
    _sglang_diffusion_cli_args,
    check_ffmpeg_tools,
    validate_sglang_diffusion_args,
)
from kiln.micro.snapshots import DIFFUSION_SEQ_BUCKETS


# --------------------------------------------------------------------------- 1. CLI args & validation
def test_sglang_diffusion_cli_args_bool_list_and_stripping():
    argv = _sglang_diffusion_cli_args(
        {
            "model_path": "MiniMaxAI/MiniMax-H3",
            "model_variant": "fl2va",
            "pipeline": "MiniMaxH3Pipeline",
            "num_gpus": 4,
            "sp_degree": 4,
            "ulysses_degree": 4,
            "ring_degree": 1,
            "kv_gather_degree": 1,
            "tp_size": 1,
            "performance_mode": "speed",
            "quantization": "fp8",
            "dit_cpu_offload": False,
            "dit_layerwise_offload": True,
            "text_encoder_cpu_offload": False,
            "pin_cpu_memory": True,
            "use_fsdp_inference": False,
            "layerwise_offload_components": ["dit", "text_encoder", "vae"],
            "trust_remote_code": True,
            "disable_cuda_graph": False,
            "allow_unsafe_fsdp": True,
            "launch_command": "custom serve",
            "ignored_none": None,
        }
    )

    assert argv == [
        "--model-path", "MiniMaxAI/MiniMax-H3",
        "--model-variant", "fl2va",
        "--pipeline", "MiniMaxH3Pipeline",
        "--num-gpus", "4",
        "--sp-degree", "4",
        "--ulysses-degree", "4",
        "--ring-degree", "1",
        "--kv-gather-degree", "1",
        "--tp-size", "1",
        "--performance-mode", "speed",
        "--quantization", "fp8",
        "--dit-cpu-offload", "false",
        "--dit-layerwise-offload", "true",
        "--text-encoder-cpu-offload", "false",
        "--pin-cpu-memory", "true",
        "--use-fsdp-inference", "false",
        "--layerwise-offload-components", "dit", "text_encoder", "vae",
        "--trust-remote-code",
    ]
    assert "--allow-unsafe-fsdp" not in argv
    assert "--launch-command" not in argv
    assert "--disable-cuda-graph" not in argv


def test_validate_sglang_diffusion_parallelism_fsdp_and_ffmpeg(monkeypatch):
    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.shutil.which", lambda name: f"/usr/bin/{name}")
    assert check_ffmpeg_tools() == {"ffmpeg": "/usr/bin/ffmpeg", "ffprobe": "/usr/bin/ffprobe", "ok": True}

    # Valid SP / Ulysses / Ring combinations
    assert validate_sglang_diffusion_args(
        "MiniMaxAI/MiniMax-H3",
        {"num_gpus": 4, "sp_degree": 4, "ulysses_degree": 4, "ring_degree": 1, "use_fsdp_inference": False},
    ) == []
    assert validate_sglang_diffusion_args(
        "MiniMaxAI/MiniMax-H3",
        {"num_gpus": 8, "sp_degree": 8, "ulysses_degree": 4, "ring_degree": 2},
    ) == []
    assert validate_sglang_diffusion_args(
        "MiniMaxAI/MiniMax-H3",
        {"num_gpus": 4, "sp_degree": 4},
    ) == []
    assert validate_sglang_diffusion_args(
        "MiniMaxAI/MiniMax-H3",
        {"num_gpus": 4, "sp_degree": 4, "kv_gather_degree": 4},
    ) == []

    # Invalid sp_degree != ulysses_degree * ring_degree
    with pytest.raises(ValueError, match="sp_degree.*ulysses_degree.*ring_degree"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"sp_degree": 4, "ulysses_degree": 2, "ring_degree": 1},
        )
    with pytest.raises(ValueError, match="sp_degree.*ulysses_degree.*ring_degree"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"sp_degree": 4, "ulysses_degree": 4, "ring_degree": 2},
        )

    # Invalid combining kv_gather_degree > 1 with ulysses_degree > 1 or ring_degree > 1
    with pytest.raises(ValueError, match="kv_gather_degree"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"kv_gather_degree": 2, "ulysses_degree": 2},
        )
    with pytest.raises(ValueError, match="kv_gather_degree"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"kv_gather_degree": 2, "ring_degree": 2},
        )
    with pytest.raises(ValueError, match="sp_degree.*kv_gather_degree"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"sp_degree": 4, "kv_gather_degree": 2},
        )

    # MiniMax-H3 FSDP safety guard: blocked unless allow_unsafe_fsdp=True
    with pytest.raises(ValueError, match="silent corruption"):
        validate_sglang_diffusion_args(
            "MiniMaxAI/MiniMax-H3",
            {"use_fsdp_inference": True},
        )
    with pytest.raises(ValueError, match="silent corruption"):
        validate_sglang_diffusion_args(
            "local/checkpoint",
            {"pipeline": "MiniMaxH3Pipeline", "use_fsdp_inference": "true"},
        )

    # Explicit override allowed with warning (and stripped from CLI)
    override_args = {"model_path": "MiniMaxAI/MiniMax-H3", "use_fsdp_inference": True, "allow_unsafe_fsdp": True}
    warns = validate_sglang_diffusion_args("MiniMaxAI/MiniMax-H3", override_args)
    assert any("allow_unsafe_fsdp" in w for w in warns)
    cli = _sglang_diffusion_cli_args(override_args)
    assert "--use-fsdp-inference" in cli and "true" in cli
    assert "--allow-unsafe-fsdp" not in cli

    # Non-MiniMax-H3 models may use FSDP freely
    assert validate_sglang_diffusion_args("Wan-AI/Wan2.2", {"use_fsdp_inference": True}) == []

    # Missing ffmpeg/ffprobe emits non-fatal warning
    monkeypatch.setattr(
        "kiln.engine.sglang_diffusion_server.shutil.which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    ff = check_ffmpeg_tools()
    assert ff["ok"] is False and ff["ffmpeg"] == "/usr/bin/ffmpeg" and ff["ffprobe"] is None
    warns_ff = validate_sglang_diffusion_args("Wan-AI/Wan2.2", {})
    assert any("ffprobe" in w for w in warns_ff)


# --------------------------------------------------------------------------- 2. sitecustomize & import hook
def test_sglang_diffusion_sitecustomize_and_import_hooks(tmp_path: Path):
    pkg = tmp_path / "sglang" / "multimodal_gen" / "runtime" / "managers"
    pkg.mkdir(parents=True)
    for d in (
        tmp_path / "sglang",
        tmp_path / "sglang" / "multimodal_gen",
        tmp_path / "sglang" / "multimodal_gen" / "runtime",
        pkg,
    ):
        (d / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "scheduler.py").write_text(
        "class Scheduler:\n"
        "    def update_weights_from_disk(self, recv_req):\n"
        "        return ('orig_sched', recv_req.model_path)\n",
        encoding="utf-8",
    )
    (pkg / "gpu_worker.py").write_text(
        "class GPUWorker:\n"
        "    def update_weights(self, model_path):\n"
        "        return ('orig_gpu', model_path)\n",
        encoding="utf-8",
    )
    (tmp_path / "sglang" / "multimodal_gen" / "runtime" / "server_args.py").write_text(
        "class ServerArgs:\n"
        "    model_path = 'default'\n",
        encoding="utf-8",
    )
    (tmp_path / "sglang" / "multimodal_gen" / "runtime" / "custom_worker.py").write_text(
        "class CustomDiffusionWorker:\n"
        "    def update_weights_from_disk(self, recv_req):\n"
        "        return ('orig_custom', recv_req.model_path)\n",
        encoding="utf-8",
    )

    env = bootstrap_diffusion_env(dict(os.environ))
    assert env["KILN_SGLANG_DIFFUSION_HOOK"] == "1"
    assert env["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"
    env["PYTHONPATH"] = f"{env['PYTHONPATH']}{os.pathsep}{tmp_path}"

    probe_code = (
        "from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler; "
        "from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker; "
        "from sglang.multimodal_gen.runtime.server_args import ServerArgs; "
        "from sglang.multimodal_gen.runtime.custom_worker import CustomDiffusionWorker; "
        "print(getattr(Scheduler, '_kiln_diffusion_hooked', False), "
        "getattr(GPUWorker, '_kiln_diffusion_hooked', False), "
        "getattr(CustomDiffusionWorker, '_kiln_diffusion_hooked', False), "
        "ServerArgs.model_path)"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "True True True default"

    # With KILN_SGLANG_DIFFUSION_HOOK disabled, sitecustomize must be a no-op.
    env_off = dict(env)
    env_off["KILN_SGLANG_DIFFUSION_HOOK"] = "0"
    res_off = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env_off,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_off.stdout.strip() == "False False False default"


def test_diffusion_worker_and_frontend_rpc_interception():
    passthrough: list[str] = []

    class FakeDiT:
        def forward(self, x):
            return x + 1

    class FakeGPUWorker:
        def __init__(self):
            self.pipeline = SimpleNamespace(transformer=FakeDiT())

        def update_weights_from_disk(self, recv_req):
            passthrough.append(f"disk:{recv_req.model_path}")
            return SimpleNamespace(success=True, message="disk ok", num_paused_requests=0)

        def update_weights(self, model_path: str):
            passthrough.append(f"w:{model_path}")
            return SimpleNamespace(success=True, message="weights ok", num_paused_requests=0)

    patch_diffusion_worker_cls(FakeGPUWorker)
    # Idempotency check
    patch_diffusion_worker_cls(FakeGPUWorker)
    worker = FakeGPUWorker()

    # Non-RPC passes straight through
    out1 = worker.update_weights_from_disk(SimpleNamespace(model_path="/weights/h3"))
    out2 = worker.update_weights("/weights/h3_lora")
    assert out1.success and out1.message == "disk ok"
    assert out2.success and out2.message == "weights ok"
    assert passthrough == ["disk:/weights/h3", "w:/weights/h3_lora"]

    # Kiln RPC intercepts both update_weights_from_disk and update_weights
    info1 = worker.update_weights_from_disk(SimpleNamespace(model_path=encode_rpc("kiln_info")))
    assert info1.success is True
    parsed1 = parse_rpc_message(info1.message)
    assert parsed1["engine"] == "sglang_diffusion"
    assert parsed1["model_cls"] == "FakeDiT"

    info2 = worker.update_weights(encode_rpc("kiln_info"))
    assert info2.success is True
    assert parse_rpc_message(info2.message)["model_cls"] == "FakeDiT"

    # Frontend TokenizerManager preserves model_path & server_args.model_path across async RPC
    class FakeDiffusionTokenizerManager:
        def __init__(self):
            self.model_path = "/models/MiniMax-H3"
            self.server_args = SimpleNamespace(model_path="/models/MiniMax-H3")

        async def update_weights_from_disk(self, obj, request=None):
            self.model_path = obj.model_path
            self.server_args.model_path = obj.model_path
            return True, "forwarded"

    patch_diffusion_frontend_cls(FakeDiffusionTokenizerManager)
    tm = FakeDiffusionTokenizerManager()
    ok, msg = asyncio.run(tm.update_weights_from_disk(SimpleNamespace(model_path=encode_rpc("kiln_info"))))
    assert ok and msg == "forwarded"
    assert tm.model_path == "/models/MiniMax-H3"
    assert tm.server_args.model_path == "/models/MiniMax-H3"

    # Live module patcher via install_sglang_diffusion_hooks
    mod_name = "sglang.multimodal_gen.runtime.managers.test_live_worker"
    mod = types.ModuleType(mod_name)

    class LiveWorker:
        def update_weights_from_disk(self, recv_req):
            return recv_req

    LiveWorker.__module__ = mod_name
    mod.LiveWorker = LiveWorker
    sys.modules[mod_name] = mod
    try:
        assert patch_diffusion_module(mod) == 1
        assert getattr(LiveWorker, "_kiln_diffusion_hooked", False) is True
        install_sglang_diffusion_hooks()
    finally:
        sys.modules.pop(mod_name, None)


# --------------------------------------------------------------------------- 3. Controller: offload/DTensor, caches, rollback, snapshots
def _build_mock_composed_pipeline():
    events: list[str] = []

    class _ZeroStorage:
        def nbytes(self):
            return 0

    class _PoisonedEmpty1Placeholder:
        """Simulates `--dit-layerwise-offload` torch.empty((1,)) GPU stub."""

        shape = (1,)
        device = SimpleNamespace(type="cuda")
        is_meta = False
        _is_offloaded = True

        def numel(self):
            return 1

        def untyped_storage(self):
            return _ZeroStorage()

        @property
        def data(self):
            raise AssertionError("offload placeholder `.data` must NEVER be dereferenced!")

        def cpu(self):
            raise AssertionError("offload placeholder `.cpu()` must NEVER be called!")

    class FakeDTensor:
        """Simulates a PyTorch DTensor sharded across SP/TP ranks."""

        shape = (5376, 5376)

        def __init__(self):
            self._spec = ("Shard(0)",)
            self.device_mesh = "sp4_mesh"

        @property
        def placements(self):
            raise AssertionError("DTensor `.placements` must NEVER be mutated/dereferenced!")

        def to_local(self):
            raise AssertionError("DTensor `.to_local()` must NEVER be called!")

        def full_tensor(self):
            raise AssertionError("DTensor `.full_tensor()` must NEVER be called!")

        @property
        def data(self):
            raise AssertionError("DTensor `.data` must NEVER be dereferenced!")

    placeholder = _PoisonedEmpty1Placeholder()
    dtensor = FakeDTensor()
    pinned_cpu_buf = SimpleNamespace(_is_pinned_offload_buffer=True, tag="pinned_layer0")

    pre_hook = lambda mod, inp: None
    post_hook = lambda mod, inp, out: None

    class DiTBlock:
        def __init__(self):
            self._parameters = {"weight": placeholder, "sharded": dtensor}
            self._buffers = {}
            self._modules = {}
            self._forward_pre_hooks = OrderedDict({1: pre_hook})
            self._forward_hooks = OrderedDict({2: post_hook})
            self.weight = placeholder
            self.sharded_proj = dtensor
            self.use_fused_adaln = False
            self.subblock_cache = {"step0": [1, 2, 3]}

        def attn_kernel(self, x):
            return x + 1

        def forward(self, x):
            return self.attn_kernel(x)

    class MiniMaxH3DiT:
        def __init__(self):
            self.dit_block_0 = DiTBlock()
            self._modules = {"dit_block_0": self.dit_block_0}

        def named_modules(self):
            yield "", self
            yield "dit_block_0", self.dit_block_0

        def forward(self, x):
            return self.dit_block_0.forward(x)

    class TextEncoder:
        def named_modules(self):
            yield "", self

        def forward(self, x):
            return x

    class VideoVAE:
        def named_modules(self):
            yield "", self

        def forward(self, x):
            return x * 2

    class AudioVAE:
        def named_modules(self):
            yield "", self

        def forward(self, x):
            return x * 3

    class FakeCacheDiT:
        def __init__(self):
            self.threshold = 0.12
            self.cache = {"k": "stale"}

        def reset_cache(self):
            events.append("reset:cache_dit")
            self.cache.clear()

    class FakeTeaCache:
        def __init__(self):
            self.cnt = 5

        def reset_state(self):
            events.append("reset:teacache")
            self.cnt = 0

    class FakeSubBlock:
        def __init__(self):
            self.block_mask_cache = {"frame": 0}

        def clear_cache(self):
            events.append("reset:subblock")
            self.block_mask_cache.clear()

    class FakeOffloadManager:
        def __init__(self):
            self.pinned_buffers = {"layer_0": pinned_cpu_buf}

    class FakeGenerator:
        def __init__(self):
            self.seeds: list[int] = []

        def manual_seed(self, seed: int):
            self.seeds.append(seed)
            events.append(f"rng_seed:{seed}")

    class FakeNoiseScheduler:
        def __init__(self):
            self.timesteps = [1000, 500, 0]
            self.order = 2

        def step(self, x):
            return x

    class FakeDiffGraphRunner:
        def __init__(self, tag: str):
            self.tag = tag
            self.graphs = {1: object(), 2: object()}

        def destroy(self):
            events.append(f"destroy_graph:{self.tag}")

    class TextEncodingStage:
        def __init__(self, text_encoder):
            self.text_encoder = text_encoder
            self.prompt_cache = {"p0": [1, 2]}

    class DenoisingStage:
        def __init__(self, dit, fl2va_dit, sched, cache_dit, teacache, subblock):
            self.transformer = dit
            self.dit_variants = {"fl2va": fl2va_dit}
            self.scheduler = sched
            self.cache_dit = cache_dit
            self.teacache = teacache
            self.subblock = subblock
            self.denoise_cuda_graph_runner = FakeDiffGraphRunner("denoise_v1")
            # Intentionally place a sentinel LLM runner to assert diffusion controller NEVER touches it.
            self.decode_cuda_graph_runner = SimpleNamespace(graphs={"llm": object()})

        def capture_denoise_graphs(self):
            events.append("capture_denoise_graphs")
            self.denoise_cuda_graph_runner = FakeDiffGraphRunner("denoise_v2")

        def forward(self, x):
            return self.transformer.forward(x)

    class DecodingStage:
        def __init__(self, video_vae, audio_vae):
            self.video_vae = video_vae
            self.audio_vae = audio_vae

    dit = MiniMaxH3DiT()
    fl2va_dit = MiniMaxH3DiT()
    text_enc = TextEncoder()
    video_vae = VideoVAE()
    audio_vae = AudioVAE()
    noise_sched = FakeNoiseScheduler()
    cache_dit = FakeCacheDiT()
    teacache = FakeTeaCache()
    subblock = FakeSubBlock()
    offload_mgr = FakeOffloadManager()
    gen = FakeGenerator()

    text_stage = TextEncodingStage(text_enc)
    denoise_stage = DenoisingStage(dit, fl2va_dit, noise_sched, cache_dit, teacache, subblock)
    decode_stage = DecodingStage(video_vae, audio_vae)

    class ComposedPipelineBase:
        def __init__(self):
            self.stages = {
                "text_encoding_stage": text_stage,
                "denoising_stage": denoise_stage,
                "decoding_stage": decode_stage,
            }
            self.modules = {
                "transformer": dit,
                "text_encoder": text_enc,
                "video_vae": video_vae,
                "audio_vae": audio_vae,
                "scheduler": noise_sched,
            }
            self.offload_manager = offload_mgr
            self.generator = gen

        def reset_rng(self):
            events.append("pipeline:reset_rng")

        def kiln_probe(self, req_data, seed=42, steps=None):
            rng = np.random.default_rng(int(seed))
            scale = float(dit.forward(1))
            lat = (rng.standard_normal((1, 4, 4, 4)).astype(np.float32) * scale)
            return {
                "latents": {"video": lat},
                "stage_ms": {"denoise": 120.0},
                "controls": {"seed": int(seed), "steps": steps or 8},
            }

    pipeline = ComposedPipelineBase()
    server_args = SimpleNamespace(
        sp_degree=4,
        ulysses_degree=4,
        ring_degree=1,
        kv_gather_degree=1,
        tp_size=1,
        performance_mode="speed",
        dit_layerwise_offload=True,
        disable_cuda_graph=False,
        seed=42,
    )
    gpu_worker = SimpleNamespace(
        pipeline=pipeline,
        server_args=server_args,
        sp_rank=0,
        tp_rank=0,
        rank=0,
    )
    scheduler = SimpleNamespace(
        gpu_worker=gpu_worker,
        server_args=server_args,
        # Sentinel LLM flush_cache must NEVER be called by diffusion controller.
        flush_cache=lambda: events.append("FORBIDDEN_LLM_FLUSH_CACHE"),
    )
    return SimpleNamespace(
        scheduler=scheduler,
        gpu_worker=gpu_worker,
        pipeline=pipeline,
        dit=dit,
        fl2va_dit=fl2va_dit,
        denoise_stage=denoise_stage,
        text_stage=text_stage,
        cache_dit=cache_dit,
        teacache=teacache,
        subblock=subblock,
        offload_mgr=offload_mgr,
        placeholder=placeholder,
        dtensor=dtensor,
        pinned_cpu_buf=pinned_cpu_buf,
        pre_hook=pre_hook,
        post_hook=post_hook,
        events=events,
    )


def test_controller_offload_dtensor_safety_cache_reset_and_lifecycle(tmp_path: Path):
    env = _build_mock_composed_pipeline()
    assert is_offload_or_dtensor(env.placeholder) is True
    assert is_offload_or_dtensor(env.dtensor) is True
    assert is_offload_or_dtensor(env.pinned_cpu_buf) is True
    assert is_offload_or_dtensor(np.zeros((2, 2))) is False

    orig_pre = env.dit.dit_block_0._forward_pre_hooks
    orig_post = env.dit.dit_block_0._forward_hooks
    orig_llm_runner = env.denoise_stage.decode_cuda_graph_runner

    ctrl = SGLangDiffusionHotReloadController(env.scheduler)
    info = ctrl.kiln_info()
    assert info["engine"] == "sglang_diffusion"
    assert info["model_cls"] == "MiniMaxH3DiT"
    assert info["pipeline_cls"] == "ComposedPipelineBase"
    assert set(info["stages"]) == {"text_encoding", "denoising", "decoding"}
    assert "fl2va" in info["dit_variants"]
    assert info["has_offload"] is True
    assert info["has_cache_backend"] is True
    assert info["num_graphs"] == 2  # denoise_cuda_graph_runner only (not decode_cuda_graph_runner!)
    assert info["sp_degree"] == 4 and info["ulysses_degree"] == 4

    cand = tmp_path / "h3_cand.py"
    cand.write_text(
        "import types\n"
        "def make_forward(model, omni_ctx):\n"
        "    assert omni_ctx.engine == 'sglang_diffusion'\n"
        "    assert omni_ctx.dit is model\n"
        "    assert 'fl2va' in omni_ctx.dit_variants\n"
        "    model.dit_block_0.use_fused_adaln = True\n"
        "    model.dit_block_0.forward = types.MethodType(lambda self, x: x * 10, model.dit_block_0)\n"
        "    omni_ctx.dit_variants['fl2va'].dit_block_0.use_fused_adaln = True\n"
        "    omni_ctx.cache_backend.threshold = 0.35\n"
        "    return types.MethodType(lambda self, x: self.dit_block_0.forward(x) + 2, model)\n",
        encoding="utf-8",
    )

    secs = ctrl.kiln_hot_reload(str(cand))
    assert secs >= 0.0
    assert env.dit.forward(3) == 32
    assert env.dit.dit_block_0.use_fused_adaln is True
    assert env.fl2va_dit.dit_block_0.use_fused_adaln is True
    assert env.cache_dit.threshold == 0.35

    # Caches, RNG, and diffusion graphs were reset; LLM flush_cache & decode_cuda_graph_runner untouched!
    assert "reset:cache_dit" in env.events
    assert "reset:teacache" in env.events
    assert "reset:subblock" in env.events
    assert "pipeline:reset_rng" in env.events
    assert "destroy_graph:denoise_v1" in env.events
    assert "capture_denoise_graphs" in env.events
    assert "FORBIDDEN_LLM_FLUSH_CACHE" not in env.events
    assert env.denoise_stage.decode_cuda_graph_runner is orig_llm_runner
    assert env.text_stage.prompt_cache == {}
    assert env.dit.dit_block_0.subblock_cache == {}

    # Offload hooks, placeholders, DTensor, and pinned CPU buffers MUST remain completely untouched!
    assert env.dit.dit_block_0._forward_pre_hooks is orig_pre
    assert env.dit.dit_block_0._forward_hooks is orig_post
    assert env.dit.dit_block_0._forward_pre_hooks[1] is env.pre_hook
    assert env.dit.dit_block_0._forward_hooks[2] is env.post_hook
    assert env.dit.dit_block_0.weight is env.placeholder
    assert env.dit.dit_block_0.sharded_proj is env.dtensor
    assert env.offload_mgr.pinned_buffers["layer_0"] is env.pinned_cpu_buf

    # Lazy teardown restores bindings without recapturing baseline graphs yet
    lazy = ctrl.kiln_teardown_lazy()
    assert lazy["baseline_graphs_valid"] is False
    assert env.dit.forward(3) == 4
    assert env.dit.dit_block_0.use_fused_adaln is False
    assert env.fl2va_dit.dit_block_0.use_fused_adaln is False
    assert env.cache_dit.threshold == 0.12

    # Ensure baseline recaptures baseline graphs
    ensured = ctrl.kiln_ensure_baseline()
    assert ensured["rebuilt"] is True
    assert ensured["baseline_graphs_valid"] is True

    # Inline source hot-reload + full teardown
    src = "import types\ndef make_forward(model, omni_ctx):\n    return types.MethodType(lambda self, x: x + 50, model)\n"
    ctrl.kiln_hot_reload_source(src, label="inline_h3.py")
    assert env.dit.forward(5) == 55
    ctrl.kiln_teardown()
    assert env.dit.forward(5) == 6
    assert env.dit.dit_block_0._forward_pre_hooks[1] is env.pre_hook
    assert env.offload_mgr.pinned_buffers["layer_0"] is env.pinned_cpu_buf


@pytest.mark.parametrize("restore_fails", [False, True])
def test_controller_fail_closed_rollback(tmp_path: Path, restore_fails: bool):
    env = _build_mock_composed_pipeline()
    env.denoise_stage.denoise_cuda_graph_runner = None
    ctrl = SGLangDiffusionHotReloadController(env.scheduler)

    cand = tmp_path / "broken_h3.py"
    restore_body = 'raise ValueError("cannot restore")' if restore_fails else "model.dit_block_0.use_fused_adaln = False"
    cand.write_text(
        "def make_forward(model, omni_ctx):\n"
        "    model.dit_block_0.use_fused_adaln = True\n"
        "    model.forward = lambda x: x + 999\n"
        "    raise ValueError('bad candidate')\n"
        f"def restore(model, omni_ctx):\n    {restore_body}\n",
        encoding="utf-8",
    )

    if restore_fails:
        with pytest.raises(RuntimeError, match="rollback failed"):
            ctrl.kiln_hot_reload(str(cand))
        assert ctrl._kiln_dirty is True
        # Fail-closed: subsequent operations refuse until engine restart
        with pytest.raises(RuntimeError, match="restart the engine"):
            ctrl.kiln_teardown()
        with pytest.raises(RuntimeError, match="restart the engine"):
            ctrl.kiln_hot_reload(str(cand))
        # Even after failed custom restore, `.forward` and bindings were still rolled back
        assert env.dit.forward(3) == 4
        assert env.dit.dit_block_0.use_fused_adaln is False
    else:
        with pytest.raises(ValueError, match="bad candidate"):
            ctrl.kiln_hot_reload(str(cand))
        assert ctrl._kiln_dirty is False
        assert env.dit.forward(3) == 4
        assert env.dit.dit_block_0.use_fused_adaln is False
        ctrl.kiln_teardown()


def test_controller_snapshot_capture_and_omni_probe_and_profiler(tmp_path: Path, monkeypatch):
    env = _build_mock_composed_pipeline()
    ctrl = SGLangDiffusionHotReloadController(env.scheduler)

    # 1. Worker-side kiln_omni_probe (supported & deterministic)
    p1 = ctrl.kiln_omni_probe(json.dumps({"task": "fl2va", "width": 768, "height": 512}), seed=42, steps=8)
    p2 = ctrl.kiln_omni_probe(json.dumps({"task": "fl2va", "width": 768, "height": 512}), seed=42, steps=8)
    assert p1["supported"] is True
    assert p1["latents"]["video"]["npy_b64"] == p2["latents"]["video"]["npy_b64"]
    assert p1["controls"]["seed"] == 42 and p1["controls"]["steps"] == 8

    # Unsupported worker gracefully returns supported=False
    bare_ctrl = SGLangDiffusionHotReloadController(SimpleNamespace(pipeline=SimpleNamespace(transformer=env.dit)))
    p_unsup = bare_ctrl.kiln_omni_probe("{}", seed=7, steps=4)
    assert p_unsup["supported"] is False

    # 2. Rank-0 snapshot capture uses DIFFUSION_SEQ_BUCKETS + attach_components
    snap_dir = tmp_path / "snaps"
    en = ctrl.kiln_enable_snapshot_capture(str(snap_dir))
    assert en["rank"] == 0 and en["eager_guard"] is True
    assert tuple(en["m_buckets"]) == DIFFUSION_SEQ_BUCKETS
    assert len(en["attached"]) >= 1
    assert env.gpu_worker.server_args.disable_cuda_graph is True

    # Run a forward with M = 256 tokens -> hits DIFFUSION_SEQ_BUCKETS[0] == 256
    x = np.ones((1, 256, 8), dtype=np.float32)
    env.dit.forward(x)
    manifest = ctrl.kiln_finish_snapshot_capture()
    assert env.gpu_worker.server_args.disable_cuda_graph is False
    assert (snap_dir / "manifest.json").is_file()
    assert len(manifest["snapshots"]) >= 1
    assert manifest["snapshots"][0]["m_bucket"] == 256

    # Non-zero SP rank skips collector attachment while still installing uniform eager guard
    env.gpu_worker.sp_rank = 1
    en_r1 = ctrl.kiln_enable_snapshot_capture(str(snap_dir))
    assert en_r1["skipped"] is True and en_r1["eager_guard"] is True
    assert env.gpu_worker.server_args.disable_cuda_graph is True
    fin_r1 = ctrl.kiln_finish_snapshot_capture()
    assert fin_r1["skipped"] is True
    assert env.gpu_worker.server_args.disable_cuda_graph is False
    env.gpu_worker.sp_rank = 0

    # 3. Worker-side profiler fallback start/stop with mocked torch.profiler
    class FakeProf:
        def __init__(self, activities=None, record_shapes=False):
            self.activities = activities
            self.entered = False
            self.exited = False

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, exc_type, exc, tb):
            self.exited = True

        def export_chrome_trace(self, path: str):
            Path(path).write_text(
                json.dumps({"traceEvents": [{"cat": "kernel", "name": "dit_gemm", "dur": 1500.0}]}),
                encoding="utf-8",
            )

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    fake_profiler = types.ModuleType("torch.profiler")
    fake_profiler.ProfilerActivity = SimpleNamespace(CPU="cpu", CUDA="cuda")
    fake_profiler.profile = FakeProf
    fake_torch.profiler = fake_profiler
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", fake_profiler)

    trace_dir = tmp_path / "prof_traces"
    p_start = ctrl.kiln_omni_profile_start(str(trace_dir))
    assert p_start["ok"] is True
    p_stop = ctrl.kiln_omni_profile_stop()
    assert p_stop["ok"] is True
    assert p_stop["trace_path"] is not None
    assert Path(p_stop["trace_path"]).is_file()


# --------------------------------------------------------------------------- 4. Server Engine, Quiesce, Measure, Probe, Factory
def test_factory_make_engine_and_greedy_outputs_error():
    tier = TierConfig(name="diff_fast", workload_kind="diffusion")
    srv = make_engine(EngineConfig(kind="sglang_diffusion_server", model="MiniMaxAI/MiniMax-H3"), tier)
    assert isinstance(srv, SGLangDiffusionServerEngine)
    assert srv.is_diffusion is True
    with pytest.raises(
        NotImplementedError,
        match=r"SGLangDiffusionServerEngine is a diffusion engine; use diffusion_probe\(\)",
    ):
        srv.greedy_outputs([[1, 2, 3]], 4)
    srv.http.close()

    off1 = make_engine(EngineConfig(kind="sglang_diffusion_offline", model="MiniMaxAI/MiniMax-H3"), tier)
    off2 = make_engine(EngineConfig(kind="sglang_diffusion", model="MiniMaxAI/MiniMax-H3"), tier)
    assert isinstance(off1, SGLangDiffusionOfflineEngine)
    assert isinstance(off2, SGLangDiffusionOfflineEngine)
    assert off1.is_diffusion is True and off2.is_diffusion is True
    with pytest.raises(NotImplementedError, match="diffusion_probe"):
        off1.greedy_outputs([[1, 2]], 2)
    off1.http.close()
    off2.http.close()


def test_server_engine_start_launch_args_and_health_probe(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    launched: dict = {}

    class FakeProc:
        def __init__(self):
            self.pid = 424242
            self.returncode = None

        def poll(self):
            return self.returncode

    fake_proc = FakeProc()

    def fake_popen(cmd, env=None, stdout=None, stderr=None, start_new_session=False):
        launched["cmd"] = cmd
        launched["env"] = env
        return fake_proc

    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.subprocess.Popen", fake_popen)
    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.shutdown_process_group", lambda proc, timeout=120.0: None)

    health_state = {"code": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(health_state["code"])
        if request.url.path == "/update_weights_from_disk":
            body = json.loads(request.content.decode())
            rpc = decode_rpc(body["model_path"])
            assert rpc is not None and rpc["method"] == "kiln_info"
            return httpx.Response(
                200,
                json={"success": True, "message": json.dumps({"ok": True, "result": {"engine": "sglang_diffusion"}})},
            )
        return httpx.Response(404)

    cfg = EngineConfig(
        kind="sglang_diffusion_server",
        model="MiniMaxAI/MiniMax-H3",
        extra_args={
            "model_variant": "fl2va",
            "pipeline": "MiniMaxH3Pipeline",
            "num_gpus": 4,
            "sp_degree": 4,
            "ulysses_degree": 4,
            "ring_degree": 1,
            "dit_layerwise_offload": True,
            "dit_cpu_offload": False,
            "layerwise_offload_components": ["dit", "text_encoder", "vae"],
            "performance_mode": "speed",
            "quantization": "fp8",
        },
    )
    tier = TierConfig(name="h3_fast", port=31000, gpus=[0, 1, 2, 3], trace_kernels=True)
    eng = SGLangDiffusionServerEngine(cfg, tier)
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    eng.start()

    assert launched["cmd"][:2] == ["sglang", "serve"]
    assert "--dit-layerwise-offload" in launched["cmd"]
    idx = launched["cmd"].index("--dit-layerwise-offload")
    assert launched["cmd"][idx + 1] == "true"
    idx_cpu = launched["cmd"].index("--dit-cpu-offload")
    assert launched["cmd"][idx_cpu + 1] == "false"
    assert "--layerwise-offload-components" in launched["cmd"]
    assert launched["env"]["KILN_SGLANG_DIFFUSION_HOOK"] == "1"
    assert launched["env"]["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "0"
    assert launched["env"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"

    assert eng.is_alive() is True
    assert eng.health_probe() is True
    health_state["code"] = 503
    assert eng.health_probe() is False
    health_state["code"] = 200
    fake_proc.returncode = 1
    assert eng.health_probe() is False

    eng.shutdown()
    eng.http.close()

    # Fallback launch command when `sglang` binary is absent on PATH
    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.shutil.which", lambda name: None)
    eng_fb = SGLangDiffusionServerEngine(
        EngineConfig(kind="sglang_diffusion_server", model="Wan-AI/Wan2.2"),
        TierConfig(name="wan_fb", port=31001),
    )
    args_fb, _ = eng_fb._build_launch_args()
    cmd_fb = eng_fb._build_launch_cmd(args_fb)
    assert cmd_fb[:3] == [sys.executable, "-m", "sglang.launch_server"]
    eng_fb.http.close()

    # Refuses unsafe FSDP on MiniMax-H3 before launching subprocess
    spawned = []
    monkeypatch.setattr("kiln.engine.sglang_diffusion_server.subprocess.Popen", lambda *a, **kw: spawned.append(a))
    eng_bad = SGLangDiffusionServerEngine(
        EngineConfig(
            kind="sglang_diffusion_server",
            model="MiniMaxAI/MiniMax-H3",
            extra_args={"use_fsdp_inference": True},
        ),
        TierConfig(name="h3_bad", port=31002),
    )
    with pytest.raises(ValueError, match="silent corruption"):
        eng_bad.start()
    assert spawned == []
    eng_bad.http.close()


def test_server_engine_quiesce_drain_media_replay_measure_and_probe(tmp_path: Path):
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    seen_paths: list[str] = []
    seen_payloads: list[dict] = []
    seen_rpcs: list[dict] = []
    state = {"http_profile_ok": True, "rpc_probe_supported": True}

    rng = np.random.default_rng(123)
    ref_lat = rng.standard_normal((1, 4, 4, 4)).astype(np.float32)

    # Textured moving RGB video (T=6, H=24, W=24, C=3) for real evaluate_diffusion_correctness pass
    t_idx = np.arange(6, dtype=np.float32)[:, None, None]
    y_idx = np.arange(24, dtype=np.float32)[None, :, None]
    x_idx = np.arange(24, dtype=np.float32)[None, None, :]
    r_ch = 128.0 + 48.0 * np.sin(2.0 * np.pi * (x_idx - 2.0 * t_idx) / 8.0) + 25.0 * np.cos(2.0 * np.pi * y_idx / 10.0)
    g_ch = 124.0 + 42.0 * np.cos(2.0 * np.pi * (x_idx - 1.5 * t_idx) / 8.0) + 25.0 * np.sin(2.0 * np.pi * (y_idx + t_idx) / 10.0)
    b_ch = 132.0 + 38.0 * np.sin(2.0 * np.pi * (x_idx + y_idx - t_idx) / 8.0)
    ref_vid = np.clip(np.stack([r_ch, g_ch, b_ch], axis=-1), 0.0, 255.0).astype(np.float32)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert request.url.path != "/flush_cache", "Diffusion engine must NEVER call LLM /flush_cache"
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/update_weights_from_disk":
            body = json.loads(request.content.decode())
            rpc = decode_rpc(body["model_path"])
            assert rpc is not None
            seen_rpcs.append(rpc)
            m = rpc["method"]
            if m == "kiln_omni_probe":
                if state["rpc_probe_supported"]:
                    return httpx.Response(
                        200,
                        json={
                            "success": True,
                            "message": json.dumps(
                                {
                                    "ok": True,
                                    "result": {
                                        "supported": True,
                                        "latents": {"video": serialize_probe_value(ref_lat)},
                                        "controls": {"seed": rpc["args"][1], "steps": rpc["args"][2]},
                                        "stage_ms": {"denoise": 800.0},
                                    },
                                }
                            ),
                        },
                    )
                return httpx.Response(
                    200,
                    json={"success": True, "message": json.dumps({"ok": True, "result": {"supported": False}})},
                )
            if m == "kiln_omni_profile_start":
                p = trace_dir / "rpc_prof.trace.json.gz"
                with gzip.open(p, "wt", encoding="utf-8") as f:
                    json.dump({"traceEvents": [{"cat": "kernel", "name": "dit_subblock_attn", "dur": 3000.0}]}, f)
                return httpx.Response(200, json={"success": True, "message": json.dumps({"ok": True, "result": {"ok": True}})})
            if m == "kiln_omni_profile_stop":
                return httpx.Response(200, json={"success": True, "message": json.dumps({"ok": True, "result": {"ok": True}})})
            if m == "kiln_teardown_lazy":
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "message": json.dumps({"ok": True, "result": {"secs": 0.05, "baseline_graphs_valid": True}}),
                    },
                )
            if m == "kiln_finish_snapshot_capture":
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "message": json.dumps({"ok": True, "result": {"snapshots": [{"id": "dit_block_M256"}]}}),
                    },
                )
            return httpx.Response(200, json={"success": True, "message": json.dumps({"ok": True, "result": 0.15})})
        if request.url.path == "/start_profile":
            if not state["http_profile_ok"]:
                return httpx.Response(404)
            p = trace_dir / "http_prof.trace.json.gz"
            with gzip.open(p, "wt", encoding="utf-8") as f:
                json.dump({"traceEvents": [{"cat": "kernel", "name": "dit_adaln_fused", "dur": 2200.0}]}, f)
            return httpx.Response(200)
        if request.url.path == "/stop_profile":
            return httpx.Response(200)
        if request.url.path == "/v1/videos":
            payload = json.loads(request.content.decode())
            seen_payloads.append(payload)
            time.sleep(0.01)
            return httpx.Response(
                200,
                json={
                    "stage_ms": {"text_encode": 60.0, "denoise": 800.0, "vae_decode": 200.0},
                    "num_steps": payload.get("num_inference_steps", 8),
                    "latents": {"video": serialize_probe_value(ref_lat)},
                    "video_frames": serialize_probe_value(ref_vid),
                },
            )
        return httpx.Response(404)

    cfg = EngineConfig(kind="sglang_diffusion_server", model="MiniMaxAI/MiniMax-H3")
    tier = TierConfig(
        name="h3_fast",
        workload_kind="diffusion",
        num_inference_steps_override=8,
        resolution_override=[768, 512],
        num_frames_override=24,
        skip_vae_decode=False,
        trace_kernels=True,
    )
    eng = SGLangDiffusionServerEngine(cfg, tier)
    eng.http = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    eng._trace_dir = str(trace_dir)
    eng.proc = SimpleNamespace(poll=lambda: None)

    reqs = [MediaRequest(task="fl2va", prompt="neon rain in Tokyo", width=1280, height=768, num_frames=49, fps=24, num_inference_steps=20)]

    # Measure with HTTP /start_profile
    res = eng.measure(reqs, repeats=2, trace=True)
    assert res.e2e_latency_s > 0
    assert len(res.runs_latency_s) == 2
    assert res.denoise_step_ms == pytest.approx(100.0)  # 800ms / 8 steps
    assert res.throughput_rps > 0
    assert res.fps == pytest.approx(24.0 / res.e2e_latency_s, rel=1e-3)
    # Resolved media duration = 24 frames / 24 fps = 1.0s -> rtf == e2e_latency_s / 1.0
    assert res.rtf == pytest.approx(res.e2e_latency_s / 1.0, rel=1e-3)
    assert res.stage_ms["text_encode"] == pytest.approx(60.0)
    assert res.stage_ms["denoise"] == pytest.approx(800.0)
    assert "fl2va_768x512_24f" in res.extra["bucket_latencies"]
    assert res.extra["bucket_latencies"]["denoise_step_ms"] == pytest.approx(100.0)
    assert res.kernel_report is not None and "dit_adaln_fused" in res.kernel_report

    # Tier overrides were honored in HTTP payload
    assert seen_payloads[0]["width"] == 768 and seen_payloads[0]["height"] == 512
    assert seen_payloads[0]["num_frames"] == 24 and seen_payloads[0]["num_inference_steps"] == 8

    # Measure_more with HTTP /start_profile returning 404 -> falls back cleanly to worker RPC profiler!
    for f in trace_dir.glob("*.trace.json*"):
        f.unlink()
    state["http_profile_ok"] = False
    res_more = eng.measure_more(reqs, repeats=1, trace=True)
    assert res_more.kernel_report is not None and "dit_subblock_attn" in res_more.kernel_report
    assert any(r["method"] == "kiln_omni_profile_start" for r in seen_rpcs)
    assert any(r["method"] == "kiln_omni_profile_stop" for r in seen_rpcs)

    # Diffusion probe (RPC + HTTP) integrates seamlessly with evaluate_diffusion_correctness
    p_base = eng.diffusion_probe(reqs, seed=42, steps=8)
    state["rpc_probe_supported"] = False
    p_http = eng.diffusion_probe(reqs, seed=42, steps=8)
    corr = evaluate_diffusion_correctness(p_base, p_http, CorrectnessConfig())
    assert corr.ok is True
    assert corr.latent_cosine == pytest.approx(1.0, abs=1e-6)
    assert corr.ssim == pytest.approx(1.0, abs=1e-5)

    # Snapshot capture via RPC + single probe replay
    snap_manifest = eng.capture_snapshots(str(tmp_path / "snaps"), m_buckets=[256, 1024])
    assert snap_manifest == {"snapshots": [{"id": "dit_block_M256"}]}

    # Hot reload + lazy teardown (never calls /flush_cache)
    cand = tmp_path / "cand.py"
    cand.write_text("pass\n", encoding="utf-8")
    eng.hot_reload(str(cand))
    assert seen_rpcs[-1]["method"] == "kiln_hot_reload"
    eng.teardown_candidate_lazy()
    assert seen_rpcs[-1]["method"] == "kiln_teardown_lazy"
    assert "/flush_cache" not in seen_paths
    eng.http.close()


def test_server_engine_quiesce_waits_for_inflight_video_requests(tmp_path: Path):
    order: list[str] = []
    req_started = threading.Event()
    release_req = threading.Event()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/videos":
            order.append("video_start")
            req_started.set()
            assert release_req.wait(timeout=5.0)
            order.append("video_end")
            return httpx.Response(200, json={"stage_ms": {"denoise": 100.0}, "num_steps": 4})
        if request.url.path == "/update_weights_from_disk":
            body = json.loads(request.content.decode())
            rpc = decode_rpc(body["model_path"])
            assert rpc is not None
            order.append(f"rpc:{rpc['method']}")
            return httpx.Response(200, json={"success": True, "message": json.dumps({"ok": True, "result": 0.05})})
        return httpx.Response(404)

    eng = SGLangDiffusionServerEngine(
        EngineConfig(kind="sglang_diffusion_server", model="MiniMaxAI/MiniMax-H3"),
        TierConfig(name="h3", workload_kind="diffusion"),
    )
    eng.http = httpx.Client(transport=httpx.MockTransport(slow_handler), trust_env=False)

    cand = tmp_path / "c.py"
    cand.write_text("pass\n", encoding="utf-8")
    req = MediaRequest(task="fl2va", prompt="quiesce test", num_inference_steps=4)

    t_req = threading.Thread(target=lambda: eng._replay_one(req))
    t_req.start()
    assert req_started.wait(timeout=5.0)

    reload_done = threading.Event()

    def _do_reload():
        eng.hot_reload(str(cand))
        reload_done.set()

    t_reload = threading.Thread(target=_do_reload)
    t_reload.start()

    # Give reload thread a moment to enter _quiesce_for_control and block on active request.
    time.sleep(0.08)
    assert not reload_done.is_set()
    assert "rpc:kiln_hot_reload" not in order

    # Release in-flight `/v1/videos` request -> reload now proceeds strictly after video_end!
    release_req.set()
    t_req.join(timeout=5.0)
    t_reload.join(timeout=5.0)
    assert reload_done.is_set()
    assert order == ["video_start", "video_end", "rpc:kiln_hot_reload"]
    eng.http.close()
