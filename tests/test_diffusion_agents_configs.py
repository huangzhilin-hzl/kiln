"""Tests for Diffusion/Omni agent prompts, launcher routing, refs indexing, configs, baseline candidate, and smoke scripts."""
from __future__ import annotations

import importlib
import runpy
import sys
import tomllib
import types
from pathlib import Path

import pytest

from kiln.config import AgentSlotConfig, RunConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- Config validation
def test_diffusion_and_mock_configs_validate_and_flag_diffusion_runs():
    mock_llm = RunConfig.load(REPO_ROOT / "configs/mock.yaml")
    assert mock_llm.is_diffusion_run() is False

    mock_diff = RunConfig.load(REPO_ROOT / "configs/mock_diffusion.yaml")
    assert mock_diff.is_diffusion_run() is True
    assert mock_diff.engine.kind == "mock"
    assert mock_diff.traffic_file == "traffic/sample_diffusion.jsonl"
    md_tiers = {t.name: t for t in mock_diff.tiers}
    assert md_tiers["fast"].workload_kind == "diffusion"
    assert md_tiers["fast"].metric == "e2e_latency_s"
    assert md_tiers["fast"].num_inference_steps_override == 4
    assert md_tiers["fast"].skip_vae_decode is True
    assert md_tiers["slow"].workload_kind == "diffusion"
    assert md_tiers["slow"].metric == "e2e_latency_s"
    assert md_tiers["slow"].final_cold_retest is True

    omni = RunConfig.load(REPO_ROOT / "configs/minimax_h3_vllm_omni.yaml")
    assert omni.is_diffusion_run() is True
    assert omni.engine.kind == "vllm_omni_server"
    assert omni.engine.model == "MiniMaxAI/MiniMax-H3"
    assert omni.engine.env.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn"
    for k, expected in (
        ("task_type", "fl2va"),
        ("num_gpus", 4),
        ("usp", 4),
        ("text_encoder_tp_size", 4),
        ("vae_patch_parallel_size", 4),
        ("cfg_parallel_size", 1),
        ("diffusion_attention_backend", "FLASH_ATTN"),
        ("quantization", "fp8"),
        ("trust_remote_code", True),
    ):
        assert omni.engine.extra_args.get(k) == expected, f"vllm_omni extra_args[{k!r}] mismatch"
    omni_tiers = {t.name: t for t in omni.tiers}
    assert omni_tiers["fast"].num_inference_steps_override == 8
    assert omni_tiers["slow"].num_inference_steps_override is None
    assert omni_tiers["slow"].final_cold_retest is True

    sg = RunConfig.load(REPO_ROOT / "configs/minimax_h3_sglang_diffusion.yaml")
    assert sg.is_diffusion_run() is True
    assert sg.engine.kind == "sglang_diffusion_server"
    assert sg.engine.model == "MiniMaxAI/MiniMax-H3"
    for k, expected in (
        ("model_variant", "fl2va"),
        ("pipeline", "MiniMaxH3Pipeline"),
        ("num_gpus", 4),
        ("sp_degree", 4),
        ("ulysses_degree", 4),
        ("ring_degree", 1),
        ("performance_mode", "speed"),
        ("quantization", "fp8"),
    ):
        assert sg.engine.extra_args.get(k) == expected, f"sglang_diffusion extra_args[{k!r}] mismatch"
    assert sg.engine.extra_args["sp_degree"] == (
        sg.engine.extra_args["ulysses_degree"] * sg.engine.extra_args["ring_degree"]
    )
    assert not sg.engine.extra_args.get("use_fsdp_inference", False)
    sg_tiers = {t.name: t for t in sg.tiers}
    assert sg_tiers["fast"].num_inference_steps_override == 8
    assert sg_tiers["slow"].num_inference_steps_override is None
    assert sg_tiers["slow"].final_cold_retest is True


def test_minimax_h3_vllm_omni_hardware_configs_build_upstream_launch_specs():
    import json
    from kiln.engine.vllm_omni_server import VLLMOmniServerEngine

    # 1. B300 BF16 no-offload USP4 + TRTLLM_ATTN + regional compile + 2 GiB AdaLN cache
    b300 = RunConfig.load(REPO_ROOT / "configs/minimax_h3_b300_vllm_omni.yaml")
    assert b300.is_diffusion_run() is True
    assert b300.hw_profile == "profiles/b300_hw_profile.json"
    b300_fast = next(t for t in b300.tiers if t.name == "fast")
    cmd, env, warnings = VLLMOmniServerEngine(b300.engine, b300_fast)._build_launch_spec()
    assert warnings == []
    assert "--omni" in cmd
    assert "--max-model-len" not in cmd
    assert "--enforce-eager" not in cmd
    assert "--quantization" not in cmd
    for pair in (
        ("--task-type", "fl2va"),
        ("--num-gpus", "4"),
        ("--usp", "4"),
        ("--ring", "1"),
        ("--text-encoder-tp-size", "4"),
        ("--vae-patch-parallel-size", "4"),
        ("--vae-parallel-mode", "tile"),
        ("--cfg-parallel-size", "1"),
        ("--diffusion-attention-backend", "TRTLLM_ATTN"),
    ):
        idx = cmd.index(pair[0])
        assert cmd[idx + 1] == pair[1]
    assert "--vae-use-tiling" in cmd
    assert "--enable-diffusion-pipeline-profiler" in cmd
    cache_cfg = json.loads(cmd[cmd.index("--cache-config") + 1])
    assert cache_cfg["minimax_h3_adaln_cache"] is True
    assert "minimax_h3_adaln_cache_mb" not in cache_cfg
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert env["VLLM_OMNI_VIDEO_SYNC_TIMEOUT"] == "1800"

    # 2. H20-3e SM90 FP8 no-offload USP4 + FLASH_ATTN
    h20 = RunConfig.load(REPO_ROOT / "configs/minimax_h3_h20_3e_vllm_omni.yaml")
    assert h20.is_diffusion_run() is True
    assert h20.hw_profile == "profiles/h20_3e_hw_profile.json"
    h20_fast = next(t for t in h20.tiers if t.name == "fast")
    h20_cmd, h20_env, h20_warnings = VLLMOmniServerEngine(h20.engine, h20_fast)._build_launch_spec()
    assert h20_warnings == []
    assert h20_cmd[h20_cmd.index("--quantization") + 1] == "fp8"
    assert h20_cmd[h20_cmd.index("--diffusion-attention-backend") + 1] == "FLASH_ATTN"
    assert h20_cmd[h20_cmd.index("--vae-parallel-mode") + 1] == "tile"
    assert "--vae-use-tiling" in h20_cmd
    assert "--enable-diffusion-pipeline-profiler" in h20_cmd
    h20_cache_cfg = json.loads(h20_cmd[h20_cmd.index("--cache-config") + 1])
    assert h20_cache_cfg["minimax_h3_adaln_cache"] is True
    assert "minimax_h3_adaln_cache_mb" not in h20_cache_cfg
    assert h20_env["VLLM_OMNI_VIDEO_SYNC_TIMEOUT"] == "3600"

    # 3. 2-GPU 80GB TP2 + text_encoder layerwise offload (shared engine)
    two_gpu = RunConfig.load(REPO_ROOT / "configs/minimax_h3_2gpu_vllm_omni.yaml")
    assert two_gpu.is_diffusion_run() is True
    two_tiers = {t.name: t for t in two_gpu.tiers}
    assert two_tiers["fast"].share_engine == "slow"
    two_cmd, two_env, two_warnings = VLLMOmniServerEngine(two_gpu.engine, two_tiers["slow"])._build_launch_spec()
    assert two_warnings == []
    assert two_cmd[two_cmd.index("--tensor-parallel-size") + 1] == "2"
    assert two_cmd[two_cmd.index("--num-gpus") + 1] == "2"
    assert two_cmd[two_cmd.index("--usp") + 1] == "1"
    assert two_cmd[two_cmd.index("--text-encoder-tp-size") + 1] == "2"
    assert two_cmd[two_cmd.index("--vae-patch-parallel-size") + 1] == "2"
    offload_cfg = json.loads(two_cmd[two_cmd.index("--diffusion-offload-config") + 1])
    assert offload_cfg == {"mode": "layer", "components": ["text_encoder"]}
    assert two_env["VLLM_OMNI_DLO_DP_WAVE_TIMEOUT"] == "3600"


# --------------------------------------------------------------------------- Prompt & launcher routing
def test_diffusion_prompt_and_roles_cover_contract_guardrails_and_menu():
    from kiln.agents.launcher import DIFFUSION_ROLE_PROMPTS, PROMPT, PROMPT_DIFFUSION, ROLE_PROMPTS

    assert PROMPT.is_file()
    assert PROMPT_DIFFUSION.is_file()
    text = PROMPT_DIFFUSION.read_text(encoding="utf-8")

    # Verify formatting succeeds cleanly with no stray unescaped braces.
    rendered = text.format(
        agent="agent_1",
        n=4,
        model="MiniMaxAI/MiniMax-H3",
        engine="vllm_omni_server",
    )
    assert "agent_1" in rendered
    assert "MiniMaxAI/MiniMax-H3" in rendered
    assert "vllm_omni_server" in rendered

    for needle in (
        "make_forward(model, omni_ctx=None)",
        "restore(model, omni_ctx=None)",
        "KILN_ALLOW_LOSSY = True",
        "cache_policy",
        "offload_policy",
        "Ulysses",
        "Ring SP",
        "placeholder",
        "--use-fsdp-inference true",
        "PSNR is diagnostic",
        "AdaLN",
        "3D RoPE",
        "FP32",
        "SubBlock",
        "RainFusion",
        "Cache-DiT",
        "TaylorSeer",
        "H2D prefetch",
        "Conv3D",
        "kiln micro",
    ):
        assert needle in text, f"Missing {needle!r} in prompt_diffusion.md"

    assert set(DIFFUSION_ROLE_PROMPTS.keys()) == {"explorer", "auditor", "integrator", "synthesizer"}
    assert set(ROLE_PROMPTS.keys()) == {"explorer", "auditor", "integrator", "synthesizer"}
    assert "AdaLN" in DIFFUSION_ROLE_PROMPTS["explorer"]
    assert "--use-fsdp-inference true" in DIFFUSION_ROLE_PROMPTS["auditor"]
    assert "kiln certify" in DIFFUSION_ROLE_PROMPTS["auditor"]
    assert "kiln merge" in DIFFUSION_ROLE_PROMPTS["integrator"]
    assert "KILN_ALLOW_LOSSY" in DIFFUSION_ROLE_PROMPTS["synthesizer"]


def test_launcher_selects_diffusion_vs_llm_prompts_and_roles(tmp_path: Path, monkeypatch):
    from kiln.agents import launcher

    # Mirror minimal repo layout with both baseline templates.
    repo = tmp_path / "repo"
    (repo / "candidates").mkdir(parents=True)
    (repo / "candidates" / "baseline_forward.py").write_text(
        (REPO_ROOT / "candidates/baseline_forward.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (repo / "candidates" / "baseline_diffusion_forward.py").write_text(
        (REPO_ROOT / "candidates/baseline_diffusion_forward.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(launcher, "REPO", repo)
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)

    class _DoneProc:
        pid = 12345

        def poll(self):
            return 0

    spawned: list[tuple[Path, str]] = []

    def fake_spawn(cmd, ws, env, prompt_text):
        spawned.append((ws, prompt_text))
        log = open(ws / "agent.log", "ab")
        return _DoneProc(), log

    monkeypatch.setattr(launcher, "_spawn_agent", fake_spawn)

    # 1. Diffusion run selects prompt_diffusion.md + DIFFUSION_ROLE_PROMPTS + baseline_diffusion_forward.py
    diff_run = RunConfig.load(REPO_ROOT / "configs/minimax_h3_vllm_omni.yaml")
    diff_run.workdir = str(tmp_path / "runs")
    diff_run.hw_profile = None
    diff_run.agents.respawn_on_exit = False
    diff_run.agents.num_agents = 4
    diff_run.agents.slots = [
        AgentSlotConfig(provider="claude", role="explorer"),
        AgentSlotConfig(provider="claude", role="auditor"),
        AgentSlotConfig(provider="claude", role="integrator"),
        AgentSlotConfig(provider="claude", role="synthesizer"),
    ]
    diff_run = RunConfig.model_validate(diff_run.model_dump())

    prompt_path, role_map = launcher.select_prompt_and_roles(diff_run)
    assert prompt_path == launcher.PROMPT_DIFFUSION
    assert role_map is launcher.DIFFUSION_ROLE_PROMPTS

    launcher.launch(diff_run)
    for idx, role in enumerate(("explorer", "auditor", "integrator", "synthesizer"), start=1):
        ws = tmp_path / "runs" / diff_run.name / "agents" / f"agent_{idx}"
        prompt_md = (ws / "PROMPT.md").read_text(encoding="utf-8")
        assert "make_forward(model, omni_ctx=None)" in prompt_md
        assert launcher.DIFFUSION_ROLE_PROMPTS[role] in prompt_md
        assert launcher.ROLE_PROMPTS[role] not in prompt_md
        fwd_src = (ws / "forward.py").read_text(encoding="utf-8")
        assert "def make_forward(model, omni_ctx=None):" in fwd_src

    # 2. LLM run keeps prompt.md + ROLE_PROMPTS + baseline_forward.py unchanged
    llm_run = RunConfig.load(REPO_ROOT / "configs/mock.yaml")
    llm_run.workdir = str(tmp_path / "runs")
    llm_run.agents.respawn_on_exit = False
    llm_run.agents.slots = [
        AgentSlotConfig(provider="claude", role="explorer"),
        AgentSlotConfig(provider="claude", role="auditor"),
    ]
    llm_run = RunConfig.model_validate(llm_run.model_dump())

    llm_prompt_path, llm_role_map = launcher.select_prompt_and_roles(llm_run)
    assert llm_prompt_path == launcher.PROMPT
    assert llm_role_map is launcher.ROLE_PROMPTS

    launcher.launch(llm_run)
    for idx, role in enumerate(("explorer", "auditor"), start=1):
        ws = tmp_path / "runs" / llm_run.name / "agents" / f"agent_{idx}"
        prompt_md = (ws / "PROMPT.md").read_text(encoding="utf-8")
        assert "make_forward(model) -> callable" in prompt_md
        assert "make_forward(model, omni_ctx=None)" not in prompt_md
        assert launcher.ROLE_PROMPTS[role] in prompt_md
        assert launcher.DIFFUSION_ROLE_PROMPTS[role] not in prompt_md
        fwd_src = (ws / "forward.py").read_text(encoding="utf-8")
        assert "def make_forward(model):" in fwd_src


# --------------------------------------------------------------------------- refs_index for vllm_omni & sglang.multimodal_gen
def test_refs_index_indexes_vllm_omni_and_sglang_multimodal_gen_alongside_llm(tmp_path: Path):
    from kiln.agents.refs_index import build_refs_index

    refs = tmp_path / "refs"
    # Populate all four engine source trees side by side
    vllm_dir = refs / "vllm" / "models" / "minimax_h3"
    sg_llm_dir = refs / "sglang" / "srt" / "models"
    omni_pkg = refs / "vllm_omni" / "diffusion" / "models" / "minimax_h3"
    omni_attn = refs / "vllm_omni" / "diffusion" / "attention"
    sg_diff_dits = refs / "sglang" / "multimodal_gen" / "runtime" / "models" / "dits"
    sg_diff_pipes = refs / "sglang" / "multimodal_gen" / "runtime" / "pipelines"
    sg_diff_layers = refs / "sglang" / "multimodal_gen" / "runtime" / "layers"

    for d in (vllm_dir, sg_llm_dir, omni_pkg, omni_attn, sg_diff_dits, sg_diff_pipes, sg_diff_layers):
        d.mkdir(parents=True)

    (vllm_dir / "model.py").write_text(
        "class VllmLlmModel:\n    def forward(self, x):\n        return x\n" + "\n" * 65,
        encoding="utf-8",
    )
    (sg_llm_dir / "minimax_h3.py").write_text(
        "class SglangLlmModel:\n    def forward(self, x):\n        return x\n" + "\n" * 20,
        encoding="utf-8",
    )
    (omni_pkg / "minimax_h3_dit.py").write_text(
        "from vllm_omni.diffusion.attention.subblock_attn import SubBlockAttention\n"
        "class MiniMaxH3DiT:\n"
        "    def forward(self, x, t):\n"
        "        return x\n" + "\n" * 30,
        encoding="utf-8",
    )
    (omni_pkg / "pipeline_minimax_h3.py").write_text(
        "class MiniMaxH3OmniPipeline:\n"
        "    def __call__(self, prompt):\n"
        "        return prompt\n" + "\n" * 30,
        encoding="utf-8",
    )
    (omni_attn / "subblock_attn.py").write_text(
        "class SubBlockAttention:\n"
        "    def forward(self, q, k, v):\n"
        "        return q\n" + "\n" * 20,
        encoding="utf-8",
    )
    (sg_diff_dits / "minimax_h3.py").write_text(
        "from sglang.multimodal_gen.runtime.layers.adaln import FusedAdaLN\n"
        "class MiniMaxH3Transformer3DModel:\n"
        "    def forward(self, hidden_states, timestep):\n"
        "        return hidden_states\n" + "\n" * 25,
        encoding="utf-8",
    )
    (sg_diff_pipes / "minimax_h3_pipeline.py").write_text(
        "class MiniMaxH3Pipeline:\n"
        "    def denoise(self, latents):\n"
        "        return latents\n" + "\n" * 25,
        encoding="utf-8",
    )
    (sg_diff_layers / "adaln.py").write_text(
        "class FusedAdaLN:\n"
        "    def forward(self, x, temb):\n"
        "        return x\n" + "\n" * 20,
        encoding="utf-8",
    )
    (refs / "model_cfg").mkdir(parents=True)
    (refs / "model_cfg" / "model_index.json").write_text('{"_class_name": "MiniMaxH3Pipeline"}\n', encoding="utf-8")

    # vllm_omni_server -> indexes vllm_omni tree + imported attention helper
    omni_idx = build_refs_index(
        refs, model_hint="MiniMaxAI/MiniMax-H3", engine_hint="vllm_omni_server", max_lines=100
    )
    assert "vllm_omni/diffusion/models/minimax_h3/minimax_h3_dit.py" in omni_idx
    assert "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py" in omni_idx
    assert "vllm_omni/diffusion/attention/subblock_attn.py" in omni_idx
    assert "model_cfg/model_index.json" in omni_idx
    assert "VllmLlmModel" not in omni_idx
    assert "SglangLlmModel" not in omni_idx

    # sglang_diffusion_server -> indexes sglang/multimodal_gen DiT + pipeline companion + adaln layer
    sg_diff_idx = build_refs_index(
        refs, model_hint="MiniMaxAI/MiniMax-H3", engine_hint="sglang_diffusion_server", max_lines=100
    )
    assert "sglang/multimodal_gen/runtime/models/dits/minimax_h3.py" in sg_diff_idx
    assert "sglang/multimodal_gen/runtime/pipelines/minimax_h3_pipeline.py" in sg_diff_idx
    assert "sglang/multimodal_gen/runtime/layers/adaln.py" in sg_diff_idx
    assert "VllmLlmModel" not in sg_diff_idx
    assert "SglangLlmModel" not in sg_diff_idx

    # Existing LLM engine hints remain isolated to their LLM trees
    vllm_idx = build_refs_index(refs, model_hint="MiniMaxAI/MiniMax-H3", engine_hint="vllm_server")
    assert "vllm/models/minimax_h3/model.py" in vllm_idx
    assert "vllm_omni/" not in vllm_idx

    sg_llm_idx = build_refs_index(refs, model_hint="MiniMaxAI/MiniMax-H3", engine_hint="sglang_server")
    assert "sglang/srt/models/minimax_h3.py" in sg_llm_idx
    assert "sglang/multimodal_gen/" not in sg_llm_idx

    # Unmatched model_hint with diffusion engine_hint still stays scoped to its diffusion tree
    omni_fallback = build_refs_index(refs, model_hint=None, engine_hint="vllm_omni_server")
    assert "vllm_omni/" in omni_fallback
    assert "VllmLlmModel" not in omni_fallback


def test_refs_index_handles_python_prefixed_sglang_multimodal_gen(tmp_path: Path):
    from kiln.agents.refs_index import build_refs_index

    refs = tmp_path / "refs"
    dits = refs / "python" / "sglang" / "multimodal_gen" / "runtime" / "models" / "dits"
    dits.mkdir(parents=True)
    (dits / "minimax_h3.py").write_text(
        "class MiniMaxH3DiT:\n    def forward(self, x):\n        return x\n" + "\n" * 20,
        encoding="utf-8",
    )
    idx = build_refs_index(refs, model_hint="MiniMaxAI/MiniMax-H3", engine_hint="sglang_diffusion_server")
    assert "python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py" in idx
    assert "MiniMaxH3DiT" in idx


# --------------------------------------------------------------------------- Baseline diffusion candidate
def test_baseline_diffusion_forward_works_with_and_without_omni_ctx():
    from kiln.engine.patching import OmniContext
    from kiln.patches import invoke_with_optional_context

    cand_path = REPO_ROOT / "candidates/baseline_diffusion_forward.py"
    ns = runpy.run_path(str(cand_path))
    make_forward = ns["make_forward"]
    restore = ns["restore"]
    assert ns["SPEEDUP"] == 1.0

    class DummyDiT:
        def __init__(self):
            self.scale = 3

        def forward(self, x, step=0):
            return x * self.scale + step

    model = DummyDiT()
    omni_ctx = OmniContext(engine="vllm_omni_server", dit=model)

    # 1-arg call
    fwd1 = make_forward(model)
    assert callable(fwd1)
    assert fwd1(4, step=2) == 14

    # 2-arg positional and keyword calls
    fwd2 = make_forward(model, omni_ctx)
    assert callable(fwd2)
    assert fwd2(5, step=1) == 16

    fwd3 = make_forward(model, omni_ctx=omni_ctx)
    assert callable(fwd3)
    assert fwd3(2, step=0) == 6

    # Dispatcher compatibility (`invoke_with_optional_context`)
    fwd4 = invoke_with_optional_context(make_forward, model, omni_ctx)
    assert callable(fwd4)
    assert fwd4(3, step=1) == 10

    # restore works with 1 or 2 args
    assert restore(model) is None
    assert restore(model, omni_ctx) is None
    assert invoke_with_optional_context(restore, model, omni_ctx) is None

    # SimpleNamespace with instance-only forward also works cleanly
    ns_model = types.SimpleNamespace(forward=lambda x: x + 1)
    ns_fwd = make_forward(ns_model, omni_ctx)
    assert callable(ns_fwd)
    assert ns_fwd(7) == 8


# --------------------------------------------------------------------------- Smoke scripts CLI & dry run
@pytest.mark.parametrize(
    ("module_name", "config_path"),
    [
        ("scripts.smoke_vllm_omni", "configs/minimax_h3_vllm_omni.yaml"),
        ("scripts.smoke_sglang_diffusion", "configs/minimax_h3_sglang_diffusion.yaml"),
    ],
)
def test_diffusion_smoke_scripts_parse_cli_without_gpu_imports(module_name: str, config_path: str):
    # Ensure importing the script does not trigger GPU or engine factory imports.
    sys.modules.pop(module_name, None)
    had_factory = "kiln.engine.factory" in sys.modules
    had_torch = "torch" in sys.modules
    mod = importlib.import_module(module_name)
    if not had_factory:
        assert "kiln.engine.factory" not in sys.modules
    if not had_torch:
        assert "torch" not in sys.modules
    assert "vllm" not in sys.modules
    assert "vllm_omni" not in sys.modules
    assert "sglang" not in sys.modules

    args = mod.parse_args(["-c", config_path, "--tier", "fast", "--rounds", "2", "--repeats", "1"])
    assert args.config == config_path
    assert args.tier == "fast"
    assert args.rounds == 2
    assert args.repeats == 1
    assert args.candidate == "candidates/baseline_diffusion_forward.py"
    assert args.check_broken is False

    args_broken = mod.parse_args(["-c", config_path, "--steps", "4", "--check-broken"])
    assert args_broken.steps == 4
    assert args_broken.check_broken is True

    with pytest.raises(SystemExit):
        mod.parse_args(["-c", config_path, "--rounds", "0"])


def test_diffusion_smoke_run_checks_passes_against_mock_diffusion_engine():
    from kiln.bench.traffic import MediaRequest
    from kiln.engine.mock import MockEngine
    from scripts.smoke_vllm_omni import run_checks

    run = RunConfig.load(REPO_ROOT / "configs/mock_diffusion.yaml")
    fast_tier = next(t for t in run.tiers if t.name == "fast")
    eng = MockEngine(fast_tier)
    eng.start()
    try:
        reqs = [
            MediaRequest(
                task="fl2va",
                prompt="A rain-lit Tokyo street at dusk",
                width=768,
                height=512,
                num_frames=49,
                fps=24,
                num_inference_steps=4,
                seed=42,
            )
        ]
        summary = run_checks(
            eng,
            reqs,
            reqs,
            run.correctness,
            repeats=1,
            rounds=1,
            candidate=str(REPO_ROOT / "candidates/baseline_diffusion_forward.py"),
            check_broken=True,
        )
        assert summary["baseline_e2e_s"] > 0.0
        assert len(summary["speedups"]) == 1
        assert 0.8 <= summary["speedups"][0] <= 1.2
    finally:
        eng.shutdown()


# --------------------------------------------------------------------------- Packaging optional deps
def test_pyproject_declares_diffusion_and_media_optional_dependencies():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt = data["project"]["optional-dependencies"]
    assert opt["vllm-omni"] == ["vllm-omni"]
    assert opt["sglang-diffusion"] == ["sglang"]
    assert opt["media"] == ["Pillow>=10", "scipy>=1.11"]
