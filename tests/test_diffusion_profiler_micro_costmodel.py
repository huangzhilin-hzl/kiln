from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kiln.costmodel.model import (
    CHIPS,
    DIFFUSION_MODELS,
    GB,
    ChipSpec,
    DiffusionModelSpec,
    DiffusionParallelConfig,
    DiffusionWorkload,
    EmpiricalCurves,
    diffusion_e2e_time,
    diffusion_search_space,
    diffusion_step_time,
    prune_diffusion,
    rank_diffusion_configs,
)
from kiln.costmodel.probe import (
    DIFFUSION_M_BUCKETS,
    HardwareProfile,
    _match_spec,
    probe_h2d_gemm_overlap_cuda,
    probe_hardware,
    probe_p2p_ring_cuda,
)
from kiln.engine.vllm_profiler import (
    TraceAnalysis,
    analyze_trace_events,
    classify_diffusion_stage,
    classify_kernel_category,
    compute_roofline_attribution,
    format_trace_report,
)
from kiln.micro.snapshots import (
    DEFAULT_M_BUCKETS,
    DIFFUSION_SEQ_BUCKETS,
    SnapshotCollector,
    _infer_m_from_inputs,
    classify_submodule_tag,
    load_snapshots,
)


# --------------------------------------------------------------------------- 1. Profiler attribution & H2D/SP overlap
def test_profiler_diffusion_categories_preserve_llm_compatibility():
    # Existing LLM kernels must retain their exact original categories
    llm_cases = {
        "nccl_all_reduce": "collective_mhc",
        "nccl_all_to_all": "collective_mhc",
        "mhc_multicast_allreduce": "collective_mhc",
        "humming_moe_grouped_gemm": "moe",
        "flashinfer_mla_verify_attn": "attention_mla",
        "flash_attn_fwd_bf16": "attention_mla",
        "cutlass_fp8_gemm_128x128": "gemm_gemv",
        "rmsnorm_kernel": "norm_rope_act",
        "rotary_embedding_kernel": "norm_rope_act",
    }
    for name, expected in llm_cases.items():
        assert classify_kernel_category(name) == expected, name

    # New diffusion/omni kernel categories
    diff_cases = {
        "MemcpyHtoD": "h2d_offload",
        "Memcpy HtoD (Pinned -> Device)": "h2d_offload",
        "MemcpyDtoH": "h2d_offload",
        "cuda_memcpy_async_weight": "h2d_offload",
        "layerwise_copy_block_12": "h2d_offload",
        "dlo_offload_prefetch": "h2d_offload",
        "ulysses_all_to_all_qkv": "sp_comm",
        "ring_attn_kv_exchange": "sp_comm",
        "ring_p2p_send_recv": "sp_comm",
        "nccl_send_kv_chunk": "sp_comm",
        "nccl_recv_kv_chunk": "sp_comm",
        "subblock_sparse_fwd": "sparse_attn",
        "vsa_h3_video_kernel": "sparse_attn",
        "rainfusion_block_attn": "sparse_attn",
        "sparse_video_attn_bf16": "sparse_attn",
        "block_sparse_attn_fwd": "sparse_attn",
        "adaln_fused_mod": "adaln_mod",
        "indexed_mod_bf16": "adaln_mod",
        "modulation_gate_kernel": "adaln_mod",
        "rope_3d_kernel": "adaln_mod",
        "rope3d_apply": "adaln_mod",
        "qk_norm_rope_fused": "adaln_mod",
        "conv3d_causal_fwd": "conv3d_vae",
        "cudnn_conv_3d_implicit": "conv3d_vae",
        "group_norm_3d_silu": "conv3d_vae",
        "groupnorm_fwd": "conv3d_vae",
        "vae_decode_resnet": "conv3d_vae",
        "audio_vae_vocoder_conv": "conv3d_vae",
        "upsample3d_nearest": "conv3d_vae",
    }
    for name, expected in diff_cases.items():
        assert classify_kernel_category(name) == expected, name


def test_profiler_classify_diffusion_stage_and_word_boundaries():
    assert classify_diffusion_stage("cutlass_fp8_gemm", ("qwen3_vl_text_encode",)) == "text_encode"
    assert classify_diffusion_stage("cutlass_fp8_gemm", ("dit_step_0",)) == "dit_step"
    assert classify_diffusion_stage("cutlass_fp8_gemm", ("video_vae_decode",)) == "video_vae"
    assert classify_diffusion_stage("cutlass_fp8_gemm", ("audio_vae_decode",)) == "audio_vae"
    assert classify_diffusion_stage("cutlass_fp8_gemm", ("layerwise_offload_h2d",)) == "offload_transfer"

    # Async H2D offload executing during a dit_step annotation must stay offload_transfer
    assert classify_diffusion_stage("MemcpyHtoD", ("dit_step_0",)) == "offload_transfer"
    assert classify_diffusion_stage("layerwise_copy_block", ("denoise_step",)) == "offload_transfer"

    # Name-only classification fallback
    assert classify_diffusion_stage("vsa_h3_subblock_attn") == "dit_step"
    assert classify_diffusion_stage("adaln_indexed_mod") == "dit_step"
    assert classify_diffusion_stage("cudnn_conv3d_fwd") == "video_vae"
    assert classify_diffusion_stage("audio_vae_vocoder") == "audio_vae"
    assert classify_diffusion_stage("qwen3_vl_prompt_encode") == "text_encode"

    # Guard against substring false positives on "dit" ("addition", "audit", "edit")
    assert classify_diffusion_stage("elementwise_addition_kernel") == "other"
    assert classify_diffusion_stage("audit_checksum_kernel") == "other"
    assert classify_diffusion_stage("cutlass_fp8_gemm") == "other"


def test_profiler_offload_stall_sp_comm_exposed_and_roundtrip():
    # Scenario:
    # - Stream 7: text_encode GEMM [0, 200], dit GEMM [300, 800] (500us),
    #             ulysses_all_to_all [800, 1000] (200us, exposed on main stream),
    #             video_vae conv3d [1200, 1500] (300us), audio_vae [1500, 1600] (100us)
    # - Stream 9 (copy): MemcpyHtoD [400, 1000] (600us) -> overlaps stream 7 compute [400, 800] (400us);
    #                    [800, 1000] overlaps ulysses (comm, not compute!) -> stall = 200us, overlap = 66.667%
    # - Stream 8 (comm): ring_p2p [300, 700] (400us) -> 100% overlapped by stream 7 compute [300, 800]
    #   Total sp_comm = 400 (ring, 0 exposed) + 200 (ulysses, 200 exposed) = 600us -> 33.333% exposed!
    events = [
        {"ph": "X", "cat": "user_annotation", "name": "text_encode_qwen3_vl", "ts": 0.0, "dur": 210.0},
        {"ph": "X", "cat": "user_annotation", "name": "dit_step_0", "ts": 290.0, "dur": 720.0},
        {"ph": "X", "cat": "kernel", "name": "cutlass_fp8_gemm", "ts": 0.0, "dur": 200.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "vsa_h3_sparse_video_attn", "ts": 300.0, "dur": 500.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "ulysses_all_to_all", "ts": 800.0, "dur": 200.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "ring_p2p_send", "ts": 300.0, "dur": 400.0, "args": {"stream": 8}},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 400.0, "dur": 600.0, "args": {"stream": 9}},
        {"ph": "X", "cat": "kernel", "name": "conv3d_vae_decode", "ts": 1200.0, "dur": 300.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "audio_vae_vocoder", "ts": 1500.0, "dur": 100.0, "args": {"stream": 7}},
    ]

    ana = analyze_trace_events(events, trace_path="minimax_h3.trace.json")
    assert ana is not None
    assert ana.diffusion_stage_us["text_encode"] == pytest.approx(200.0)
    assert ana.diffusion_stage_us["dit_step"] == pytest.approx(1100.0)
    assert ana.diffusion_stage_us["offload_transfer"] == pytest.approx(600.0)
    assert ana.diffusion_stage_us["video_vae"] == pytest.approx(300.0)
    assert ana.diffusion_stage_us["audio_vae"] == pytest.approx(100.0)

    assert ana.offload_h2d_us == pytest.approx(600.0)
    assert ana.offload_stall_us == pytest.approx(200.0)
    assert ana.offload_overlap_pct == pytest.approx(400.0 / 600.0 * 100.0, rel=1e-3)

    assert ana.sp_comm_us == pytest.approx(600.0)
    assert ana.sp_comm_exposed_pct == pytest.approx(200.0 / 600.0 * 100.0, rel=1e-3)

    # Round-trip serialization preserves all diffusion fields
    d = ana.to_dict()
    restored = TraceAnalysis.from_dict(d)
    assert restored.diffusion_stage_us == pytest.approx(ana.diffusion_stage_us)
    assert restored.offload_h2d_us == pytest.approx(600.0)
    assert restored.offload_stall_us == pytest.approx(200.0)
    assert restored.offload_overlap_pct == pytest.approx(ana.offload_overlap_pct, abs=0.01)
    assert restored.sp_comm_us == pytest.approx(600.0)
    assert restored.sp_comm_exposed_pct == pytest.approx(ana.sp_comm_exposed_pct, abs=0.01)

    # Backward compatibility: legacy dict without diffusion keys loads cleanly
    legacy = {
        k: v
        for k, v in d.items()
        if k not in (
            "diffusion_stage_us",
            "offload_h2d_us",
            "offload_stall_us",
            "offload_overlap_pct",
            "sp_comm_us",
            "sp_comm_exposed_pct",
        )
    }
    old_restored = TraceAnalysis.from_dict(legacy)
    assert old_restored.diffusion_stage_us == {}
    assert old_restored.offload_h2d_us == 0.0
    assert old_restored.offload_stall_us == 0.0
    assert old_restored.sp_comm_us == 0.0

    # Report formatting includes concise [Diffusion] section
    report = format_trace_report(ana)
    assert "[Diffusion]" in report
    assert "offload_h2d=" in report
    assert "stall=" in report
    assert "sp_comm=" in report

    # Serialized (unoverlapped) H2D on the same stream -> 100% stall, 0% overlap, triggers roofline flag
    serial_events = [
        {"ph": "X", "cat": "kernel", "name": "vsa_h3_sparse_video_attn", "ts": 0.0, "dur": 500.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "gpu_memcpy", "name": "MemcpyHtoD", "ts": 500.0, "dur": 400.0, "args": {"stream": 7}},
    ]
    ser_ana = analyze_trace_events(serial_events)
    assert ser_ana is not None
    assert ser_ana.offload_stall_us == pytest.approx(400.0)
    assert ser_ana.offload_overlap_pct == pytest.approx(0.0)
    hw = HardwareProfile.load("profiles/h20_3e_hw_profile.json")
    rf = compute_roofline_attribution(ser_ana, hw)
    assert rf is not None
    assert "OFFLOAD_H2D_STALL" in rf["bottleneck_flags"]

    # Fully overlapped H2D on copy stream -> 0 stall, 100% overlap
    hidden_events = [
        {"ph": "X", "cat": "kernel", "name": "vsa_h3_sparse_video_attn", "ts": 0.0, "dur": 1000.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "gpu_memcpy", "name": "MemcpyHtoD", "ts": 100.0, "dur": 500.0, "args": {"stream": 9}},
    ]
    hid_ana = analyze_trace_events(hidden_events)
    assert hid_ana is not None
    assert hid_ana.offload_stall_us == pytest.approx(0.0)
    assert hid_ana.offload_overlap_pct == pytest.approx(100.0)
    assert "overlap=100.0%" in format_trace_report(hid_ana)

    # Pure LLM trace omits [Diffusion] section and keeps diffusion_stage_us empty
    llm_events = [
        {"ph": "X", "cat": "kernel", "name": "cutlass_fp8_gemm", "ts": 0.0, "dur": 300.0, "args": {"stream": 7}},
        {"ph": "X", "cat": "kernel", "name": "flashinfer_mla", "ts": 310.0, "dur": 250.0, "args": {"stream": 7}},
    ]
    llm_ana = analyze_trace_events(llm_events)
    assert llm_ana is not None
    assert llm_ana.diffusion_stage_us == {}
    assert llm_ana.offload_h2d_us == 0.0
    assert "[Diffusion]" not in format_trace_report(llm_ana)


# --------------------------------------------------------------------------- 2. Micro snapshots (5D tensors & attach_components)
def test_micro_diffusion_tags_5d_inference_and_attach_components(tmp_path: Path):
    assert DEFAULT_M_BUCKETS == (1, 8, 32, 64, 256, 1024)
    assert DIFFUSION_SEQ_BUCKETS == (256, 1024, 4096, 16384, 32768, 65536)

    class _Dummy:
        pass

    # Existing LLM tags stay identical
    assert classify_submodule_tag("layers.0.self_attn", _Dummy()) == "attention"
    assert classify_submodule_tag("layers.0.self_attn.sparse_mla", _Dummy()) == "mla"
    assert classify_submodule_tag("layers.0.mlp.experts", _Dummy()) == "moe"
    assert classify_submodule_tag("layers.0.input_layernorm", _Dummy()) == "norm"

    # New diffusion tags (including leaf precedence over container prefixes)
    assert classify_submodule_tag("dit_blocks.0", _Dummy()) == "dit_block"
    assert classify_submodule_tag("dit_blocks.0.adaln_mod", _Dummy()) == "adaln"
    assert classify_submodule_tag("dit_blocks.0.rope_3d", _Dummy()) == "rope3d"
    assert classify_submodule_tag("dit_blocks.0.sparse_video_attn", _Dummy()) == "sparse_attn"
    assert classify_submodule_tag("dit_blocks.0.cross_attn", _Dummy()) == "cross_attn"
    assert classify_submodule_tag("video_vae.decoder.conv3d_in", _Dummy()) == "conv3d"
    assert classify_submodule_tag("video_vae.decoder.group_norm1", _Dummy()) == "groupnorm"
    assert classify_submodule_tag("video_vae", _Dummy()) == "video_vae"
    assert classify_submodule_tag("audio_vae", _Dummy()) == "audio_vae"

    # _infer_m_from_inputs handles 5D (B, C, T, H, W) cleanly without breaking 2D/3D LLM shapes
    assert _infer_m_from_inputs((np.zeros((16, 64), dtype=np.float32),), {}) == 16
    assert _infer_m_from_inputs((np.zeros((2, 128, 64), dtype=np.float32),), {}) == 256
    assert _infer_m_from_inputs((np.zeros((1, 16, 4, 16, 16), dtype=np.float32),), {}) == 1024
    assert _infer_m_from_inputs((np.zeros((2, 16, 4, 16, 16), dtype=np.float32),), {}) == 2048
    # Empty placeholder tensor (0,) is skipped cleanly
    assert _infer_m_from_inputs((np.zeros((0,), dtype=np.float32), np.zeros((32, 8), dtype=np.float32)), {}) == 32

    # Offload-safe attach_components: must never call parameters()/state_dict()/weight
    class OffloadGuardedMod:
        def __init__(self, fn=None):
            self._fn = fn or (lambda x: x * 2.0)

        @property
        def weight(self):
            raise AssertionError("attach_components must not access offloaded weight tensors")

        def parameters(self, recurse=True):
            raise AssertionError("attach_components must not iterate parameters()")

        def state_dict(self):
            raise AssertionError("attach_components must not call state_dict()")

        def forward(self, x):
            return self._fn(x)

    class DummyDiT:
        def __init__(self):
            self.adaln = OffloadGuardedMod()
            self.sparse_attn = OffloadGuardedMod()

        def named_modules(self):
            yield "", self
            yield "blocks.0.adaln", self.adaln
            yield "blocks.0.sparse_attn", self.sparse_attn

    class DummyVideoVAE:
        def __init__(self):
            self.conv3d = OffloadGuardedMod()
            self.groupnorm = OffloadGuardedMod()

        def named_modules(self):
            yield "", self
            yield "decoder.conv3d", self.conv3d
            yield "decoder.groupnorm", self.groupnorm

    class DummyAudioVAE(OffloadGuardedMod):
        def named_modules(self):
            yield "", self

    dit = DummyDiT()
    vvae = DummyVideoVAE()
    avae = DummyAudioVAE()

    snap_dir = tmp_path / "diff_snaps"
    col = SnapshotCollector(snap_dir, m_buckets=DIFFUSION_SEQ_BUCKETS, max_snapshot_mb=32.0)
    attached = col.attach_components({
        "dit": dit,
        "text_encoder": None,
        "video_vae": vvae,
        "audio_vae": avae,
    })
    tags = {a["tag"] for a in attached}
    assert {"adaln", "sparse_attn", "conv3d", "groupnorm", "audio_vae"}.issubset(tags)

    # Capture 3D large-sequence DiT activation and 5D VAE activation
    dit.adaln.forward(np.ones((1, 4096, 8), dtype=np.float32))
    vvae.conv3d.forward(np.ones((1, 4, 4, 16, 16), dtype=np.float32))  # B*T*H*W = 1024
    avae.forward(np.ones((1, 256, 4), dtype=np.float32))

    # Meta tensor inputs (if torch is installed) must be skipped safely without crashing
    try:
        import torch

        meta_t = torch.empty((1, 1024, 8), device="meta")
        dit.sparse_attn.forward(meta_t)
    except ImportError:
        pass

    manifest = col.close()
    assert manifest["m_buckets"] == list(DIFFUSION_SEQ_BUCKETS)
    assert "forward" not in dit.adaln.__dict__
    assert "forward" not in vvae.conv3d.__dict__
    assert "forward" not in avae.__dict__

    adaln_snaps = load_snapshots(snap_dir, tag="adaln")
    conv3d_snaps = load_snapshots(snap_dir, tag="conv3d")
    avae_snaps = load_snapshots(snap_dir, tag="audio_vae")
    assert [s["m_bucket"] for s in adaln_snaps] == [4096]
    assert [s["m_bucket"] for s in conv3d_snaps] == [1024]
    assert [s["m_bucket"] for s in avae_snaps] == [256]


# --------------------------------------------------------------------------- 3. Probe backward compat, new SKUs & helpers
def test_probe_new_skus_backward_compat_and_diffusion_helpers(tmp_path: Path, monkeypatch):
    from kiln.costmodel import probe as probe_mod

    assert DIFFUSION_M_BUCKETS == [1024, 4096, 8192, 16384]

    # New SKUs in _SPEC_DB
    rtx5090_spec = _match_spec("NVIDIA GeForce RTX 5090")
    assert rtx5090_spec is not None and rtx5090_spec["name"] == "RTX5090"
    assert rtx5090_spec["fp4_tc"] is True

    gb10_spec = _match_spec("NVIDIA GB10")
    assert gb10_spec is not None and gb10_spec["name"] == "GB10"
    assert gb10_spec["fp4_tc"] is True
    assert gb10_spec.get("unified_memory") is True

    # Existing checked-in JSON hardware profiles load cleanly with default empty/None diffusion fields
    for p in ("profiles/h20_3e_hw_profile.json", "profiles/b300_hw_profile.json"):
        prof = HardwareProfile.load(p)
        assert prof.p2p_ring_by_k == {}
        assert prof.h2d_gemm_overlap_ratio is None
        chip = prof.to_chip_spec()
        assert chip.unified_memory is False
        assert chip.empirical is not None
        assert chip.empirical.p2p_ring_by_k == {}
        assert chip.empirical.h2d_gemm_overlap_ratio is None

    # Mock probes for RTX5090 & GB10 + round-trip serialization of p2p_ring_by_k & h2d_gemm_overlap_ratio
    gb10_prof = probe_hardware(suite="deep", mock_chip="GB10", progress=False)
    assert gb10_prof.topology.get("unified_memory") is True
    assert gb10_prof.h2d_gemm_overlap_ratio is None
    assert gb10_prof.to_chip_spec().unified_memory is True

    rtx_prof = probe_hardware(suite="deep", mock_chip="RTX5090", progress=False)
    assert rtx_prof.calibrated_chip["name"] == "RTX5090"
    assert rtx_prof.gemm["dtypes"]["fp4"]["native_tc"] is True
    assert rtx_prof.h2d_gemm_overlap_ratio is not None and 0.0 < rtx_prof.h2d_gemm_overlap_ratio <= 1.0
    assert rtx_prof.p2p_ring_by_k
    saved = rtx_prof.save(tmp_path / "rtx5090_profile.json")
    reloaded = HardwareProfile.load(saved)
    assert reloaded.to_dict() == rtx_prof.to_dict()
    reloaded_chip = reloaded.to_chip_spec()
    assert reloaded_chip.empirical is not None
    assert reloaded_chip.empirical.h2d_gemm_overlap_ratio == pytest.approx(rtx_prof.h2d_gemm_overlap_ratio)
    assert reloaded_chip.empirical.p2p_ring_by_k
    assert "Async H2D+GEMM overlap" in reloaded.to_markdown()
    assert "GB10" in gb10_prof.to_markdown()

    # CUDA helper graceful skip when single-GPU, unified memory, or no CUDA
    monkeypatch.setattr(probe_mod, "_has_cuda", lambda: False)
    assert probe_p2p_ring_cuda(num_gpus=1, free_bytes=16 * 1024**3) == {}
    assert probe_p2p_ring_cuda(num_gpus=4, free_bytes=16 * 1024**3) == {}
    assert probe_h2d_gemm_overlap_cuda(16 * 1024**3, unified_memory=False) is None
    assert probe_h2d_gemm_overlap_cuda(16 * 1024**3, unified_memory=True) is None


# --------------------------------------------------------------------------- 4. Diffusion SP / Ring / Offload cost model
def test_diffusion_search_space_constraints_and_step_physics():
    for name in ("RTX5090", "L40S", "H200", "GB10"):
        assert name in CHIPS
    assert CHIPS["GB10"].unified_memory is True
    assert CHIPS["H200"].unified_memory is False

    for mname in ("minimax-h3", "minimax-h3-fp8", "minimax-h3-image", "fasth3"):
        assert mname in DIFFUSION_MODELS

    h3 = DIFFUSION_MODELS["minimax-h3"]
    assert h3.dit_layers == 50 and h3.hidden == 5376 and h3.heads == 56 and h3.head_dim == 96
    assert h3.cfg_distilled is True
    assert DIFFUSION_MODELS["fasth3"].default_steps == 4
    assert DIFFUSION_MODELS["fasth3"].supports_nvfp4 is True

    # DiffusionParallelConfig helpers
    cfg_ex = DiffusionParallelConfig(tp=2, ulysses_sp=4, ring_sp=2, offload_mode="layerwise_dlo")
    assert cfg_ex.sp_degree == 8
    assert cfg_ex.n == 16
    assert "TP2" in cfg_ex.label() and "USP4" in cfg_ex.label() and "RSP2" in cfg_ex.label()
    assert "layerwise_dlo" in cfg_ex.label()

    # Head divisibility (56 heads -> tp * ulysses_sp can never be 16!) & CFG-distilled enforcement
    space_16 = diffusion_search_space(h3, max_chips=16, allow_offload=True, unified_memory=False)
    assert space_16
    assert all(h3.heads % (c.tp * c.ulysses_sp) == 0 for c in space_16)
    assert all(c.cfg_p == 1 for c in space_16)
    assert any(c.ulysses_sp == 8 and c.ring_sp == 2 and c.n == 16 for c in space_16)

    # Non-CFG-distilled model allows cfg_p=2
    non_distilled = DiffusionModelSpec(
        name="custom-cfg2",
        dit_layers=32,
        hidden=4096,
        heads=32,
        head_dim=128,
        ffn_inter=16384,
        bytes_per_param=2.0,
        dit_weight_bytes=20 * GB,
        text_encoder_weight_bytes=8 * GB,
        video_vae_weight_bytes=2 * GB,
        audio_vae_weight_bytes=0.0,
        cfg_distilled=False,
    )
    space_cfg2 = diffusion_search_space(non_distilled, max_chips=4)
    assert any(c.cfg_p == 2 for c in space_cfg2)

    # Unified memory strictly prunes layerwise_dlo and text_encoder CPU offload
    space_unified = diffusion_search_space(h3, max_chips=4, allow_offload=True, unified_memory=True)
    assert space_unified
    assert all(c.offload_mode == "none" for c in space_unified)
    assert prune_diffusion(h3, DiffusionParallelConfig(1, 1, 1, offload_mode="layerwise_dlo"), CHIPS["GB10"]) is not None
    assert prune_diffusion(h3, DiffusionParallelConfig(1, 1, 1, offload_mode="text_encoder"), CHIPS["GB10"]) is not None

    # Sparse attention keep ratio & Cache-DiT speedup monotonically reduce latency
    c_usp8 = DiffusionParallelConfig(tp=1, ulysses_sp=8, ring_sp=1)
    w_dense = DiffusionWorkload(sparse_attn_keep_ratio=1.0, cache_dit_speedup=1.0)
    w_sparse = DiffusionWorkload(sparse_attn_keep_ratio=0.25, cache_dit_speedup=1.0)
    w_cached = DiffusionWorkload(sparse_attn_keep_ratio=0.25, cache_dit_speedup=2.0)

    s_dense = diffusion_step_time(h3, c_usp8, CHIPS["H200"], w_dense)
    s_sparse = diffusion_step_time(h3, c_usp8, CHIPS["H200"], w_sparse)
    assert s_sparse["attn_ms"] < s_dense["attn_ms"] * 0.5
    assert s_sparse["denoise_step_ms"] < s_dense["denoise_step_ms"]

    e_dense = diffusion_e2e_time(h3, c_usp8, CHIPS["H200"], w_dense)
    e_sparse = diffusion_e2e_time(h3, c_usp8, CHIPS["H200"], w_sparse)
    e_cached = diffusion_e2e_time(h3, c_usp8, CHIPS["H200"], w_cached)
    for key in ("e2e_latency_s", "denoise_step_ms", "fps", "rtf", "peak_hbm_gb", "stage_ms", "bottleneck"):
        assert key in e_dense
    assert e_cached["e2e_latency_s"] < e_sparse["e2e_latency_s"] < e_dense["e2e_latency_s"]
    assert e_cached["fps"] > e_sparse["fps"] > e_dense["fps"]
    assert e_cached["rtf"] < e_sparse["rtf"] < e_dense["rtf"]

    # Empirical h2d_gemm_overlap_ratio changes DLO exposed stall
    c_dlo = DiffusionParallelConfig(tp=1, ulysses_sp=1, ring_sp=1, offload_mode="layerwise_dlo")
    chip_low_ov = ChipSpec(
        "L40S-lowov", 362e12, 0.864e12, 48 * GB, 32 * GB, pcie_h2d_bw=26 * GB,
        empirical=EmpiricalCurves(h2d_gemm_overlap_ratio=0.1),
    )
    chip_hi_ov = ChipSpec(
        "L40S-hiov", 362e12, 0.864e12, 48 * GB, 32 * GB, pcie_h2d_bw=26 * GB,
        empirical=EmpiricalCurves(h2d_gemm_overlap_ratio=0.9),
    )
    st_low = diffusion_step_time("minimax-h3-fp8", c_dlo, chip_low_ov, w_dense)
    st_hi = diffusion_step_time("minimax-h3-fp8", c_dlo, chip_hi_ov, w_dense)
    assert st_low["offload_stall_ms"] > st_hi["offload_stall_ms"]

    # Empirical p2p_ring_by_k affects Ring SP timing
    c_rsp4 = DiffusionParallelConfig(tp=1, ulysses_sp=1, ring_sp=4)
    fast_ring_chip = ChipSpec(
        "RingFast", 989e12, 4.8e12, 141 * GB, 450 * GB,
        empirical=EmpiricalCurves(p2p_ring_by_k={4: [(4 * 1024 * 1024, 20e-6), (64 * 1024 * 1024, 200e-6)]}),
    )
    slow_ring_chip = ChipSpec(
        "RingSlow", 989e12, 4.8e12, 141 * GB, 450 * GB,
        empirical=EmpiricalCurves(p2p_ring_by_k={4: [(4 * 1024 * 1024, 5000e-6), (64 * 1024 * 1024, 50000e-6)]}),
    )
    assert (
        diffusion_step_time(h3, c_rsp4, slow_ring_chip, w_sparse)["ring_comm_ms"]
        > diffusion_step_time(h3, c_rsp4, fast_ring_chip, w_sparse)["ring_comm_ms"]
    )


def test_minimax_h3_rankings_across_h200_l40s_rtx5090_and_gb10():
    w_vid = DiffusionWorkload(width=1280, height=768, num_frames=121, fps=24, include_audio=True)

    # 1. 8x H200 (141 GB HBM3e): BF16 MiniMax-H3 fits without offload and prefers 8-way SP
    h200_rows = rank_diffusion_configs("minimax-h3", CHIPS["H200"], w_vid, max_chips=8)
    assert h200_rows
    assert h200_rows[0]["n"] == 8
    assert h200_rows[0]["offload_mode"] == "none"
    assert h200_rows[0]["sp_comm_ms"] >= 0
    h200_1x = rank_diffusion_configs("minimax-h3", CHIPS["H200"], w_vid, max_chips=1)[0]
    assert h200_rows[0]["e2e_latency_s"] < h200_1x["e2e_latency_s"] * 0.25

    # 2. 4x L40S (48 GB GDDR6 PCIe): FP8 needs offload for pure SP4; DLO dramatically reduces VRAM
    l40s_fp8 = rank_diffusion_configs("minimax-h3-fp8", CHIPS["L40S"], w_vid, max_chips=4)
    assert l40s_fp8
    assert l40s_fp8[0]["n"] == 4
    # Pure SP4 (tp=1) with offload="none" exceeds 48 GB VRAM -> pruned
    assert not any(r["tp"] == 1 and r["offload_mode"] == "none" for r in l40s_fp8)
    dlo_rows = [r for r in l40s_fp8 if r["offload_mode"] == "layerwise_dlo"]
    te_rows = [r for r in l40s_fp8 if r["offload_mode"] == "text_encoder"]
    assert dlo_rows and te_rows
    assert min(r["peak_hbm_gb"] for r in dlo_rows) < min(r["peak_hbm_gb"] for r in te_rows) * 0.6

    # BF16 MiniMax-H3 on 4x L40S ranks 4-way SP + layerwise_dlo #1
    l40s_bf16 = rank_diffusion_configs("minimax-h3", CHIPS["L40S"], w_vid, max_chips=4)
    assert l40s_bf16 and l40s_bf16[0]["offload_mode"] == "layerwise_dlo"

    # 3. 1x RTX 5090 (32 GB GDDR7): FP8 requires layerwise_dlo; FastH3 4-step NVFP4 is vastly faster
    rtx_fp8 = rank_diffusion_configs("minimax-h3-fp8", CHIPS["RTX5090"], w_vid, max_chips=1)
    assert len(rtx_fp8) == 1
    assert rtx_fp8[0]["offload_mode"] == "layerwise_dlo"
    assert rtx_fp8[0]["peak_hbm_gb"] < 32.0 * 0.9

    rtx_fast = rank_diffusion_configs("fasth3", CHIPS["RTX5090"], w_vid, max_chips=1)
    assert rtx_fast
    assert rtx_fast[0]["e2e_latency_s"] < rtx_fp8[0]["e2e_latency_s"] * 0.15

    # 4. 1x GB10 (128 GB unified memory): fits without offload and DLO / text_encoder offload are strictly pruned!
    gb10_bf16 = rank_diffusion_configs("minimax-h3", CHIPS["GB10"], w_vid, max_chips=1, allow_offload=True)
    assert gb10_bf16
    assert all(r["offload_mode"] == "none" for r in gb10_bf16)

    gb10_fast = rank_diffusion_configs("fasth3", CHIPS["GB10"], w_vid, max_chips=1, allow_offload=True)
    assert gb10_fast
    assert all(r["offload_mode"] == "none" for r in gb10_fast)

    # 5. Image workload & SLA filtering
    w_img = DiffusionWorkload(width=1280, height=768, num_frames=1, include_audio=False)
    img_rows = rank_diffusion_configs("minimax-h3-image", CHIPS["H200"], w_img, max_chips=8)
    assert img_rows and img_rows[0]["stage_ms"]["audio_vae"] == 0.0

    # Impossible SLA filters all configs cleanly
    w_tight = DiffusionWorkload(latency_sla_s=0.001)
    assert rank_diffusion_configs("minimax-h3", CHIPS["H200"], w_tight, max_chips=8) == []
