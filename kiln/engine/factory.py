from __future__ import annotations

from kiln.config import EngineConfig, TierConfig

from .base import Engine


def make_engine(cfg: EngineConfig, tier: TierConfig) -> Engine:
    kind = tier.engine_kind or cfg.kind
    if kind == "mock":
        from .mock import MockEngine
        return MockEngine(tier)
    if kind in ("vllm_offline", "vllm"):
        from .vllm_offline import VLLMOfflineEngine
        return VLLMOfflineEngine(cfg, tier)
    if kind == "vllm_server":
        from .vllm_server import VLLMServerEngine
        return VLLMServerEngine(cfg, tier)
    if kind in ("vllm_omni_server", "vllm_omni"):
        from .vllm_omni_server import VLLMOmniServerEngine
        return VLLMOmniServerEngine(cfg, tier)
    if kind == "vllm_omni_offline":
        from .vllm_omni_server import VLLMOmniOfflineEngine
        return VLLMOmniOfflineEngine(cfg, tier)
    if kind in ("sglang_offline", "sglang"):
        from .sglang_offline import SGLangOfflineEngine
        return SGLangOfflineEngine(cfg, tier)
    if kind == "sglang_server":
        from .sglang_server import SGLangServerEngine
        return SGLangServerEngine(cfg, tier)
    if kind == "sglang_pd_server":
        from .sglang_pd import SGLangPDServerEngine
        return SGLangPDServerEngine(cfg, tier)
    if kind == "sglang_diffusion_server":
        from .sglang_diffusion_server import SGLangDiffusionServerEngine
        return SGLangDiffusionServerEngine(cfg, tier)
    if kind in ("sglang_diffusion_offline", "sglang_diffusion"):
        from .sglang_diffusion_server import SGLangDiffusionOfflineEngine
        return SGLangDiffusionOfflineEngine(cfg, tier)
    raise ValueError(f"unknown engine kind {kind}")
