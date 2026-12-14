"""Baseline Diffusion/Omni candidate: identical to the engine's own forward pass.

Contract for both **vLLM-Omni** (`OmniHotReloadExt`) and **SGLang Diffusion**
(`SGLangDiffusionHotReloadController`):
  - Define `make_forward(model, omni_ctx=None)` returning a replacement callable
    with the same signature as `model.forward`, or `None` when patching
    submodules / pipeline stages in place.
  - Optionally define `restore(model, omni_ctx=None)` to undo any extra state
    attached outside `.forward`. Teardown automatically restores `.forward` and
    scalar/callable bindings across `OmniContext` components.
  - **Never mutate model weight or buffer tensors in place**, never dereference
    or pull layerwise-offloaded placeholder weights (meta or zero-storage /
    `torch.empty((1,))` GPU placeholders), and never strip `_forward_pre_hooks`
    or `_forward_hooks` installed by offload managers.

`omni_ctx` (`kiln.engine.patching.OmniContext`, also available via
`kiln.patches.current_omni_context(model)`) exposes live component handles when
present on the worker:
  - `omni_ctx.pipeline`: top-level diffusion/omni pipeline (`ComposedPipelineBase`
    on SGLang Diffusion or vLLM-Omni pipeline instance)
  - `omni_ctx.dit` / `omni_ctx.dit_variants`: DiT backbone(s) (e.g. `fl2va`, `ref2va`)
  - `omni_ctx.text_encoder`, `omni_ctx.video_vae`, `omni_ctx.audio_vae`
  - `omni_ctx.scheduler`, `omni_ctx.cache_backend`, `omni_ctx.offload_manager`
  - `omni_ctx.stage_id`, `omni_ctx.model_role`

Example of a modular, composable optimization using `kiln.patches`:

    from kiln.patches import kiln_patch, make_composite_forward

    # Set `KILN_ALLOW_LOSSY = True` ONLY when intentionally changing lossy
    # caching (Cache-DiT/TeaCache/TaylorSeer) or sparse attention schedules.
    KILN_TAGS = ["adaln", "dit"]

    @kiln_patch("fused_adaln", phase="denoise", targets=["DiTBlock.forward"])
    def patch_adaln(model, omni_ctx=None):
        dit = getattr(omni_ctx, "dit", None) or model
        for _, sub in dit.named_modules():
            if type(sub).__name__.endswith("DiTBlock"):
                ...  # attach fused forward without mutating weights or offload hooks

    make_forward, restore = make_composite_forward(globals())
"""
from __future__ import annotations

import types


def make_forward(model, omni_ctx=None):
    """Return the engine's baseline forward callable unchanged."""
    cls_forward = getattr(type(model), "forward", None)
    if callable(cls_forward):
        return types.MethodType(cls_forward, model)
    inst_forward = getattr(model, "forward", None)
    return inst_forward if callable(inst_forward) else None


def restore(model, omni_ctx=None) -> None:
    """No extra state attached outside `.forward`; nothing to restore."""
    return None


# Used only by the CPU mock engine (laptop dry-runs):
SPEEDUP = 1.0
