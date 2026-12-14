"""SGLang Diffusion (`sglang.multimodal_gen`) worker hot-reload controller and control-plane hooks.

Intercepts SGLang Diffusion's weight-update control plane (`update_weights_from_disk` /
`update_weights`) across all Sequence-Parallel (Ulysses / Ring / KV-gather) and TP ranks when
the model/weight path carries `KILN_RPC_PREFIX`, reusing the same zero-modification
`PYTHONPATH` + `sitecustomize` bootstrap pattern as `kiln.engine.sglang_ext` with
`KILN_SGLANG_DIFFUSION_HOOK=1`.

Candidate contract:
    def make_forward(model, omni_ctx=None) -> Callable | None
    def restore(model, omni_ctx=None) -> None     # optional, for state outside `.forward`
"""
from __future__ import annotations

import base64
import gc
import hashlib
import importlib
import importlib.abc
import importlib.util
import inspect
import io
import json
import linecache
import os
import sys
import tempfile
import time
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from kiln.patches import (
    PatchSpec,
    inspect_candidate_source,
    invoke_with_optional_context,
    patch_matches_stage,
)

from .patching import (
    OmniContext,
    attach_omni_context,
    detach_omni_context,
    is_offload_placeholder_tensor,
    restore_forwards,
    restore_omni_bindings,
    snapshot_forwards,
    snapshot_omni_bindings,
)
from .prebuild import ensure_extension_cache_env
from .sglang_ext import (
    KILN_RPC_PREFIX,
    _empty_cache,
    _reset_torch_compiler,
    _sync_device,
    all_sglang_baseline_valid,
    any_sglang_rebuilt,
    bootstrap_dir,
    decode_rpc,
    encode_rpc,
    max_rpc_timing,
    parse_rpc_message,
    unwrap_sglang_snapshot_manifest,
)

_TARGET_MODULES: frozenset[str] = frozenset(
    {
        "sglang.multimodal_gen.runtime.managers.scheduler",
        "sglang.multimodal_gen.runtime.managers.gpu_worker",
        "sglang.multimodal_gen.runtime.managers.worker",
        "sglang.multimodal_gen.runtime.managers.tokenizer_manager",
        "sglang.multimodal_gen.runtime.managers.weight_updater",
        "sglang.multimodal_gen.runtime.server_args",
        "sglang.multimodal_gen.runtime.server",
        "sglang.multimodal_gen.runtime.launch_server",
    }
)

_DIFFUSION_MODULE_PREFIX = "sglang.multimodal_gen."

# Explicitly excludes LLM `decode_cuda_graph_runner` / `prefill_cuda_graph_runner`.
_DIFFUSION_GRAPH_RUNNER_ATTRS: tuple[str, ...] = (
    "diffusion_cuda_graph_runner",
    "dit_cuda_graph_runner",
    "denoise_cuda_graph_runner",
    "cuda_graph_runner",
    "graph_runner",
)

_DIFFUSION_GRAPH_CONTAINER_ATTRS: tuple[str, ...] = (
    "graphs",
    "_graphs",
    "cuda_graphs",
    "_cuda_graphs",
    "denoise_graphs",
    "graph_buffers",
    "output_buffers",
    "_outputs",
    "_capture_inputs",
)

_DIFFUSION_CACHE_ATTRS: tuple[str, ...] = (
    "cache_dit",
    "cache_backend",
    "teacache",
    "tea_cache",
    "subblock",
    "subblock_cache",
    "sparse_attn_cache",
    "cache_manager",
    "cache_context",
    "cache_state",
)

_DIFFUSION_CLEARABLE_DICT_ATTRS: tuple[str, ...] = (
    "prompt_cache",
    "prompt_embeds_cache",
    "text_embed_cache",
    "exact_projection_cache",
    "reference_kv_cache",
    "residual_cache",
    "step_cache",
    "subblock_cache",
    "teacache_state",
    "cache_dit_state",
    "_cached_latents",
    "_cached_noise",
    "noise_cache",
)

_FRONTEND_CLASS_HINTS: tuple[str, ...] = (
    "TokenizerManager",
    "APIServer",
    "OpenAIServing",
    "Frontend",
    "Router",
)

_WEIGHT_UPDATE_METHODS: tuple[str, ...] = (
    "update_weights_from_disk",
    "update_weights",
)


# --------------------------------------------------------------------------- env & safety helpers
def bootstrap_diffusion_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an env dict that installs kiln's SGLang Diffusion import hook in spawned workers."""
    env = ensure_extension_cache_env(os.environ if base_env is None else base_env)
    bdir = str(bootstrap_dir())
    pkg_root = str(Path(__file__).resolve().parents[2])
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    parts: list[str] = []
    for p in (bdir, pkg_root, *existing):
        if p and p not in parts:
            parts.append(p)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["KILN_SGLANG_DIFFUSION_HOOK"] = "1"
    # Candidates may patch child `.forward` without changing Inductor cache keys.
    env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
    return env


def is_offload_or_dtensor(t: Any) -> bool:
    """Return True if `t` is a layerwise-offload placeholder, pinned offload stub, or DTensor.

    Strictly read-only on metadata: NEVER reads `.data`, `.cpu()`, `.numpy()`, `.to_local()`,
    `.full_tensor()`, or element values.
    """
    if t is None or isinstance(t, (int, float, bool, str, bytes, dict, list, tuple, set)):
        return False
    if is_offload_placeholder_tensor(t):
        return True
    cls = type(t)
    cls_name = getattr(cls, "__name__", "") or ""
    cls_mod = getattr(cls, "__module__", "") or ""
    if "DTensor" in cls_name or "DistributedTensor" in cls_name:
        return True
    if cls_mod.startswith("torch.distributed") and "tensor" in cls_mod.lower():
        return True
    inst_dict = getattr(t, "__dict__", None)
    if isinstance(inst_dict, dict):
        if any(k in inst_dict for k in ("_spec", "_local_tensor", "device_mesh", "_offload_placeholder")):
            return True
        if bool(inst_dict.get("_is_pinned_offload_buffer")) or bool(inst_dict.get("_dit_offloaded")):
            return True
    return False


def _unwrap_orig_mod(mod: Any) -> Any:
    """Unwrap `torch.compile` OptimizedModule wrapper without dereferencing any weights."""
    if mod is None:
        return None
    cur = mod
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        orig = getattr(cur, "_orig_mod", None)
        if orig is None or orig is cur:
            break
        cur = orig
    return cur


def _is_eager_runner(obj: Any, gr: Any) -> bool:
    if gr is None:
        return False
    eager = getattr(obj, "eager_runner", None)
    return (eager is not None and gr is eager) or type(gr).__name__ == "EagerRunner"


# --------------------------------------------------------------------------- serialization helpers
def _to_numpy_if_array_or_tensor(val: Any) -> np.ndarray | None:
    if isinstance(val, np.ndarray):
        return val
    if is_offload_or_dtensor(val):
        return None
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        try:
            t = val.detach().cpu()
            # bfloat16 tensors cannot convert directly to NumPy in older PyTorch builds.
            if hasattr(t, "dtype") and "bfloat16" in str(t.dtype):
                t = t.float()
            return np.asarray(t.numpy())
        except Exception:
            return None
    return None


def serialize_probe_value(val: Any) -> Any:
    """Convert tensors / NumPy arrays into JSON-safe `{"npy_b64": ...}` payloads."""
    arr = _to_numpy_if_array_or_tensor(val)
    if arr is not None:
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
        return {"npy_b64": base64.b64encode(buf.getvalue()).decode("ascii")}
    if isinstance(val, Mapping):
        return {str(k): serialize_probe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [serialize_probe_value(x) for x in val]
    if isinstance(val, (int, float, bool, str, type(None))):
        return val
    return str(val)


def deserialize_probe_value(val: Any) -> Any:
    """Decode `{"npy_b64": ...}` payloads produced by `serialize_probe_value` back into NumPy arrays."""
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, Mapping):
        if "npy_b64" in val and isinstance(val["npy_b64"], str):
            raw = base64.b64decode(val["npy_b64"].encode("ascii"))
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if "data" in val and "shape" in val:
            try:
                dtype = np.dtype(val.get("dtype", "float32"))
                arr = np.asarray(val["data"], dtype=dtype)
                return arr.reshape(tuple(int(d) for d in val["shape"]))
            except Exception:
                pass
        return {str(k): deserialize_probe_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [deserialize_probe_value(x) for x in val]
    return val


# --------------------------------------------------------------------------- pipeline & stage discovery
def _classify_stage_key(raw_key: str | None, stage_obj: Any) -> str:
    hay = f"{raw_key or ''}.{type(stage_obj).__name__}".lower()
    if any(tok in hay for tok in ("text_encod", "prompt_encod", "textencod")):
        return "text_encoding"
    if any(tok in hay for tok in ("denois", "dit_stage", "diffusion_stage", "sample_stage")):
        return "denoising"
    if any(tok in hay for tok in ("audio_decod", "audio_vae", "audiovae")):
        return "audio_decoding"
    if any(tok in hay for tok in ("decod", "vae_stage", "video_vae")):
        return "decoding"
    clean = (raw_key or type(stage_obj).__name__).strip().lower()
    return clean or "stage"


def _looks_like_runtime_scheduler(obj: Any) -> bool:
    if obj is None:
        return False
    return any(
        hasattr(obj, attr)
        for attr in ("gpu_worker", "worker", "tp_worker", "update_weights_from_disk", "update_weights")
    )


def _looks_like_noise_scheduler(obj: Any, runtime_scheduler: Any = None) -> bool:
    if obj is None or obj is runtime_scheduler:
        return False
    if _looks_like_runtime_scheduler(obj):
        return False
    return True


def _extract_rank_int(objs: list[Any], attrs: tuple[str, ...], default: int = 0) -> int:
    for obj in objs:
        if obj is None:
            continue
        for attr in attrs:
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
    return default


def _discover_diffusion_runtime(owner: Any) -> dict[str, Any]:
    """Walk an SGLang Diffusion Scheduler/GPUWorker/Pipeline and collect runtime components."""
    raw_sched = getattr(owner, "scheduler", None)
    scheduler_owner = raw_sched if _looks_like_runtime_scheduler(raw_sched) else owner

    worker = None
    for cand in (
        getattr(owner, "gpu_worker", None),
        getattr(owner, "worker", None),
        getattr(owner, "diffusion_worker", None),
        getattr(scheduler_owner, "gpu_worker", None),
        getattr(scheduler_owner, "worker", None),
        getattr(scheduler_owner, "diffusion_worker", None),
        owner,
    ):
        if cand is not None:
            worker = cand
            break

    # Unwrap thin overlap / client wrappers pointing to `.worker` or `.gpu_worker`.
    seen_w: set[int] = set()
    cur_w = worker
    while cur_w is not None and id(cur_w) not in seen_w:
        seen_w.add(id(cur_w))
        nxt = getattr(cur_w, "gpu_worker", None) or getattr(cur_w, "worker", None)
        if nxt is None or nxt is cur_w:
            break
        cur_w = nxt
    worker = cur_w

    model_runner = None
    for holder in (worker, owner, scheduler_owner):
        if holder is None:
            continue
        getter = getattr(holder, "get_model_runner", None)
        if callable(getter):
            try:
                mr = getter()
                if mr is not None:
                    model_runner = mr
                    break
            except Exception:
                pass
        mr = getattr(holder, "model_runner", None)
        if mr is not None:
            model_runner = mr
            break

    pipeline = None
    for holder in (worker, model_runner, owner, scheduler_owner):
        if holder is None:
            continue
        p = (
            getattr(holder, "pipeline", None)
            or getattr(holder, "composed_pipeline", None)
            or getattr(holder, "generator", None)
        )
        if p is not None and not hasattr(p, "manual_seed"):
            pipeline = p
            break
    if pipeline is None:
        for holder in (owner, worker):
            if holder is not None and (
                hasattr(holder, "stages")
                or hasattr(holder, "_stages")
                or isinstance(getattr(holder, "modules", None), Mapping)
                or hasattr(holder, "transformer")
                or hasattr(holder, "dit")
            ):
                pipeline = holder
                break

    server_args = None
    for holder in (worker, model_runner, pipeline, scheduler_owner, owner):
        if holder is None:
            continue
        sa = getattr(holder, "server_args", None) or getattr(holder, "fastvideo_args", None)
        if sa is not None:
            server_args = sa
            break

    stages: dict[str, Any] = {}
    stages_list: list[Any] = []
    seen_stage_ids: set[int] = set()

    def _add_stage(raw_key: str | None, st_obj: Any) -> None:
        if st_obj is None or id(st_obj) in seen_stage_ids:
            return
        seen_stage_ids.add(id(st_obj))
        skey = _classify_stage_key(raw_key, st_obj)
        if skey in stages:
            idx = 2
            while f"{skey}_{idx}" in stages:
                idx += 1
            skey = f"{skey}_{idx}"
        stages[skey] = st_obj
        stages_list.append(st_obj)

    for holder in (pipeline, worker, owner):
        if holder is None:
            continue
        for attr in ("stages", "_stages"):
            raw_st = getattr(holder, attr, None)
            if isinstance(raw_st, Mapping):
                for k, v in raw_st.items():
                    _add_stage(str(k), v)
            elif isinstance(raw_st, (list, tuple)):
                for v in raw_st:
                    _add_stage(None, v)
        for attr in (
            "text_encoding_stage",
            "denoising_stage",
            "decoding_stage",
            "audio_decoding_stage",
            "latent_preparation_stage",
        ):
            st_obj = getattr(holder, attr, None)
            if st_obj is not None:
                _add_stage(attr, st_obj)

    # Gather component dict (`ComposedPipelineBase.modules` or `.components`) without touching weights.
    comp_maps: list[Mapping[str, Any]] = []
    for holder in (pipeline, worker, owner, *stages_list):
        if holder is None:
            continue
        for attr in ("modules", "components"):
            val = getattr(holder, attr, None)
            if isinstance(val, Mapping):
                comp_maps.append(val)

    def _lookup_comp(names: tuple[str, ...]) -> Any:
        for cmap in comp_maps:
            for k in names:
                if k in cmap and cmap[k] is not None:
                    return cmap[k]
        for holder in (pipeline, *stages_list, worker, model_runner, owner):
            if holder is None:
                continue
            for k in names:
                val = getattr(holder, k, None)
                if val is not None:
                    return val
        return None

    dit = _unwrap_orig_mod(_lookup_comp(("dit", "transformer", "unet", "diffusion_model")))
    dit_variants: dict[str, Any] = {}
    for holder in (pipeline, *stages_list, worker, owner):
        if holder is None:
            continue
        raw_v = getattr(holder, "dit_variants", None) or getattr(holder, "transformers", None)
        if isinstance(raw_v, Mapping):
            for k, v in raw_v.items():
                if v is not None and str(k) not in dit_variants:
                    dit_variants[str(k)] = _unwrap_orig_mod(v)
    for var_key in ("transformer_2", "dit_2", "high_noise_transformer", "low_noise_transformer", "fl2va", "ref2va"):
        v = _lookup_comp((var_key,))
        if v is not None:
            uv = _unwrap_orig_mod(v)
            if uv is not dit and var_key not in dit_variants:
                dit_variants[var_key] = uv

    text_encoder = _unwrap_orig_mod(_lookup_comp(("text_encoder", "qwen_vl", "prompt_encoder", "text_encoder_1")))
    video_vae = _unwrap_orig_mod(_lookup_comp(("video_vae", "vae", "spatial_vae")))
    audio_vae = _unwrap_orig_mod(_lookup_comp(("audio_vae", "vocoder")))

    noise_scheduler = None
    for cmap in comp_maps:
        for k in ("scheduler", "noise_scheduler"):
            cand = cmap.get(k)
            if cand is not None and _looks_like_noise_scheduler(cand, scheduler_owner):
                noise_scheduler = cand
                break
        if noise_scheduler is not None:
            break
    if noise_scheduler is None:
        for holder in (pipeline, *stages_list, worker, model_runner):
            if holder is None:
                continue
            for k in ("noise_scheduler", "scheduler"):
                cand = getattr(holder, k, None)
                if cand is not None and _looks_like_noise_scheduler(cand, scheduler_owner):
                    noise_scheduler = cand
                    break
            if noise_scheduler is not None:
                break

    cache_dit = _lookup_comp(("cache_dit",))
    subblock = _lookup_comp(("subblock", "subblock_cache", "sparse_attn_cache"))
    cache_backend = _lookup_comp(("cache_backend", "cache_dit", "teacache", "tea_cache", "subblock", "cache_manager"))
    offload_manager = _lookup_comp(
        ("offload_manager", "layerwise_offload_manager", "dit_offload_manager", "cpu_offload_manager")
    )

    fallback_model = None
    if dit is None and not dit_variants and model_runner is not None:
        getter = getattr(model_runner, "get_model", None)
        try:
            fallback_model = _unwrap_orig_mod(getter() if callable(getter) else getattr(model_runner, "model", None))
        except Exception:
            fallback_model = _unwrap_orig_mod(getattr(model_runner, "model", None))
        if fallback_model is not None:
            dit = fallback_model

    rank_holders = [worker, model_runner, scheduler_owner, owner, pipeline, server_args]
    sp_rank = _extract_rank_int(rank_holders, ("sp_rank", "sequence_parallel_rank", "ulysses_rank", "ring_rank"), 0)
    tp_rank = _extract_rank_int(rank_holders, ("tp_rank", "tensor_parallel_rank"), 0)
    world_rank = _extract_rank_int(rank_holders, ("global_rank", "world_rank", "rank", "local_rank"), 0)
    stage_id = None
    for holder in rank_holders:
        if holder is None:
            continue
        sid = getattr(holder, "stage_id", None)
        if isinstance(sid, int) and not isinstance(sid, bool):
            stage_id = sid
            break

    return {
        "scheduler_owner": scheduler_owner,
        "worker": worker,
        "model_runner": model_runner,
        "pipeline": pipeline,
        "server_args": server_args,
        "stages": stages,
        "stages_list": stages_list,
        "dit": dit,
        "dit_variants": dit_variants,
        "text_encoder": text_encoder,
        "video_vae": video_vae,
        "audio_vae": audio_vae,
        "noise_scheduler": noise_scheduler,
        "cache_backend": cache_backend,
        "cache_dit": cache_dit,
        "subblock": subblock,
        "offload_manager": offload_manager,
        "sp_rank": sp_rank,
        "tp_rank": tp_rank,
        "world_rank": world_rank,
        "stage_id": stage_id,
    }


# --------------------------------------------------------------------------- cache / RNG / graph reset helpers
def _reset_cache_object(cache_obj: Any, seen: set[int]) -> int:
    """Reset a single diffusion cache object (Cache-DiT / TeaCache / SubBlock) safely."""
    if cache_obj is None or id(cache_obj) in seen:
        return 0
    seen.add(id(cache_obj))
    if isinstance(cache_obj, (dict, list, set)):
        cache_obj.clear()
        return 1
    for meth in ("reset_cache", "clear_cache", "reset_state", "invalidate", "reset", "clear"):
        fn = getattr(cache_obj, meth, None)
        if callable(fn):
            try:
                fn()
                return 1
            except TypeError:
                continue
            except Exception:
                return 0
    # Fallback: clear known step counters/buffers directly on a cache holder object.
    did = 0
    for attr in ("cache", "_cache", "residual_cache", "step_cache", "cached_outputs", "history", "states"):
        box = getattr(cache_obj, attr, None)
        if isinstance(box, (dict, list, set)):
            box.clear()
            did = 1
    for counter in ("cnt", "current_step", "step_idx", "step_counter"):
        if hasattr(cache_obj, counter) and isinstance(getattr(cache_obj, counter, None), int):
            try:
                setattr(cache_obj, counter, 0)
                did = 1
            except Exception:
                pass
    return did


def _reset_diffusion_caches(omni_ctx: OmniContext, stages_list: list[Any]) -> int:
    """Reset Cache-DiT, TeaCache, SubBlock, and transient prompt/step caches without touching offload buffers."""
    resets = 0
    seen_caches: set[int] = set()
    offload_id = id(omni_ctx.offload_manager) if omni_ctx.offload_manager is not None else None

    explicit_caches = [
        omni_ctx.cache_backend,
        omni_ctx.extra.get("cache_dit"),
        omni_ctx.extra.get("subblock"),
    ]
    for cobj in explicit_caches:
        if cobj is not None and id(cobj) != offload_id:
            resets += _reset_cache_object(cobj, seen_caches)

    owners: list[Any] = [
        omni_ctx.pipeline,
        omni_ctx.dit,
        *(omni_ctx.dit_variants.values() if isinstance(omni_ctx.dit_variants, dict) else ()),
        omni_ctx.text_encoder,
        omni_ctx.video_vae,
        omni_ctx.audio_vae,
        omni_ctx.scheduler,
        *stages_list,
    ]
    seen_owners: set[int] = set()
    for owner in owners:
        if owner is None or id(owner) in seen_owners or id(owner) == offload_id:
            continue
        seen_owners.add(id(owner))
        for meth in (
            "reset_cache",
            "clear_cache",
            "reset_teacache",
            "reset_cache_dit",
            "reset_subblock_cache",
            "invalidate_cache",
        ):
            fn = getattr(owner, meth, None)
            if callable(fn):
                try:
                    fn()
                    resets += 1
                except Exception:
                    pass
        for cattr in _DIFFUSION_CACHE_ATTRS:
            cobj = getattr(owner, cattr, None)
            if cobj is not None and id(cobj) != offload_id:
                resets += _reset_cache_object(cobj, seen_caches)
        for dattr in _DIFFUSION_CLEARABLE_DICT_ATTRS:
            box = getattr(owner, dattr, None)
            if isinstance(box, (dict, list, set)):
                box.clear()
                resets += 1

    # Also reset block-level SubBlock/TeaCache/Cache-DiT caches on DiT submodules without touching weights/hooks.
    for mod_root in (
        omni_ctx.dit,
        *(omni_ctx.dit_variants.values() if isinstance(omni_ctx.dit_variants, dict) else ()),
    ):
        if mod_root is None or not callable(getattr(mod_root, "named_modules", None)):
            continue
        for _, sub in mod_root.named_modules():
            if sub is None or id(sub) in seen_owners or id(sub) == offload_id:
                continue
            seen_owners.add(id(sub))
            for meth in ("reset_cache", "clear_cache", "reset_teacache", "reset_cache_dit", "reset_subblock_cache"):
                fn = getattr(sub, meth, None)
                if callable(fn):
                    try:
                        fn()
                        resets += 1
                    except Exception:
                        pass
            for cattr in _DIFFUSION_CACHE_ATTRS:
                cobj = getattr(sub, cattr, None)
                if cobj is not None and id(cobj) != offload_id:
                    resets += _reset_cache_object(cobj, seen_caches)
    return resets


def _reset_diffusion_rng(
    omni_ctx: OmniContext,
    stages_list: list[Any],
    *,
    seed: int | None = None,
) -> int:
    """Reset RNG / generator state on pipeline, stages, and (when `seed` is given) PyTorch."""
    resets = 0
    worker = omni_ctx.extra.get("worker")
    server_args = omni_ctx.extra.get("server_args")
    default_seed = seed
    if default_seed is None and server_args is not None:
        sa_seed = getattr(server_args, "seed", None)
        if isinstance(sa_seed, int) and not isinstance(sa_seed, bool):
            default_seed = sa_seed

    seen: set[int] = set()
    for obj in (omni_ctx.pipeline, worker, omni_ctx.scheduler, *stages_list):
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        for meth in ("reset_rng", "reset_generator", "reset_seed"):
            fn = getattr(obj, meth, None)
            if callable(fn):
                try:
                    sig = inspect.signature(fn)
                    if len(sig.parameters) >= 1 and default_seed is not None:
                        fn(int(default_seed))
                    else:
                        fn()
                    resets += 1
                except Exception:
                    pass
        for gattr in ("generator", "_generator"):
            gen = getattr(obj, gattr, None)
            if gen is not None and callable(getattr(gen, "manual_seed", None)):
                try:
                    gen.manual_seed(int(default_seed if default_seed is not None else 42))
                    resets += 1
                except Exception:
                    pass

    if seed is not None:
        try:
            import torch

            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            resets += 1
        except Exception:
            pass
    return resets


def _iter_graph_hosts(rt: dict[str, Any]) -> list[Any]:
    hosts: list[Any] = []
    seen: set[int] = set()
    candidates = [
        rt.get("worker"),
        rt.get("model_runner"),
        rt.get("pipeline"),
        *(rt.get("stages_list") or ()),
        rt.get("dit"),
        *((rt.get("dit_variants") or {}).values()),
    ]
    for obj in candidates:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            hosts.append(obj)
    return hosts


def _count_diffusion_graphs(rt: dict[str, Any]) -> int:
    total = 0
    seen_runners: set[int] = set()
    for host in _iter_graph_hosts(rt):
        for attr in _DIFFUSION_GRAPH_RUNNER_ATTRS:
            gr = getattr(host, attr, None)
            if gr is None or _is_eager_runner(host, gr) or id(gr) in seen_runners:
                continue
            seen_runners.add(id(gr))
            for target in (gr, getattr(gr, "backend", None)):
                if target is None:
                    continue
                for cattr in ("graphs", "_graphs", "cuda_graphs", "_cuda_graphs", "denoise_graphs"):
                    box = getattr(target, cattr, None)
                    if isinstance(box, (dict, list)):
                        total += len(box)
        for cattr in ("cuda_graphs", "denoise_graphs", "_cuda_graphs"):
            box = getattr(host, cattr, None)
            if isinstance(box, (dict, list)):
                total += len(box)
    return total


def _has_active_diffusion_graphs(rt: dict[str, Any]) -> bool:
    for host in _iter_graph_hosts(rt):
        for attr in _DIFFUSION_GRAPH_RUNNER_ATTRS:
            gr = getattr(host, attr, None)
            if gr is not None and not _is_eager_runner(host, gr):
                return True
        for cattr in ("cuda_graphs", "denoise_graphs", "_cuda_graphs"):
            box = getattr(host, cattr, None)
            if isinstance(box, (dict, list)) and len(box) > 0:
                return True
    return False


def _clear_graph_containers(target: Any) -> None:
    for cattr in _DIFFUSION_GRAPH_CONTAINER_ATTRS:
        box = getattr(target, cattr, None)
        if isinstance(box, (dict, list, set)):
            box.clear()


# --------------------------------------------------------------------------- HotReload controller
class SGLangDiffusionHotReloadController:
    """Attached lazily to each SGLang Diffusion Scheduler/GPUWorker rank for synchronized hot reload."""

    def __init__(self, owner: Any):
        self.owner = owner
        self._kiln_patched: list[tuple] | None = None
        self._kiln_omni_patched: list[tuple] | None = None
        self._kiln_module: types.ModuleType | None = None
        self._kiln_temp_path: Path | None = None
        self._kiln_dirty: bool = False
        self._kiln_baseline_graphs_valid: bool = True
        self._kiln_graphs_released: bool = False
        self._kiln_last_skipped_graph_rebuild: bool = False
        self._had_diffusion_graphs: bool = False
        self._graph_topology_recorded: bool = False
        self._kiln_snapshot_collector: Any = None
        self._kiln_snapshot_graph_restores: list[Any] = []
        self._kiln_profiler: Any = None
        self._kiln_profile_dir: Path | None = None
        self._cache_reset_count: int = 0
        self._rng_reset_count: int = 0

    def _build_omni_context(
        self,
        rt: dict[str, Any] | None = None,
        *,
        stage_override: str | None = None,
    ) -> tuple[OmniContext, Any, dict[str, Any]]:
        info = rt if rt is not None else _discover_diffusion_runtime(self.owner)
        model_role = stage_override.strip().lower() if isinstance(stage_override, str) and stage_override.strip() else None
        omni_ctx = OmniContext(
            engine="sglang_diffusion",
            pipeline=info["pipeline"],
            dit=info["dit"],
            dit_variants=dict(info["dit_variants"]),
            text_encoder=info["text_encoder"],
            video_vae=info["video_vae"],
            audio_vae=info["audio_vae"],
            scheduler=info["noise_scheduler"],
            cache_backend=info["cache_backend"],
            offload_manager=info["offload_manager"],
            stage_id=info["stage_id"],
            model_role=model_role,
            extra={
                "stages": dict(info["stages"]),
                "server_args": info["server_args"],
                "cache_dit": info["cache_dit"],
                "subblock": info["subblock"],
                "worker": info["worker"],
                "sp_rank": info["sp_rank"],
                "tp_rank": info["tp_rank"],
                "world_rank": info["world_rank"],
            },
        )
        primary = (
            omni_ctx.dit
            or (next(iter(omni_ctx.dit_variants.values()), None) if omni_ctx.dit_variants else None)
            or omni_ctx.pipeline
            or omni_ctx.text_encoder
            or omni_ctx.video_vae
            or omni_ctx.audio_vae
        )
        if primary is None:
            raise RuntimeError(
                f"Could not locate SGLang Diffusion pipeline or DiT model on {type(self.owner).__name__}"
            )
        return omni_ctx, primary, info

    def _all_snapshot_roots(self, omni_ctx: OmniContext, rt: dict[str, Any]) -> list[Any]:
        roots: list[Any] = []
        seen: set[int] = set()
        for obj in (
            omni_ctx.pipeline,
            omni_ctx.dit,
            *omni_ctx.dit_variants.values(),
            omni_ctx.text_encoder,
            omni_ctx.video_vae,
            omni_ctx.audio_vae,
            *(rt.get("stages_list") or ()),
            omni_ctx.cache_backend,
            rt.get("cache_dit"),
            rt.get("subblock"),
        ):
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj))
                roots.append(obj)
        return roots

    def _snapshot_all_omni_bindings(self, omni_ctx: OmniContext, rt: dict[str, Any]) -> list[tuple]:
        snaps = list(snapshot_omni_bindings(omni_ctx))
        covered = {
            id(x)
            for x in (
                omni_ctx.pipeline,
                omni_ctx.dit,
                *omni_ctx.dit_variants.values(),
                omni_ctx.text_encoder,
                omni_ctx.video_vae,
                omni_ctx.audio_vae,
                omni_ctx.scheduler,
                omni_ctx.cache_backend,
                omni_ctx.offload_manager,
            )
            if x is not None
        }
        extra_objs = [
            *(rt.get("stages_list") or ()),
            rt.get("cache_dit"),
            rt.get("subblock"),
        ]
        for obj in extra_objs:
            if obj is None or id(obj) in covered:
                continue
            covered.add(id(obj))
            snaps.extend(snapshot_omni_bindings(OmniContext(engine="sglang_diffusion", pipeline=obj)))
        return snaps

    def _record_graph_topology(self, rt: dict[str, Any]) -> None:
        active = _has_active_diffusion_graphs(rt)
        if not self._graph_topology_recorded or self._kiln_baseline_graphs_valid:
            self._had_diffusion_graphs = active
            self._graph_topology_recorded = True
        else:
            self._had_diffusion_graphs = self._had_diffusion_graphs or active

    def _can_skip_graph_rebuild(self, source: str | None, stage: str | None, rt: dict[str, Any]) -> bool:
        server_args = rt.get("server_args")
        if bool(getattr(server_args, "enforce_eager", False)) or bool(
            getattr(server_args, "disable_cuda_graph", False)
        ):
            return True
        if not self._had_diffusion_graphs:
            return True
        if not source:
            return False
        info = inspect_candidate_source(source)
        if not info.get("syntax_ok"):
            return False
        eff_phase = info.get("effective_phase", "all")
        if info.get("only_kiln_patches") and eff_phase in ("text_encode", "vae_decode", "audio_vae"):
            return True
        if stage and info.get("only_kiln_patches") and not patch_matches_stage(
            PatchSpec(name="_cand", phase=eff_phase), stage
        ):
            return True
        return False

    def dispatch(self, method: str, args: list, kwargs: dict):
        if method == "kiln_hot_reload":
            return self.kiln_hot_reload(*args, **kwargs)
        if method == "kiln_hot_reload_source":
            return self.kiln_hot_reload_source(*args, **kwargs)
        if method == "kiln_teardown":
            return self.kiln_teardown(*args, **kwargs)
        if method == "kiln_teardown_lazy":
            return self.kiln_teardown_lazy(*args, **kwargs)
        if method == "kiln_ensure_baseline":
            return self.kiln_ensure_baseline(*args, **kwargs)
        if method == "kiln_info":
            return self.kiln_info(*args, **kwargs)
        if method == "kiln_omni_probe":
            return self.kiln_omni_probe(*args, **kwargs)
        if method == "kiln_enable_snapshot_capture":
            return self.kiln_enable_snapshot_capture(*args, **kwargs)
        if method == "kiln_finish_snapshot_capture":
            return self.kiln_finish_snapshot_capture(*args, **kwargs)
        if method == "kiln_omni_profile_start":
            return self.kiln_omni_profile_start(*args, **kwargs)
        if method == "kiln_omni_profile_stop":
            return self.kiln_omni_profile_stop(*args, **kwargs)
        raise ValueError(f"Unknown kiln SGLang Diffusion RPC method: {method!r}")

    def _clear_stage_attr(self, model: Any) -> None:
        if model is not None and hasattr(model, "_kiln_stage"):
            try:
                delattr(model, "_kiln_stage")
            except Exception:
                pass

    def _release_diffusion_graphs(self, rt: dict[str, Any], omni_ctx: OmniContext) -> None:
        """Invalidate diffusion CUDA graphs (never touching LLM decode_cuda_graph_runner) & reset caches/compile."""
        self._record_graph_topology(rt)
        _sync_device()

        self._cache_reset_count += _reset_diffusion_caches(omni_ctx, rt.get("stages_list") or [])
        self._rng_reset_count += _reset_diffusion_rng(omni_ctx, rt.get("stages_list") or [])

        for host in _iter_graph_hosts(rt):
            for meth in (
                "invalidate_cuda_graphs",
                "invalidate_denoise_graphs",
                "release_cuda_graphs",
                "clear_cuda_graphs",
                "reset_cuda_graphs",
            ):
                fn = getattr(host, meth, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            for attr in _DIFFUSION_GRAPH_RUNNER_ATTRS:
                gr = getattr(host, attr, None)
                if gr is None or _is_eager_runner(host, gr):
                    continue
                backend = getattr(gr, "backend", None)
                if backend is not None:
                    cleanup = getattr(backend, "cleanup", None)
                    if callable(cleanup):
                        try:
                            cleanup()
                        except Exception:
                            pass
                    _clear_graph_containers(backend)
                _clear_graph_containers(gr)
                for teardown_name in ("destroy", "cleanup", "reset"):
                    fn = getattr(gr, teardown_name, None)
                    if callable(fn):
                        try:
                            fn()
                            break
                        except Exception:
                            pass
                try:
                    setattr(host, attr, None)
                except Exception:
                    pass
            for cattr in ("cuda_graphs", "denoise_graphs", "_cuda_graphs"):
                box = getattr(host, cattr, None)
                if isinstance(box, (dict, list, set)):
                    box.clear()

        _reset_torch_compiler()
        gc.collect()
        _sync_device()
        _empty_cache()
        self._kiln_graphs_released = True

    def _recapture_diffusion_graphs(self, rt: dict[str, Any]) -> None:
        if not self._had_diffusion_graphs:
            self._kiln_graphs_released = False
            return
        server_args = rt.get("server_args")
        if bool(getattr(server_args, "enforce_eager", False)) or bool(
            getattr(server_args, "disable_cuda_graph", False)
        ):
            self._kiln_graphs_released = False
            return
        for host in _iter_graph_hosts(rt):
            for meth in (
                "init_diffusion_cuda_graphs",
                "capture_denoise_graphs",
                "recapture_cuda_graphs",
                "capture_cuda_graphs",
                "init_cuda_graphs",
            ):
                fn = getattr(host, meth, None)
                if callable(fn):
                    fn()
                    break
        _sync_device()
        self._kiln_graphs_released = False

    def _rebuild_diffusion_graphs(self, rt: dict[str, Any], omni_ctx: OmniContext) -> None:
        self._release_diffusion_graphs(rt, omni_ctx)
        self._recapture_diffusion_graphs(rt)

    def _rebuild_baseline(self) -> None:
        try:
            omni_ctx, _, rt = self._build_omni_context()
            self._rebuild_diffusion_graphs(rt, omni_ctx)
            self._kiln_baseline_graphs_valid = True
        except Exception as exc:
            self._kiln_dirty = True
            raise RuntimeError("Kiln diffusion baseline graph rebuild failed; restart the engine") from exc

    def _install_from_path(
        self,
        path: str,
        *,
        stage: str | None = None,
        temp_path: Path | None = None,
        source_text: str | None = None,
    ) -> float:
        t0 = time.perf_counter()
        if self._kiln_dirty:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise RuntimeError("Kiln diffusion candidate rollback failed; restart the engine")
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            self.kiln_teardown_lazy()

        omni_ctx, primary_model, rt = self._build_omni_context(stage_override=stage)

        linecache.checkcache(path)
        importlib.invalidate_caches()
        name = f"kiln_sglang_diff_candidate_{abs(hash((path, t0)))}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise ImportError(f"Cannot load candidate module from {path}")
        mod = importlib.util.module_from_spec(spec)

        self._record_graph_topology(rt)
        src = source_text
        if src is None:
            p_obj = Path(path)
            if p_obj.is_file():
                src = p_obj.read_text(encoding="utf-8")

        skip_graph_rebuild = self._can_skip_graph_rebuild(src, stage, rt)
        if skip_graph_rebuild and self._had_diffusion_graphs and not self._kiln_baseline_graphs_valid:
            try:
                self._rebuild_baseline()
            except Exception:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
                raise

        roots = self._all_snapshot_roots(omni_ctx, rt)
        self._kiln_patched = snapshot_forwards(primary_model, *roots)
        self._kiln_omni_patched = self._snapshot_all_omni_bindings(omni_ctx, rt)
        self._kiln_module = mod
        self._kiln_temp_path = temp_path

        attach_omni_context(primary_model, omni_ctx)
        if omni_ctx.model_role:
            try:
                primary_model._kiln_stage = omni_ctx.model_role
            except Exception:
                pass
        sys.modules[name] = mod

        rebuild_started = False
        had_stage_env = "KILN_DIFFUSION_STAGE" in os.environ
        prev_stage_env = os.environ.get("KILN_DIFFUSION_STAGE")
        try:
            if omni_ctx.model_role:
                os.environ["KILN_DIFFUSION_STAGE"] = omni_ctx.model_role
            try:
                spec.loader.exec_module(mod)
                new_fwd = invoke_with_optional_context(mod.make_forward, primary_model, omni_ctx)
                if new_fwd is not None:
                    primary_model.forward = new_fwd
            finally:
                if had_stage_env and prev_stage_env is not None:
                    os.environ["KILN_DIFFUSION_STAGE"] = prev_stage_env
                else:
                    os.environ.pop("KILN_DIFFUSION_STAGE", None)

            if skip_graph_rebuild:
                self._kiln_last_skipped_graph_rebuild = True
                self._cache_reset_count += _reset_diffusion_caches(omni_ctx, rt.get("stages_list") or [])
                self._rng_reset_count += _reset_diffusion_rng(omni_ctx, rt.get("stages_list") or [])
                _reset_torch_compiler()
            else:
                self._kiln_last_skipped_graph_rebuild = False
                rebuild_started = True
                self._kiln_baseline_graphs_valid = False
                self._rebuild_diffusion_graphs(rt, omni_ctx)
        except Exception:
            self._restore_baseline(rebuild=rebuild_started)
            raise
        return time.perf_counter() - t0

    def kiln_hot_reload(self, path: str, stage: str | None = None) -> float:
        """Install candidate `path`, reset diffusion caches/compile/graphs, and return seconds taken."""
        return self._install_from_path(path, stage=stage)

    def kiln_hot_reload_source(
        self, source: str, label: str = "candidate.py", stage: str | None = None
    ) -> float:
        """Materialize inline `source` to local temp file (for `@triton.jit`) and hot-reload."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Candidate source must be a non-empty string")
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            self.kiln_teardown_lazy()
        sha = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
        safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in Path(label).stem) or "cand"
        tmp_path = Path(tempfile.gettempdir()) / f"kiln_sgl_diff_{os.getpid()}_{safe_stem}_{sha}.py"
        tmp_path.write_text(source, encoding="utf-8")
        return self._install_from_path(
            str(tmp_path), stage=stage, temp_path=tmp_path, source_text=source
        )

    def kiln_teardown_lazy(self) -> dict[str, Any]:
        """Restore baseline bindings and release candidate graphs without recapturing baseline graphs."""
        t0 = time.perf_counter()
        if self._kiln_dirty:
            raise RuntimeError("Kiln diffusion candidate rollback failed; restart the engine")
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            self._restore_baseline(rebuild=False, release_if_invalid=True)
        return {
            "secs": time.perf_counter() - t0,
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
        }

    def kiln_ensure_baseline(self) -> dict[str, Any]:
        """Ensure baseline bindings, caches, and (if active) diffusion CUDA graphs are restored."""
        t0 = time.perf_counter()
        if self._kiln_dirty:
            raise RuntimeError("Kiln diffusion candidate rollback failed; restart the engine")
        rebuilt = False
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            need_rebuild = not self._kiln_baseline_graphs_valid
            self._restore_baseline(rebuild=need_rebuild)
            rebuilt = need_rebuild
        elif not self._kiln_baseline_graphs_valid:
            self._rebuild_baseline()
            rebuilt = True
        return {
            "secs": time.perf_counter() - t0,
            "rebuilt": rebuilt,
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
        }

    def kiln_teardown(self) -> float:
        """Restore baseline bindings across all diffusion components and ensure baseline graphs."""
        return float(self.kiln_ensure_baseline()["secs"])

    def _restore_baseline(self, rebuild: bool, *, release_if_invalid: bool = False) -> None:
        mod = self._kiln_module
        temp_path = self._kiln_temp_path
        primary_model = None
        try:
            omni_ctx, primary_model, rt = self._build_omni_context()
            try:
                if mod is not None and hasattr(mod, "restore"):
                    invoke_with_optional_context(mod.restore, primary_model, omni_ctx)
            finally:
                restore_omni_bindings(self._kiln_omni_patched)
                restore_forwards(self._kiln_patched)
            if rebuild:
                self._rebuild_diffusion_graphs(rt, omni_ctx)
                self._kiln_baseline_graphs_valid = True
            elif release_if_invalid and not self._kiln_baseline_graphs_valid and not self._kiln_graphs_released:
                self._release_diffusion_graphs(rt, omni_ctx)
            else:
                self._cache_reset_count += _reset_diffusion_caches(omni_ctx, rt.get("stages_list") or [])
                self._rng_reset_count += _reset_diffusion_rng(omni_ctx, rt.get("stages_list") or [])
                _reset_torch_compiler()
        except Exception as exc:
            self._kiln_dirty = True
            raise RuntimeError("Kiln diffusion candidate rollback failed; restart the engine") from exc
        finally:
            detach_omni_context(primary_model)
            self._clear_stage_attr(primary_model)
            if mod is not None:
                linecache.cache.pop(getattr(mod, "__file__", None), None)
                sys.modules.pop(mod.__name__, None)
            if temp_path is not None:
                linecache.cache.pop(str(temp_path), None)
                temp_path.unlink(missing_ok=True)
            self._kiln_module = None
            self._kiln_temp_path = None
            self._kiln_patched = None
            self._kiln_omni_patched = None

    def kiln_info(self) -> dict[str, Any]:
        omni_ctx, primary_model, rt = self._build_omni_context()
        sa = rt.get("server_args")
        components = [
            name
            for name, obj in (
                ("dit", omni_ctx.dit),
                ("text_encoder", omni_ctx.text_encoder),
                ("video_vae", omni_ctx.video_vae),
                ("audio_vae", omni_ctx.audio_vae),
                ("scheduler", omni_ctx.scheduler),
                ("cache_backend", omni_ctx.cache_backend),
                ("offload_manager", omni_ctx.offload_manager),
            )
            if obj is not None
        ]
        return {
            "engine": "sglang_diffusion",
            "model_cls": type(primary_model).__name__,
            "pipeline_cls": type(omni_ctx.pipeline).__name__ if omni_ctx.pipeline is not None else None,
            "components": components,
            "stages": sorted(rt["stages"].keys()),
            "dit_variants": sorted(omni_ctx.dit_variants.keys()),
            "has_offload": omni_ctx.offload_manager is not None
            or bool(getattr(sa, "dit_layerwise_offload", False))
            or bool(getattr(sa, "dit_cpu_offload", False)),
            "has_cache_backend": omni_ctx.cache_backend is not None,
            "num_graphs": _count_diffusion_graphs(rt),
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
            "last_skipped_graph_rebuild": self._kiln_last_skipped_graph_rebuild,
            "dirty": self._kiln_dirty,
            "sp_rank": rt["sp_rank"],
            "tp_rank": rt["tp_rank"],
            "world_rank": rt["world_rank"],
            "sp_degree": getattr(sa, "sp_degree", None),
            "ulysses_degree": getattr(sa, "ulysses_degree", None),
            "ring_degree": getattr(sa, "ring_degree", None),
            "kv_gather_degree": getattr(sa, "kv_gather_degree", None),
            "tp_size": getattr(sa, "tp_size", None),
            "performance_mode": getattr(sa, "performance_mode", None),
            "cache_resets": self._cache_reset_count,
            "rng_resets": self._rng_reset_count,
        }

    def kiln_omni_probe(
        self,
        request_json: str | dict | None = None,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic seeded worker-side probe when the pipeline exposes a probe callable."""
        omni_ctx, _, rt = self._build_omni_context()
        if isinstance(request_json, str) and request_json.strip():
            req_data = json.loads(request_json)
        elif isinstance(request_json, Mapping):
            req_data = dict(request_json)
        else:
            req_data = {}

        eff_seed = int(seed)
        eff_steps = int(steps) if steps is not None else req_data.get("num_inference_steps")

        self._cache_reset_count += _reset_diffusion_caches(omni_ctx, rt.get("stages_list") or [])
        self._rng_reset_count += _reset_diffusion_rng(omni_ctx, rt.get("stages_list") or [], seed=eff_seed)

        base_controls: dict[str, Any] = {
            "task": str(req_data.get("task") or "fl2va"),
            "seed": eff_seed,
        }
        for key in ("width", "height", "num_frames", "fps"):
            if req_data.get(key) is not None:
                base_controls[key] = int(req_data[key])
        if eff_steps is not None:
            base_controls["steps"] = int(eff_steps)

        probe_fn = None
        for holder in (omni_ctx.pipeline, rt.get("worker"), rt.get("model_runner")):
            if holder is None:
                continue
            for attr in ("kiln_probe", "probe", "run_probe"):
                cand = getattr(holder, attr, None)
                if callable(cand):
                    probe_fn = cand
                    break
            if probe_fn is not None:
                break

        if probe_fn is None:
            return {"supported": False, "controls": base_controls}

        t0 = time.perf_counter()
        raw = probe_fn(req_data, seed=eff_seed, steps=eff_steps)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(raw, Mapping):
            return {"supported": False, "controls": base_controls}

        out: dict[str, Any] = {
            "supported": True,
            "controls": {**base_controls, **(dict(raw["controls"]) if isinstance(raw.get("controls"), Mapping) else {})},
            "stage_ms": dict(raw["stage_ms"]) if isinstance(raw.get("stage_ms"), Mapping) else {"e2e": elapsed_ms},
        }
        for key in ("latents", "video_frames", "audio"):
            if raw.get(key) is not None:
                out[key] = serialize_probe_value(raw[key])
        if raw.get("media_contract") is not None:
            mc = raw["media_contract"]
            if hasattr(mc, "__dict__"):
                out["media_contract"] = dict(mc.__dict__)
            elif isinstance(mc, Mapping):
                out["media_contract"] = dict(mc)
        return out

    # ---------------------------------------------------------------- snapshot capture
    def _restore_snapshot_graph_guards(self) -> None:
        restores = list(self._kiln_snapshot_graph_restores)
        self._kiln_snapshot_graph_restores.clear()
        for fn in reversed(restores):
            try:
                fn()
            except Exception:
                pass

    def _install_snapshot_graph_guards(self, rt: dict[str, Any]) -> None:
        """Temporarily bypass diffusion CUDA Graph replay uniformly across ALL SP/TP ranks."""
        self._restore_snapshot_graph_guards()
        shadowed: set[tuple[int, str]] = set()

        def _shadow_attr(obj: Any, attr: str, new_val: Any) -> None:
            key = (id(obj), attr)
            if obj is None or key in shadowed:
                return
            inst_dict = getattr(obj, "__dict__", None)
            had_inst = isinstance(inst_dict, dict) and attr in inst_dict
            old_val = inst_dict[attr] if had_inst else getattr(obj, attr, None)
            try:
                setattr(obj, attr, new_val)
            except Exception:
                return
            shadowed.add(key)

            def _undo(_obj=obj, _attr=attr, _had=had_inst, _old=old_val) -> None:
                if _had:
                    setattr(_obj, _attr, _old)
                else:
                    try:
                        delattr(_obj, _attr)
                    except Exception:
                        setattr(_obj, _attr, _old)

            self._kiln_snapshot_graph_restores.append(_undo)

        def _always_false(*_a, **_kw) -> bool:
            return False

        sa = rt.get("server_args")
        if sa is not None:
            for flag in ("disable_cuda_graph", "enforce_eager"):
                if hasattr(sa, flag):
                    _shadow_attr(sa, flag, True)

        for host in _iter_graph_hosts(rt):
            for meth in ("can_run_cuda_graph", "can_run_denoise_graph"):
                if callable(getattr(host, meth, None)):
                    _shadow_attr(host, meth, _always_false)
            for gattr in _DIFFUSION_GRAPH_RUNNER_ATTRS:
                gr = getattr(host, gattr, None)
                if gr is None:
                    continue
                for meth in ("can_run", "can_run_cuda_graph"):
                    if callable(getattr(gr, meth, None)):
                        _shadow_attr(gr, meth, _always_false)

    def kiln_enable_snapshot_capture(
        self,
        snapshot_dir: str,
        m_buckets: Any = None,
        max_snapshot_mb: float = 256.0,
    ) -> dict[str, Any]:
        from kiln.micro.snapshots import DIFFUSION_SEQ_BUCKETS, SnapshotCollector

        omni_ctx, primary_model, rt = self._build_omni_context()
        # Keep eager-mode guard uniform across ALL SP/TP ranks so collectives never diverge.
        self._install_snapshot_graph_guards(rt)

        world_rank = rt["world_rank"]
        sp_rank = rt["sp_rank"]
        tp_rank = rt["tp_rank"]
        if world_rank not in (0, None) or sp_rank not in (0, None) or tp_rank not in (0, None):
            return {
                "rank": world_rank,
                "sp_rank": sp_rank,
                "tp_rank": tp_rank,
                "skipped": True,
                "eager_guard": True,
            }

        if self._kiln_snapshot_collector is not None:
            self._kiln_snapshot_collector.close()

        if isinstance(m_buckets, str):
            buckets = [int(x) for x in json.loads(m_buckets)]
        elif m_buckets is not None:
            buckets = [int(x) for x in m_buckets]
        else:
            buckets = list(DIFFUSION_SEQ_BUCKETS)

        components: dict[str, Any] = {}
        if omni_ctx.dit is not None:
            components["dit"] = omni_ctx.dit
        for vname, vmod in omni_ctx.dit_variants.items():
            if vmod is not None and vmod is not omni_ctx.dit:
                components[f"dit_{vname}"] = vmod
        if omni_ctx.text_encoder is not None:
            components["text_encoder"] = omni_ctx.text_encoder
        if omni_ctx.video_vae is not None:
            components["video_vae"] = omni_ctx.video_vae
        if omni_ctx.audio_vae is not None:
            components["audio_vae"] = omni_ctx.audio_vae
        if not components and primary_model is not None:
            components["pipeline"] = primary_model

        collector = SnapshotCollector(
            snapshot_dir,
            m_buckets=buckets or list(DIFFUSION_SEQ_BUCKETS),
            max_snapshot_mb=float(max_snapshot_mb),
        )
        attached = collector.attach_components(components)
        self._kiln_snapshot_collector = collector
        return {
            "rank": 0,
            "sp_rank": 0,
            "tp_rank": 0,
            "attached": attached,
            "m_buckets": list(collector.m_buckets),
            "eager_guard": True,
        }

    def kiln_finish_snapshot_capture(self) -> dict[str, Any]:
        collector = self._kiln_snapshot_collector
        self._kiln_snapshot_collector = None
        try:
            if collector is None:
                return {"skipped": True, "snapshots": []}
            return collector.close()
        finally:
            self._restore_snapshot_graph_guards()

    # ---------------------------------------------------------------- worker-side profiler fallback
    def kiln_omni_profile_start(self, trace_dir: str) -> dict[str, Any]:
        rt = _discover_diffusion_runtime(self.owner)
        if rt["world_rank"] not in (0, None) or rt["sp_rank"] not in (0, None) or rt["tp_rank"] not in (0, None):
            return {"ok": True, "skipped": True, "rank": rt["world_rank"]}
        out_dir = Path(trace_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self._kiln_profile_dir = out_dir
        if self._kiln_profiler is not None:
            try:
                self._kiln_profiler.__exit__(None, None, None)
            except Exception:
                pass
            self._kiln_profiler = None
        try:
            import torch
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if hasattr(ProfilerActivity, "CUDA") and torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)
            prof = profile(activities=activities, record_shapes=False)
            prof.__enter__()
            self._kiln_profiler = prof
            return {"ok": True, "trace_dir": str(out_dir)}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def kiln_omni_profile_stop(self) -> dict[str, Any]:
        prof = self._kiln_profiler
        out_dir = self._kiln_profile_dir
        self._kiln_profiler = None
        self._kiln_profile_dir = None
        if prof is None:
            return {"ok": True, "skipped": True, "trace_path": None}
        try:
            prof.__exit__(None, None, None)
            if out_dir is None:
                return {"ok": True, "trace_path": None}
            out_dir.mkdir(parents=True, exist_ok=True)
            trace_path = out_dir / f"sglang_diffusion_{os.getpid()}_{int(time.time() * 1000)}.trace.json"
            prof.export_chrome_trace(str(trace_path))
            return {"ok": True, "trace_path": str(trace_path)}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- SGLang Diffusion class patches
def _make_diffusion_update_output(success: bool, message: str):
    for mod_name, cls_name in (
        ("sglang.multimodal_gen.runtime.managers.io_struct", "UpdateWeightFromDiskReqOutput"),
        ("sglang.srt.managers.io_struct", "UpdateWeightFromDiskReqOutput"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                sig = inspect.signature(cls)
                kwargs: dict[str, Any] = {"success": success, "message": message}
                if "num_paused_requests" in sig.parameters:
                    kwargs["num_paused_requests"] = 0
                return cls(**kwargs)
        except Exception:
            continue
    return types.SimpleNamespace(success=success, message=message, num_paused_requests=0)


_DIFFUSION_CONTROLLERS_BY_ID: dict[int, tuple[object, SGLangDiffusionHotReloadController]] = {}


def _get_diffusion_controller(owner: object) -> SGLangDiffusionHotReloadController:
    key = id(owner)
    entry = _DIFFUSION_CONTROLLERS_BY_ID.get(key)
    if entry is not None and entry[0] is owner:
        return entry[1]
    ctrl = SGLangDiffusionHotReloadController(owner)
    _DIFFUSION_CONTROLLERS_BY_ID[key] = (owner, ctrl)
    return ctrl


def _extract_rpc_from_call(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict | None:
    for key in ("model_path", "weight_path", "weights_path", "path"):
        if key in kwargs:
            rpc = decode_rpc(kwargs[key])
            if rpc is not None:
                return rpc
    for key in ("recv_req", "req", "obj", "request"):
        if key in kwargs:
            val = kwargs[key]
            rpc = _extract_rpc_from_obj(val)
            if rpc is not None:
                return rpc
    for arg in args:
        rpc = _extract_rpc_from_obj(arg)
        if rpc is not None:
            return rpc
    return None


def _extract_rpc_from_obj(obj: Any) -> dict | None:
    if isinstance(obj, str):
        return decode_rpc(obj)
    if isinstance(obj, Mapping):
        for key in ("model_path", "weight_path", "weights_path", "path"):
            rpc = decode_rpc(obj.get(key))
            if rpc is not None:
                return rpc
        return None
    for attr in ("model_path", "weight_path", "weights_path", "path"):
        rpc = decode_rpc(getattr(obj, attr, None))
        if rpc is not None:
            return rpc
    return None


def patch_diffusion_worker_cls(cls: type) -> None:
    """Wrap `update_weights_from_disk` and/or `update_weights` on a diffusion scheduler/worker class."""
    if cls.__dict__.get("_kiln_diffusion_hooked", False):
        return
    patched_any = False
    for meth_name in _WEIGHT_UPDATE_METHODS:
        orig = getattr(cls, meth_name, None)
        if orig is None or not callable(orig) or getattr(orig, "_kiln_diffusion_wrapper", False):
            continue

        def _make_wrapper(_orig):
            if inspect.iscoroutinefunction(_orig):
                async def _kiln_async_update(self, *args, **kwargs):
                    rpc = _extract_rpc_from_call(args, kwargs)
                    if rpc is None:
                        return await _orig(self, *args, **kwargs)
                    return _run_diffusion_rpc(self, rpc)

                _kiln_async_update._kiln_diffusion_wrapper = True
                return _kiln_async_update

            def _kiln_sync_update(self, *args, **kwargs):
                rpc = _extract_rpc_from_call(args, kwargs)
                if rpc is None:
                    return _orig(self, *args, **kwargs)
                return _run_diffusion_rpc(self, rpc)

            _kiln_sync_update._kiln_diffusion_wrapper = True
            return _kiln_sync_update

        setattr(cls, meth_name, _make_wrapper(orig))
        patched_any = True

    if patched_any:
        cls._kiln_diffusion_hooked = True


def _run_diffusion_rpc(owner: Any, rpc: dict) -> Any:
    try:
        for holder in (getattr(owner, "scheduler", None), owner):
            if holder is None:
                continue
            for wait_attr in ("wait_for_launched_forward", "wait_for_idle"):
                wait_fn = getattr(holder, wait_attr, None)
                if callable(wait_fn):
                    wait_fn()
                    break
        ctrl = _get_diffusion_controller(owner)
        res = ctrl.dispatch(rpc["method"], rpc.get("args", []), rpc.get("kwargs", {}))
        return _make_diffusion_update_output(True, json.dumps({"ok": True, "result": res}))
    except Exception as exc:
        return _make_diffusion_update_output(False, f"{type(exc).__name__}: {exc}")


def patch_diffusion_frontend_cls(cls: type) -> None:
    """Preserve `model_path` / `server_args.model_path` on frontend managers forwarding Kiln RPCs."""
    if cls.__dict__.get("_kiln_diffusion_hooked", False):
        return
    patched_any = False

    orig_update_info = getattr(cls, "_update_model_path_info", None)
    if callable(orig_update_info) and not getattr(orig_update_info, "_kiln_diffusion_wrapper", False):
        def _kiln_update_model_path_info(self, model_path: str, *args, **kwargs):
            if decode_rpc(model_path) is not None:
                return None
            return orig_update_info(self, model_path, *args, **kwargs)

        _kiln_update_model_path_info._kiln_diffusion_wrapper = True
        cls._update_model_path_info = _kiln_update_model_path_info

    def _snapshot_paths(mgr: Any):
        sa = getattr(mgr, "server_args", None)
        return (
            sa,
            getattr(sa, "model_path", None) if sa is not None else None,
            getattr(mgr, "model_path", None),
            getattr(mgr, "served_model_name", None),
        )

    def _restore_paths(mgr: Any, snap: tuple) -> None:
        sa, orig_sa_path, orig_mgr_path, orig_served_name = snap
        if sa is not None and orig_sa_path is not None and getattr(sa, "model_path", None) != orig_sa_path:
            sa.model_path = orig_sa_path
        if orig_mgr_path is not None and getattr(mgr, "model_path", None) != orig_mgr_path:
            mgr.model_path = orig_mgr_path
        if orig_served_name is not None and getattr(mgr, "served_model_name", None) != orig_served_name:
            mgr.served_model_name = orig_served_name

    for meth_name in _WEIGHT_UPDATE_METHODS:
        orig = getattr(cls, meth_name, None)
        if orig is None or not callable(orig) or getattr(orig, "_kiln_diffusion_wrapper", False):
            continue

        def _make_wrapper(_orig):
            if inspect.iscoroutinefunction(_orig):
                async def _kiln_async_fwd(self, *args, **kwargs):
                    if _extract_rpc_from_call(args, kwargs) is None:
                        return await _orig(self, *args, **kwargs)
                    snap = _snapshot_paths(self)
                    try:
                        return await _orig(self, *args, **kwargs)
                    finally:
                        _restore_paths(self, snap)

                _kiln_async_fwd._kiln_diffusion_wrapper = True
                return _kiln_async_fwd

            def _kiln_sync_fwd(self, *args, **kwargs):
                if _extract_rpc_from_call(args, kwargs) is None:
                    return _orig(self, *args, **kwargs)
                snap = _snapshot_paths(self)
                try:
                    return _orig(self, *args, **kwargs)
                finally:
                    _restore_paths(self, snap)

            _kiln_sync_fwd._kiln_diffusion_wrapper = True
            return _kiln_sync_fwd

        setattr(cls, meth_name, _make_wrapper(orig))
        patched_any = True

    if patched_any:
        cls._kiln_diffusion_hooked = True


def _is_frontend_cls(module_name: str, cls: type) -> bool:
    if module_name.endswith(".tokenizer_manager") or ".entrypoints." in module_name:
        return True
    cname = getattr(cls, "__name__", "")
    return any(hint in cname for hint in _FRONTEND_CLASS_HINTS)


def patch_diffusion_module(module: types.ModuleType) -> int:
    """Inspect a loaded `sglang.multimodal_gen` module and hook diffusion weight-update classes."""
    name = getattr(module, "__name__", "")
    if not name or (name not in _TARGET_MODULES and not name.startswith(_DIFFUSION_MODULE_PREFIX)):
        return 0
    patched = 0
    for obj in list(vars(module).values()):
        if not inspect.isclass(obj):
            continue
        if getattr(obj, "__module__", None) != name and name not in _TARGET_MODULES:
            continue
        if not any(callable(getattr(obj, m, None)) for m in _WEIGHT_UPDATE_METHODS):
            continue
        if obj.__dict__.get("_kiln_diffusion_hooked", False):
            continue
        if _is_frontend_cls(name, obj):
            patch_diffusion_frontend_cls(obj)
        else:
            patch_diffusion_worker_cls(obj)
        if obj.__dict__.get("_kiln_diffusion_hooked", False):
            patched += 1
    return patched


class _PostImportDiffusionLoader(importlib.abc.Loader):
    def __init__(self, orig_loader):
        self._orig = orig_loader

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        patch_diffusion_module(module)


class _KilnSGLangDiffusionImportHook(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._active: set[str] = set()

    def _matches(self, fullname: str) -> bool:
        return fullname in _TARGET_MODULES or fullname.startswith(_DIFFUSION_MODULE_PREFIX)

    def find_spec(self, fullname, path, target=None):
        if not self._matches(fullname) or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportDiffusionLoader(spec.loader)
                    return spec
            return None
        finally:
            self._active.discard(fullname)


def install_sglang_diffusion_hooks() -> None:
    """Install kiln's SGLang Diffusion scheduler/worker hooks (idempotent)."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name in _TARGET_MODULES or mod_name.startswith(_DIFFUSION_MODULE_PREFIX):
            patch_diffusion_module(mod)
    if not any(isinstance(f, _KilnSGLangDiffusionImportHook) for f in sys.meta_path):
        sys.meta_path.insert(0, _KilnSGLangDiffusionImportHook())


__all__ = [
    "KILN_RPC_PREFIX",
    "SGLangDiffusionHotReloadController",
    "all_sglang_baseline_valid",
    "any_sglang_rebuilt",
    "bootstrap_diffusion_env",
    "decode_rpc",
    "deserialize_probe_value",
    "encode_rpc",
    "install_sglang_diffusion_hooks",
    "is_offload_or_dtensor",
    "max_rpc_timing",
    "parse_rpc_message",
    "patch_diffusion_frontend_cls",
    "patch_diffusion_module",
    "patch_diffusion_worker_cls",
    "serialize_probe_value",
    "unwrap_sglang_snapshot_manifest",
]
