"""vLLM-Omni worker extension that adds Diffusion/Omni hot reload, probe, snapshots, and profiling.

Loaded into every vLLM-Omni worker via:
    `worker_extension_cls="kiln.engine.vllm_omni_ext.OmniHotReloadExt"`
vLLM-Omni mixes this class into `DiffusionWorker` / worker instances and invokes
its public methods through `/collective_rpc` (or `Omni.collective_rpc(...)`).

Candidate contract:
    def make_forward(model, omni_ctx=None) -> Callable | None
    def restore(model, omni_ctx=None) -> None    # optional

All snapshotting and state resets are strictly offload-safe: placeholder tensors
(meta or zero-storage layerwise-offloaded weights) are never dereferenced or
materialized, and `_forward_pre_hooks` / `_forward_hooks` installed by layerwise
CPU offload managers are never stripped or mutated.
"""
from __future__ import annotations

import base64
import gc
import importlib
import importlib.util
import inspect
import io
import json
import os
import sys
import time
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from kiln.patches import (
    PatchSpec,
    _normalize_diffusion_stage,
    inspect_candidate_source,
    invoke_with_optional_context,
    patch_matches_stage,
)

from .patching import (
    OmniContext,
    attach_omni_context,
    detach_omni_context,
    is_offload_placeholder_tensor,
    restore_forwards as _restore_forwards,
    restore_omni_bindings as _restore_omni_bindings,
    snapshot_forwards as _snapshot_forwards,
    snapshot_omni_bindings as _snapshot_omni_bindings,
)

_NON_DENOISE_STAGES: frozenset[str] = frozenset({"text_encode", "vae_decode", "audio_vae"})

_DIT_ATTRS: tuple[str, ...] = (
    "dit",
    "transformer",
    "unet",
    "denoise_model",
    "diffusion_model",
)
_DIT_VARIANT_ATTRS: tuple[str, ...] = (
    "fl2va",
    "ref2va",
    "i2v",
    "t2v",
    "transformers_ref",
    "transformer_ref",
    "transformer_2",
    "transformer_high",
    "transformer_low",
    "dit_2",
    "dit_high",
    "dit_low",
    "high_noise_dit",
    "low_noise_dit",
    "high_noise_transformer",
    "low_noise_transformer",
)
_TEXT_ENCODER_ATTRS: tuple[str, ...] = (
    "text_encoder",
    "text_encoder_1",
    "prompt_encoder",
    "qwen_vl",
    "qwen3_vl",
    "t5_encoder",
    "umt5",
    "clip_text_encoder",
)
_VIDEO_VAE_ATTRS: tuple[str, ...] = (
    "video_vae",
    "vae",
    "causal_vae",
    "spatial_vae",
    "image_vae",
)
_AUDIO_VAE_ATTRS: tuple[str, ...] = (
    "audio_vae",
    "audio_decoder",
    "vocoder",
    "mel_vae",
)
_SCHEDULER_ATTRS: tuple[str, ...] = (
    "scheduler",
    "noise_scheduler",
    "flow_scheduler",
)
_CACHE_BACKEND_ATTRS: tuple[str, ...] = (
    "cache_backend",
    "cache_manager",
    "_cache_dit_runtime",
    "cache_dit_runtime",
    "cache_dit",
    "cachedit",
    "teacache",
    "tea_cache",
    "step_cache",
    "dbcache",
    "taylorseer",
)
_OFFLOAD_MANAGER_ATTRS: tuple[str, ...] = (
    "offload_backend",
    "offload_manager",
    "dlo_manager",
    "layerwise_offload_manager",
    "cpu_offload_manager",
    "offloader",
)
_OMNI_CACHE_MAP_ATTRS: tuple[str, ...] = (
    "exact_projection_cache",
    "reference_kv_cache",
    "prompt_embed_cache",
    "_prompt_embed_cache",
    "prompt_embeds_cache",
    "prompt_embedding_cache",
    "text_embedding_cache",
    "prompt_cache",
    "conditioning_cache",
    "modulation_cache",
    "adaln_cache",
    "latent_cache",
    "teacache_state",
    "cache_dit_state",
    "residual_cache",
    "prev_residual_cache",
    "feature_cache",
)
_OMNI_EXPLICIT_RESET_METHODS: tuple[str, ...] = (
    "reset_cache_dit",
    "reset_teacache",
    "clear_prompt_embed_cache",
    "clear_prompt_cache",
    "clear_prompt_embedding_cache",
    "clear_reference_kv_cache",
    "clear_exact_projection_cache",
    "_clear_adaln_caches",
    "reset_omni_cache",
    "reset_diffusion_cache",
)
_DENOISE_GRAPH_RELEASE_HOOKS: tuple[str, ...] = (
    "invalidate_denoise_graphs",
    "release_denoise_graphs_after_denoise",
)
_DENOISE_GRAPH_RECAPTURE_HOOKS: tuple[str, ...] = (
    "capture_denoise_graphs",
    "recapture_denoise_graphs",
    "capture_cudagraphs",
    "capture_model",
    "compile_or_warm_up_model",
    "warm_up_model",
)
_PROBE_METHOD_NAMES: tuple[str, ...] = (
    "kiln_probe",
    "run_probe",
    "diffusion_probe",
    "probe_denoise",
    "dummy_denoise",
    "run_dummy_denoise",
    "run_denoise",
)


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _first_attr(objs: tuple[Any, ...], names: tuple[str, ...]) -> Any:
    for obj in objs:
        if obj is None:
            continue
        for name in names:
            val = _safe_getattr(obj, name, None)
            if val is not None:
                return val
    return None


def _iter_submodules_safe(root: Any):
    if root is None:
        return
    named_fn = _safe_getattr(root, "named_modules", None)
    if callable(named_fn):
        try:
            for _, sub in named_fn():
                if sub is not None:
                    yield sub
            return
        except Exception:
            pass
    yield root


def _resolve_graph_hook_param(
    param: inspect.Parameter,
    *,
    hook_name: str,
    runner: Any,
    pipeline: Any,
    dit: Any,
    od_config: Any,
    graph_runner: Any,
    reason: str,
) -> tuple[bool, Any]:
    """Map one required parameter of a graph hook by name/annotation, or signal skip."""
    pname = param.name.lower()
    annot = (
        str(param.annotation).lower()
        if param.annotation is not inspect.Parameter.empty
        else ""
    )
    eff_hook = hook_name.lower()

    if (
        "reason" in pname
        or "msg" in pname
        or "message" in pname
        or annot in ("str", "<class 'str'>")
    ):
        return True, str(reason)

    if (
        "od_config" in pname
        or "diffusion_config" in pname
        or "omni_config" in pname
        or pname in ("config", "cfg")
    ):
        return True, od_config

    if "pipe" in pname:
        return True, (pipeline if pipeline is not None else runner)

    if "dit" in pname or "model" in pname or "transformer" in pname:
        return True, (dit if dit is not None else (pipeline if pipeline is not None else runner))

    if (
        "graph_runner" in pname
        or "graphed" in pname
        or "graphedforward" in annot
        or (eff_hook == "release_denoise_graphs_after_denoise" and "runner" in pname)
    ):
        if graph_runner is not None:
            return True, graph_runner
        if runner is not None and hasattr(runner, "num_graphs"):
            return True, runner
        return True, None

    if "runner" in pname:
        return True, (runner if runner is not None else pipeline)

    return False, None


def _invoke_graph_hook(
    fn: Any,
    *,
    runner: Any,
    pipeline: Any,
    dit: Any,
    od_config: Any = None,
    graph_runner: Any = None,
    reason: str = "kiln_hot_reload",
    hook_name: str = "",
) -> Any:
    """Invoke a graph release/recapture hook safely according to its inspected signature.

    Matches `vllm_omni/diffusion/graph.py` signatures:
    - `invalidate_denoise_graphs(reason: str)` -> passes string `reason` (never `runner`).
    - `release_denoise_graphs_after_denoise(od_config, runner: GraphedForward | None)` ->
      passes `(od_config, graph_runner)` (never `(runner, pipeline)`).
    - Zero-arg hooks -> calls `fn()`.
    - Unknown/incompatible required parameters -> skips safely instead of crashing.
    """
    eff_hook = (hook_name or _safe_getattr(fn, "__name__", "") or "").strip()
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None

    req_pos = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    req_kw = [
        p
        for p in sig.parameters.values()
        if p.kind == inspect.Parameter.KEYWORD_ONLY
        and p.default is inspect.Parameter.empty
    ]
    if not req_pos and not req_kw:
        return fn()

    pos_args: list[Any] = []
    for p in req_pos:
        ok, val = _resolve_graph_hook_param(
            p,
            hook_name=eff_hook,
            runner=runner,
            pipeline=pipeline,
            dit=dit,
            od_config=od_config,
            graph_runner=graph_runner,
            reason=reason,
        )
        if not ok:
            return None
        pos_args.append(val)

    kw_args: dict[str, Any] = {}
    for p in req_kw:
        ok, val = _resolve_graph_hook_param(
            p,
            hook_name=eff_hook,
            runner=runner,
            pipeline=pipeline,
            dit=dit,
            od_config=od_config,
            graph_runner=graph_runner,
            reason=reason,
        )
        if not ok:
            return None
        kw_args[p.name] = val

    return fn(*pos_args, **kw_args)


def _to_numpy_if_array_like(val: Any) -> np.ndarray | None:
    if val is None or is_offload_placeholder_tensor(val):
        return None
    if isinstance(val, np.ndarray):
        return val
    detach = _safe_getattr(val, "detach", None)
    if callable(detach):
        try:
            t = detach()
            cpu = _safe_getattr(t, "cpu", None)
            if callable(cpu):
                t = cpu()
            to_np = _safe_getattr(t, "numpy", None)
            if callable(to_np):
                try:
                    return np.asarray(to_np())
                except TypeError:
                    # e.g., bfloat16 tensors require float32 before `.numpy()`
                    to_f = _safe_getattr(t, "float", None)
                    if callable(to_f):
                        return np.asarray(to_f().numpy())
        except Exception:
            return None
    return None


def serialize_probe_value(val: Any) -> Any:
    """Serialize numpy arrays / torch tensors (or dicts of them) into JSON-safe payloads."""
    arr = _to_numpy_if_array_like(val)
    if arr is not None:
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return {
            "npy_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "shape": [int(d) for d in arr.shape],
            "dtype": str(arr.dtype),
        }
    if isinstance(val, Mapping):
        return {str(k): serialize_probe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [serialize_probe_value(v) for v in val]
    if isinstance(val, (int, float, bool, str, type(None))):
        return val
    return str(val)


def decode_probe_value(val: Any) -> Any:
    """Decode payloads produced by `serialize_probe_value` back into `np.ndarray`s."""
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, Mapping):
        if "npy_b64" in val and isinstance(val["npy_b64"], str):
            try:
                raw = base64.b64decode(val["npy_b64"], validate=False)
                return np.load(io.BytesIO(raw), allow_pickle=False)
            except Exception:
                return val
        if "data" in val and "shape" in val:
            try:
                dtype = np.dtype(val.get("dtype", "float32"))
                return np.asarray(val["data"], dtype=dtype).reshape(tuple(int(d) for d in val["shape"]))
            except Exception:
                return val
        return {str(k): decode_probe_value(v) for k, v in val.items()}
    return val


class OmniHotReloadExt:
    """Worker extension mixed into vLLM-Omni `DiffusionWorker` / model-runner workers."""

    # Attribute names must not collide with vLLM / vLLM-Omni Worker attributes.
    _kiln_patched: list | None = None
    _kiln_omni_patched: list | None = None
    _kiln_module: types.ModuleType | None = None
    _kiln_dirty: bool = False
    _kiln_baseline_graphs_valid: bool = True
    _kiln_graphs_released: bool = False
    _kiln_last_skipped_graph_rebuild: bool = False
    _kiln_snapshot_collector: Any = None
    _kiln_profiler: Any = None
    _kiln_profiler_trace_dir: str | None = None
    _kiln_attached_models: list[Any] | None = None

    # ------------------------------------------------------------------ discovery
    def _kiln_get_runner_model(self, runner: Any) -> Any:
        if runner is not None:
            get_model = _safe_getattr(runner, "get_model", None)
            if callable(get_model):
                try:
                    m = get_model()
                    if m is not None:
                        return m
                except Exception:
                    pass
            m = _safe_getattr(runner, "model", None)
            if m is not None:
                return m
        return _safe_getattr(self, "model", None)

    def _kiln_build_omni_context(self) -> OmniContext:
        """Inspect worker/runner/pipeline to build a first-class `OmniContext`."""
        runner = _safe_getattr(self, "model_runner", None)
        runner_model = self._kiln_get_runner_model(runner)

        pipeline = _first_attr(
            (runner, self),
            ("pipeline", "diffusion_pipeline", "omni_pipeline"),
        )
        if pipeline is None and runner_model is not None:
            if any(
                _safe_getattr(runner_model, attr, None) is not None
                for attr in (
                    "dit",
                    "transformer",
                    "transformers_ref",
                    "video_vae",
                    "audio_vae",
                    "vae",
                    "text_encoder",
                    "scheduler",
                )
            ):
                pipeline = runner_model

        search_objs = (pipeline, runner, self, runner_model)

        dit = _first_attr(search_objs, _DIT_ATTRS)
        if dit is None and runner_model is not None and runner_model is not pipeline:
            dit = runner_model

        dit_variants: dict[str, Any] = {}
        for owner in (pipeline, runner, self, runner_model):
            for map_attr in ("dit_variants", "transformers", "denoise_models"):
                mapping = _safe_getattr(owner, map_attr, None)
                if isinstance(mapping, Mapping):
                    for k, v in mapping.items():
                        if v is not None and str(k) not in dit_variants:
                            dit_variants[str(k)] = v
            for vattr in _DIT_VARIANT_ATTRS:
                val = _safe_getattr(owner, vattr, None)
                if val is not None and vattr not in dit_variants:
                    dit_variants[vattr] = val

        if dit is None and dit_variants:
            dit = next(iter(dit_variants.values()))

        text_encoder = _first_attr(search_objs, _TEXT_ENCODER_ATTRS)
        extra: dict[str, Any] = {}
        for owner in search_objs:
            te2 = _safe_getattr(owner, "text_encoder_2", None)
            if te2 is not None and "text_encoder_2" not in extra:
                extra["text_encoder_2"] = te2
            te_list = _safe_getattr(owner, "text_encoders", None)
            if isinstance(te_list, (list, tuple)) and te_list:
                if text_encoder is None:
                    text_encoder = te_list[0]
                if len(te_list) > 1 and "text_encoder_2" not in extra:
                    extra["text_encoder_2"] = te_list[1]
            elif isinstance(te_list, Mapping) and te_list:
                if text_encoder is None:
                    text_encoder = next(iter(te_list.values()))

        video_vae = _first_attr(search_objs, _VIDEO_VAE_ATTRS)
        audio_vae = _first_attr(search_objs, _AUDIO_VAE_ATTRS)
        scheduler = _first_attr(search_objs, _SCHEDULER_ATTRS)
        cache_backend = _first_attr((runner, pipeline, self, dit, runner_model), _CACHE_BACKEND_ATTRS)
        offload_manager = _first_attr((runner, pipeline, self, dit, runner_model), _OFFLOAD_MANAGER_ATTRS)

        cfg_objs = (
            self,
            runner,
            pipeline,
            _safe_getattr(self, "omni_config", None),
            _safe_getattr(runner, "omni_config", None),
            _safe_getattr(self, "stage_config", None),
            _safe_getattr(runner, "stage_config", None),
            _safe_getattr(self, "od_config", None),
            _safe_getattr(runner, "od_config", None),
            _safe_getattr(self, "vllm_config", None),
        )
        raw_stage_id = _first_attr(cfg_objs, ("stage_id",))
        stage_id: int | None = None
        if isinstance(raw_stage_id, (int, float)) and not isinstance(raw_stage_id, bool):
            stage_id = int(raw_stage_id)
        elif isinstance(raw_stage_id, str) and raw_stage_id.strip().isdigit():
            stage_id = int(raw_stage_id.strip())

        raw_role = _first_attr(cfg_objs, ("model_role", "stage_role", "stage_name", "role"))
        model_role = str(raw_role).strip() if isinstance(raw_role, str) and raw_role.strip() else None

        return OmniContext(
            engine="vllm_omni",
            pipeline=pipeline,
            dit=dit,
            dit_variants=dit_variants,
            text_encoder=text_encoder,
            video_vae=video_vae,
            audio_vae=audio_vae,
            scheduler=scheduler,
            cache_backend=cache_backend,
            offload_manager=offload_manager,
            stage_id=stage_id,
            model_role=model_role,
            extra=extra,
        )

    def _kiln_primary_model(self, omni_ctx: OmniContext) -> Any:
        runner = _safe_getattr(self, "model_runner", None)
        for cand in (
            omni_ctx.dit,
            self._kiln_get_runner_model(runner),
            omni_ctx.pipeline,
            omni_ctx.text_encoder,
            omni_ctx.video_vae,
            omni_ctx.audio_vae,
        ):
            if cand is not None:
                return cand
        raise RuntimeError("OmniHotReloadExt could not locate a target model or pipeline on worker")

    def _kiln_all_roots(self, primary_model: Any, omni_ctx: OmniContext) -> list[Any]:
        roots: list[Any] = []
        seen: set[int] = set()
        candidates = (
            primary_model,
            omni_ctx.pipeline,
            omni_ctx.dit,
            *(omni_ctx.dit_variants.values() if isinstance(omni_ctx.dit_variants, Mapping) else ()),
            omni_ctx.text_encoder,
            omni_ctx.extra.get("text_encoder_2") if isinstance(omni_ctx.extra, Mapping) else None,
            omni_ctx.video_vae,
            omni_ctx.audio_vae,
            omni_ctx.scheduler,
            omni_ctx.cache_backend,
            omni_ctx.offload_manager,
        )
        for obj in candidates:
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            roots.append(obj)
        return roots

    def _kiln_worker_rank(self) -> int:
        rank = _safe_getattr(self, "rank", None)
        if rank is None:
            runner = _safe_getattr(self, "model_runner", None)
            rank = _safe_getattr(runner, "rank", None)
            if rank is None:
                rank = _safe_getattr(runner, "local_rank", 0)
        return int(rank) if isinstance(rank, (int, float)) and not isinstance(rank, bool) else 0

    # ------------------------------------------------------------------ eager / stage graph guards
    def _kiln_is_eager(self, omni_ctx: OmniContext | None = None) -> bool:
        runner = _safe_getattr(self, "model_runner", None)
        vllm_cfg = _safe_getattr(self, "vllm_config", None) or _safe_getattr(runner, "vllm_config", None)
        cfg_objs = (
            self,
            runner,
            omni_ctx.pipeline if omni_ctx is not None else None,
            _safe_getattr(self, "model_config", None),
            _safe_getattr(runner, "model_config", None),
            _safe_getattr(vllm_cfg, "model_config", None),
            _safe_getattr(self, "od_config", None),
            _safe_getattr(runner, "od_config", None),
            _safe_getattr(self, "diffusion_config", None),
            _safe_getattr(runner, "diffusion_config", None),
            _safe_getattr(self, "omni_config", None),
            _safe_getattr(runner, "omni_config", None),
        )
        for obj in cfg_objs:
            if obj is None:
                continue
            if bool(_safe_getattr(obj, "enforce_eager", False)):
                return True
            if bool(_safe_getattr(obj, "disable_cudagraph", False)):
                return True
            if bool(_safe_getattr(obj, "disable_cuda_graph", False)):
                return True
        return False

    def _kiln_can_skip_graph_rebuild(
        self,
        source: str | None,
        stage: str | None,
        omni_ctx: OmniContext,
    ) -> bool:
        if self._kiln_is_eager(omni_ctx):
            return True
        worker_stage = _normalize_diffusion_stage(stage or omni_ctx.model_role)
        if source:
            info = inspect_candidate_source(source)
            if info.get("syntax_ok"):
                eff_phase = str(info.get("effective_phase", "all"))
                only_patches = bool(info.get("only_kiln_patches", False))
                if (
                    only_patches
                    and worker_stage != "all"
                    and eff_phase != "all"
                    and not patch_matches_stage(PatchSpec("candidate", phase=eff_phase), worker_stage)
                ):
                    return True
                # DiT denoise CUDA graphs do not wrap text_encode / vae_decode / audio_vae.
                if eff_phase in _NON_DENOISE_STAGES:
                    return True
        if worker_stage in _NON_DENOISE_STAGES:
            runner = _safe_getattr(self, "model_runner", None)
            cg_mgr = _safe_getattr(runner, "cudagraph_manager", None)
            if cg_mgr is None:
                return True
        return False

    def _kiln_rebuild_baseline(self, omni_ctx: OmniContext) -> None:
        try:
            self._kiln_rebuild_omni_graphs(omni_ctx)
            self._kiln_baseline_graphs_valid = True
            self._kiln_graphs_released = False
        except Exception as exc:
            self._kiln_dirty = True
            raise RuntimeError("Kiln Omni baseline graph rebuild failed; restart the engine") from exc

    # ------------------------------------------------------------------ public RPCs
    def kiln_hot_reload(self, path: str, stage: str | None = None) -> float:
        """Install Diffusion/Omni candidate `path`, refresh DiT graphs & caches. Returns seconds taken."""
        t0 = time.perf_counter()
        if self._kiln_dirty:
            raise RuntimeError("Kiln Omni candidate rollback failed; restart the engine")
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            self.kiln_teardown_lazy()

        omni_ctx = self._kiln_build_omni_context()
        primary_model = self._kiln_primary_model(omni_ctx)
        eff_stage = _normalize_diffusion_stage(
            stage
            if (stage is not None and str(stage).strip())
            else (omni_ctx.model_role or os.environ.get("KILN_DIFFUSION_STAGE"))
        )

        p = Path(path)
        source = p.read_text(encoding="utf-8") if p.is_file() else None
        if source:
            for warn in inspect_candidate_source(source).get("warnings") or ():
                print(f"[kiln] WARNING {p.name}: {warn}", file=sys.stderr)

        skip_rebuild = self._kiln_can_skip_graph_rebuild(source, eff_stage, omni_ctx)
        if skip_rebuild and not self._kiln_baseline_graphs_valid and not self._kiln_is_eager(omni_ctx):
            self._kiln_rebuild_baseline(omni_ctx)

        name = f"kiln_omni_candidate_{abs(hash((path, t0)))}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load candidate module from {path}")
        mod = importlib.util.module_from_spec(spec)

        roots = self._kiln_all_roots(primary_model, omni_ctx)
        self._kiln_patched = _snapshot_forwards(primary_model, *roots[1:])
        self._kiln_omni_patched = _snapshot_omni_bindings(omni_ctx)
        self._kiln_module = mod

        attached_models: list[Any] = []
        for target in (primary_model, omni_ctx.dit, omni_ctx.pipeline):
            if target is not None and all(target is not prev for prev in attached_models):
                attach_omni_context(target, omni_ctx)
                try:
                    target._kiln_stage = eff_stage
                except Exception:
                    pass
                attached_models.append(target)
        self._kiln_attached_models = attached_models

        sys.modules[name] = mod
        rebuild_started = False
        had_env = "KILN_DIFFUSION_STAGE" in os.environ
        prev_env = os.environ.get("KILN_DIFFUSION_STAGE")
        try:
            os.environ["KILN_DIFFUSION_STAGE"] = eff_stage
            try:
                spec.loader.exec_module(mod)
                new_fwd = invoke_with_optional_context(mod.make_forward, primary_model, omni_ctx)
                if callable(new_fwd):
                    primary_model.forward = new_fwd
            finally:
                if had_env and prev_env is not None:
                    os.environ["KILN_DIFFUSION_STAGE"] = prev_env
                else:
                    os.environ.pop("KILN_DIFFUSION_STAGE", None)

            if skip_rebuild:
                self._kiln_last_skipped_graph_rebuild = True
            else:
                self._kiln_last_skipped_graph_rebuild = False
                rebuild_started = True
                self._kiln_baseline_graphs_valid = False
                self._kiln_rebuild_omni_graphs(omni_ctx)
                self._kiln_graphs_released = False

            self._kiln_reset_omni_state(omni_ctx)
        except Exception:
            self._kiln_restore_baseline(rebuild=rebuild_started)
            raise
        return time.perf_counter() - t0

    def kiln_teardown_lazy(self) -> dict[str, Any]:
        """Restore baseline bindings and drop candidate denoise graphs without recapturing baseline."""
        t0 = time.perf_counter()
        if self._kiln_dirty:
            raise RuntimeError("Kiln Omni candidate rollback failed; restart the engine")
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            self._kiln_restore_baseline(rebuild=False, release_if_invalid=True)
        return {
            "secs": time.perf_counter() - t0,
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
        }

    def kiln_ensure_baseline(self) -> dict[str, Any]:
        """Ensure baseline forwards/bindings are restored and baseline denoise graphs are valid."""
        t0 = time.perf_counter()
        if self._kiln_dirty:
            raise RuntimeError("Kiln Omni candidate rollback failed; restart the engine")
        rebuilt = False
        if self._kiln_patched is not None or self._kiln_omni_patched is not None:
            need_rebuild = not self._kiln_baseline_graphs_valid and not self._kiln_is_eager()
            self._kiln_restore_baseline(rebuild=need_rebuild)
            rebuilt = need_rebuild
        elif not self._kiln_baseline_graphs_valid and not self._kiln_is_eager():
            omni_ctx = self._kiln_build_omni_context()
            self._kiln_rebuild_baseline(omni_ctx)
            self._kiln_reset_omni_state(omni_ctx)
            rebuilt = True
        return {
            "secs": time.perf_counter() - t0,
            "rebuilt": rebuilt,
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
        }

    def kiln_teardown(self) -> float:
        """Restore baseline bindings across all Omni components and ensure baseline graphs."""
        return float(self.kiln_ensure_baseline()["secs"])

    def _kiln_restore_baseline(self, rebuild: bool, *, release_if_invalid: bool = False) -> None:
        mod = self._kiln_module
        omni_ctx = self._kiln_build_omni_context()
        primary_model = None
        try:
            try:
                primary_model = self._kiln_primary_model(omni_ctx)
            except Exception:
                primary_model = None
            try:
                if mod is not None and hasattr(mod, "restore"):
                    invoke_with_optional_context(mod.restore, primary_model, omni_ctx)
            finally:
                _restore_omni_bindings(self._kiln_omni_patched)
                _restore_forwards(self._kiln_patched)

            if rebuild and not self._kiln_is_eager(omni_ctx):
                self._kiln_rebuild_omni_graphs(omni_ctx)
                self._kiln_baseline_graphs_valid = True
                self._kiln_graphs_released = False
            elif release_if_invalid and not self._kiln_baseline_graphs_valid and not self._kiln_graphs_released:
                if not self._kiln_is_eager(omni_ctx):
                    self._kiln_release_omni_graphs(omni_ctx)
                self._kiln_graphs_released = True

            self._kiln_reset_omni_state(omni_ctx)
        except Exception as exc:
            self._kiln_dirty = True
            raise RuntimeError("Kiln Omni candidate rollback failed; restart the engine") from exc
        finally:
            targets = list(self._kiln_attached_models or ())
            if primary_model is not None and all(primary_model is not t for t in targets):
                targets.append(primary_model)
            for target in targets:
                detach_omni_context(target)
                if hasattr(target, "_kiln_stage"):
                    try:
                        delattr(target, "_kiln_stage")
                    except Exception:
                        pass
            if mod is not None:
                sys.modules.pop(mod.__name__, None)
            self._kiln_module = None
            self._kiln_patched = None
            self._kiln_omni_patched = None
            self._kiln_attached_models = None

    def kiln_info(self) -> dict[str, Any]:
        omni_ctx = self._kiln_build_omni_context()
        runner = _safe_getattr(self, "model_runner", None)
        cg_mgr = _safe_getattr(runner, "cudagraph_manager", None)
        graphs = _safe_getattr(cg_mgr, "graphs", None)
        denoise_graphs = _first_attr((runner, omni_ctx.pipeline, omni_ctx.dit), ("denoise_graphs", "_denoise_graphs"))
        graph_runner = _first_attr(
            (omni_ctx.pipeline, runner, omni_ctx.dit, self),
            ("_denoise_graph_runner", "denoise_graph_runner"),
        )
        num_graphs = 0
        if isinstance(graphs, Mapping):
            num_graphs += len(graphs)
        if isinstance(denoise_graphs, Mapping):
            num_graphs += len(denoise_graphs)
        gr_num = _safe_getattr(graph_runner, "num_graphs", None)
        if isinstance(gr_num, int) and not isinstance(gr_num, bool) and gr_num > 0:
            num_graphs += gr_num

        return {
            "engine": "vllm_omni",
            "rank": self._kiln_worker_rank(),
            "pipeline_cls": type(omni_ctx.pipeline).__name__ if omni_ctx.pipeline is not None else None,
            "dit_cls": type(omni_ctx.dit).__name__ if omni_ctx.dit is not None else None,
            "dit_variants": sorted(omni_ctx.dit_variants.keys()),
            "has_text_encoder": omni_ctx.text_encoder is not None,
            "has_video_vae": omni_ctx.video_vae is not None,
            "has_audio_vae": omni_ctx.audio_vae is not None,
            "has_scheduler": omni_ctx.scheduler is not None,
            "has_cache_backend": omni_ctx.cache_backend is not None,
            "has_offload_manager": omni_ctx.offload_manager is not None,
            "stage_id": omni_ctx.stage_id,
            "model_role": omni_ctx.model_role,
            "enforce_eager": self._kiln_is_eager(omni_ctx),
            "num_graphs": num_graphs,
            "baseline_graphs_valid": self._kiln_baseline_graphs_valid,
            "last_skipped_graph_rebuild": self._kiln_last_skipped_graph_rebuild,
            "dirty": self._kiln_dirty,
        }

    def kiln_omni_probe(
        self,
        request_json: str,
        seed: int | str = 42,
        steps: int | str | None = None,
    ) -> dict[str, Any]:
        """Run a deterministic seeded probe inside the worker if a direct probe/denoise callable exists."""
        omni_ctx = self._kiln_build_omni_context()
        runner = _safe_getattr(self, "model_runner", None)

        req_data: dict[str, Any]
        if isinstance(request_json, Mapping):
            req_data = dict(request_json)
        elif isinstance(request_json, str) and request_json.strip():
            req_data = json.loads(request_json)
        else:
            req_data = {}

        eff_seed = int(seed) if str(seed).strip() else 42
        eff_steps: int | None = None
        if steps is not None and str(steps).strip() != "":
            eff_steps = int(steps)
        elif req_data.get("num_inference_steps") is not None:
            eff_steps = int(req_data["num_inference_steps"])

        probe_fn = None
        for owner in (runner, omni_ctx.pipeline, self):
            if owner is None:
                continue
            for mname in _PROBE_METHOD_NAMES:
                cand = _safe_getattr(owner, mname, None)
                if callable(cand):
                    probe_fn = cand
                    break
            if probe_fn is not None:
                break

        if probe_fn is None:
            return {"supported": False}

        self._kiln_reset_omni_state(omni_ctx, seed=eff_seed)
        t0 = time.perf_counter()
        raw_out = self._kiln_call_probe_fn(probe_fn, req_data, eff_seed, eff_steps)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(raw_out, Mapping) and raw_out.get("supported") is False:
            return {"supported": False}

        controls: dict[str, Any] = {
            "seed": eff_seed,
        }
        for k in ("task", "width", "height", "num_frames", "fps"):
            if req_data.get(k) is not None:
                controls[k] = req_data[k]
        if eff_steps is not None:
            controls["steps"] = eff_steps

        stage_ms: dict[str, float] = {}
        latents: Any = None
        video_frames: Any = None
        audio: Any = None
        media_contract: Any = None

        if isinstance(raw_out, Mapping):
            if isinstance(raw_out.get("controls"), Mapping):
                controls.update(dict(raw_out["controls"]))
                controls["seed"] = eff_seed
                if eff_steps is not None:
                    controls.setdefault("steps", eff_steps)
            if isinstance(raw_out.get("stage_ms"), Mapping):
                stage_ms = {str(k): float(v) for k, v in raw_out["stage_ms"].items()}
            if "latents" in raw_out and raw_out["latents"] is not None:
                latents = serialize_probe_value(raw_out["latents"])
            if "video_frames" in raw_out and raw_out["video_frames"] is not None:
                video_frames = serialize_probe_value(raw_out["video_frames"])
            if "audio" in raw_out and raw_out["audio"] is not None:
                audio = serialize_probe_value(raw_out["audio"])
            if "media_contract" in raw_out and raw_out["media_contract"] is not None:
                media_contract = raw_out["media_contract"]
        else:
            lat_attr = _safe_getattr(raw_out, "latents", None)
            if lat_attr is not None:
                latents = serialize_probe_value(lat_attr)
            else:
                arr = _to_numpy_if_array_like(raw_out)
                if arr is not None:
                    latents = {"latent": serialize_probe_value(arr)}

        if not stage_ms:
            stage_ms = {"probe_ms": round(elapsed_ms, 3)}

        out: dict[str, Any] = {
            "supported": True,
            "latents": latents,
            "controls": controls,
            "stage_ms": stage_ms,
        }
        if video_frames is not None:
            out["video_frames"] = video_frames
        if audio is not None:
            out["audio"] = audio
        if media_contract is not None:
            out["media_contract"] = media_contract
        return out

    @staticmethod
    def _kiln_call_probe_fn(
        fn: Any,
        req_data: dict[str, Any],
        seed: int,
        steps: int | None,
    ) -> Any:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(req_data, seed=seed, steps=steps)

        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if has_varkw or "seed" in params:
            kwargs["seed"] = seed
        if has_varkw or "steps" in params:
            kwargs["steps"] = steps
        elif "num_inference_steps" in params:
            kwargs["num_inference_steps"] = steps

        pos_params = [
            p
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.name not in kwargs
        ]
        if pos_params:
            return fn(req_data, **kwargs)
        if has_varkw or "request" in params:
            kwargs["request"] = req_data
        return fn(**kwargs)

    def kiln_enable_snapshot_capture(
        self,
        snapshot_dir: str,
        m_buckets: Any = None,
        max_snapshot_mb: float | str = 256.0,
    ) -> dict[str, Any]:
        """Attach `SnapshotCollector` across Omni components (`dit`, `text_encoder`, `video_vae`, `audio_vae`) on rank 0."""
        from kiln.micro.snapshots import DIFFUSION_SEQ_BUCKETS, SnapshotCollector

        rank = self._kiln_worker_rank()
        if rank != 0:
            return {"rank": rank, "skipped": True}
        if self._kiln_snapshot_collector is not None:
            self._kiln_snapshot_collector.close()
            self._kiln_snapshot_collector = None

        if isinstance(m_buckets, str) and m_buckets.strip():
            parsed = json.loads(m_buckets)
            buckets = [int(x) for x in parsed] if parsed else list(DIFFUSION_SEQ_BUCKETS)
        elif m_buckets:
            buckets = [int(x) for x in m_buckets]
        else:
            buckets = list(DIFFUSION_SEQ_BUCKETS)

        omni_ctx = self._kiln_build_omni_context()
        components: dict[str, Any] = {}
        if omni_ctx.dit is not None:
            components["dit"] = omni_ctx.dit
        for vname, vmod in (omni_ctx.dit_variants or {}).items():
            if vmod is not None and vmod is not omni_ctx.dit:
                components[f"dit_{vname}"] = vmod
        if omni_ctx.text_encoder is not None:
            components["text_encoder"] = omni_ctx.text_encoder
        if omni_ctx.video_vae is not None:
            components["video_vae"] = omni_ctx.video_vae
        if omni_ctx.audio_vae is not None:
            components["audio_vae"] = omni_ctx.audio_vae
        if not components:
            try:
                components["dit"] = self._kiln_primary_model(omni_ctx)
            except Exception:
                pass

        collector = SnapshotCollector(
            snapshot_dir,
            m_buckets=buckets or list(DIFFUSION_SEQ_BUCKETS),
            max_snapshot_mb=float(max_snapshot_mb),
        )
        attached = collector.attach_components(components)
        self._kiln_snapshot_collector = collector
        return {"rank": 0, "attached": attached, "m_buckets": list(collector.m_buckets)}

    def kiln_finish_snapshot_capture(self) -> dict[str, Any]:
        """Close the active `SnapshotCollector` and write `manifest.json`."""
        collector = self._kiln_snapshot_collector
        self._kiln_snapshot_collector = None
        if collector is None:
            return {"snapshots": []}
        return collector.close()

    def kiln_omni_profile_start(self, trace_dir: str) -> dict[str, Any]:
        """Start worker-side `torch.profiler.profile` fallback when HTTP `/start_profile` is unavailable."""
        rank = self._kiln_worker_rank()
        if rank != 0:
            return {"rank": rank, "started": False, "skipped": True}
        if self._kiln_profiler is not None:
            try:
                self.kiln_omni_profile_stop()
            except Exception:
                self._kiln_profiler = None
                self._kiln_profiler_trace_dir = None

        out_dir = Path(trace_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        import torch

        activities = [torch.profiler.ProfilerActivity.CPU]
        if hasattr(torch.profiler.ProfilerActivity, "CUDA") and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        prof = torch.profiler.profile(activities=activities, record_shapes=False)
        prof.start()
        self._kiln_profiler = prof
        self._kiln_profiler_trace_dir = str(out_dir)
        return {"rank": 0, "started": True, "trace_dir": str(out_dir)}

    def kiln_omni_profile_stop(self) -> dict[str, Any]:
        """Stop worker-side `torch.profiler.profile` and export Chrome trace JSON into `trace_dir`."""
        prof = self._kiln_profiler
        tdir = self._kiln_profiler_trace_dir
        self._kiln_profiler = None
        self._kiln_profiler_trace_dir = None
        if prof is None or not tdir:
            return {"stopped": False, "trace_path": None}

        out_path = Path(tdir) / f"omni_worker_{int(time.time() * 1000)}.trace.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        prof.stop()
        prof.export_chrome_trace(str(out_path))
        return {"stopped": True, "trace_path": str(out_path)}

    # ------------------------------------------------------------------ internals: graphs & state
    def _kiln_load_omni_graph_module(self) -> Any:
        mod = sys.modules.get("vllm_omni.diffusion.graph")
        if mod is not None:
            return mod
        try:
            return importlib.import_module("vllm_omni.diffusion.graph")
        except Exception:
            return None

    def _kiln_graph_hook_context(self, omni_ctx: OmniContext) -> tuple[Any, Any]:
        runner = _safe_getattr(self, "model_runner", None)
        pipeline = omni_ctx.pipeline
        dit = omni_ctx.dit
        od_config = _first_attr(
            (self, runner, pipeline),
            ("od_config", "diffusion_config", "omni_config"),
        )
        graph_runner = _first_attr(
            (pipeline, runner, dit, self),
            ("_denoise_graph_runner", "denoise_graph_runner"),
        )
        return od_config, graph_runner

    def _kiln_release_omni_graphs(self, omni_ctx: OmniContext) -> None:
        runner = _safe_getattr(self, "model_runner", None)
        pipeline = omni_ctx.pipeline
        dit = omni_ctx.dit
        od_config, graph_runner = self._kiln_graph_hook_context(omni_ctx)
        graph_mod = self._kiln_load_omni_graph_module()

        called_hooks: set[tuple[int, str]] = set()
        for owner in (runner, pipeline, dit, self, graph_mod):
            if owner is None:
                continue
            for hook_name in _DENOISE_GRAPH_RELEASE_HOOKS:
                fn = _safe_getattr(owner, hook_name, None)
                if callable(fn):
                    key = (id(owner), hook_name)
                    if key in called_hooks:
                        continue
                    called_hooks.add(key)
                    _invoke_graph_hook(
                        fn,
                        runner=runner,
                        pipeline=pipeline,
                        dit=dit,
                        od_config=od_config,
                        graph_runner=graph_runner,
                        reason="kiln_hot_reload",
                        hook_name=hook_name,
                    )

        # Standard vLLM `cudagraph_manager` & CUDAGraphWrapper fallback.
        seen_mgrs: set[int] = set()
        for owner in (runner, pipeline, dit, self):
            mgr = _safe_getattr(owner, "cudagraph_manager", None)
            if mgr is None or id(mgr) in seen_mgrs:
                continue
            seen_mgrs.add(id(mgr))
            rel = _safe_getattr(mgr, "release_graphs", None)
            if callable(rel):
                rel()
            else:
                clr = _safe_getattr(mgr, "clear", None)
                if callable(clr):
                    clr()
                else:
                    graphs = _safe_getattr(mgr, "graphs", None)
                    if isinstance(graphs, dict):
                        graphs.clear()

        try:
            from vllm.compilation.cuda_graph import CUDAGraphWrapper

            CUDAGraphWrapper.clear_all_graphs()
        except Exception:
            pass

        # Reset torch.compile caches so patched DiT / VAE modules re-trace cleanly.
        try:
            import torch

            compiler = getattr(torch, "compiler", None)
            reset_fn = getattr(compiler, "reset", None)
            if callable(reset_fn):
                reset_fn()
        except Exception:
            pass

        vllm_cfg = _safe_getattr(self, "vllm_config", None) or _safe_getattr(runner, "vllm_config", None)
        if vllm_cfg is not None:
            try:
                from vllm.compilation.wrapper import reset_compile_wrapper
                from vllm.config import set_current_vllm_config

                with set_current_vllm_config(vllm_cfg):
                    for comp in (dit, *(omni_ctx.dit_variants.values() if omni_ctx.dit_variants else ())):
                        if comp is not None:
                            reset_compile_wrapper(comp)
            except Exception:
                pass

        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        gc.collect()
        try:
            import torch

            if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "is_available"):
                if torch.accelerator.is_available():
                    torch.accelerator.synchronize()
                    torch.accelerator.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

        if not self._kiln_graphs_released:
            self._kiln_fresh_omni_graph_pool(omni_ctx, graph_mod)
        self._kiln_graphs_released = True

    def _kiln_fresh_omni_graph_pool(self, omni_ctx: OmniContext, graph_mod: Any = None) -> None:
        runner = _safe_getattr(self, "model_runner", None)
        pipeline = omni_ctx.pipeline
        dit = omni_ctx.dit
        od_config, graph_runner = self._kiln_graph_hook_context(omni_ctx)

        for owner in (runner, pipeline, dit, graph_mod):
            if owner is None:
                continue
            for pool_hook in ("switch_to_fresh_graph_pool", "fresh_graph_pool", "reset_graph_pool"):
                fn = _safe_getattr(owner, pool_hook, None)
                if callable(fn):
                    _invoke_graph_hook(
                        fn,
                        runner=runner,
                        pipeline=pipeline,
                        dit=dit,
                        od_config=od_config,
                        graph_runner=graph_runner,
                        hook_name=pool_hook,
                    )

        try:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
            from vllm.compilation.cuda_graph import CUDAGraphWrapper
            from vllm.platforms import current_platform

            platform_cls = type(current_platform)
            if getattr(platform_cls, "_global_graph_pool", None) is not None:
                new_pool = current_platform.graph_pool_handle()
                platform_cls._global_graph_pool = new_pool
                for owner in (runner, pipeline, dit):
                    mgr = _safe_getattr(owner, "cudagraph_manager", None)
                    if mgr is not None and _safe_getattr(mgr, "pool", None) is not None:
                        mgr.pool = new_pool
                for w in [*CUDAGraphWrapper._all_instances, *BreakableCUDAGraphWrapper._all_instances]:
                    w.graph_pool = new_pool
        except Exception:
            pass

    def _kiln_reset_torch_compiler(self) -> None:
        try:
            import torch

            compiler = getattr(torch, "compiler", None)
            reset_fn = getattr(compiler, "reset", None)
            if callable(reset_fn):
                reset_fn()
        except Exception:
            pass

    def _kiln_rebuild_omni_graphs(self, omni_ctx: OmniContext) -> None:
        """Release DiT denoise graphs & compiled code, then recapture into a fresh graph pool."""
        if not self._kiln_graphs_released:
            self._kiln_release_omni_graphs(omni_ctx)
        else:
            self._kiln_reset_torch_compiler()

        runner = _safe_getattr(self, "model_runner", None)
        pipeline = omni_ctx.pipeline
        dit = omni_ctx.dit
        od_config, graph_runner = self._kiln_graph_hook_context(omni_ctx)
        graph_mod = self._kiln_load_omni_graph_module()

        unlocked = False
        lock_ws = None
        try:
            from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

            unlock_workspace()
            unlocked = True
            lock_ws = lock_workspace
        except Exception:
            unlocked = False

        try:
            for owner in (runner, pipeline, dit, self, graph_mod):
                if owner is None:
                    continue
                for hook_name in _DENOISE_GRAPH_RECAPTURE_HOOKS:
                    fn = _safe_getattr(owner, hook_name, None)
                    if callable(fn):
                        _invoke_graph_hook(
                            fn,
                            runner=runner,
                            pipeline=pipeline,
                            dit=dit,
                            od_config=od_config,
                            graph_runner=graph_runner,
                            hook_name=hook_name,
                        )
                        return
            # Fallback to cudagraph_manager capture methods if present.
            for owner in (runner, pipeline, dit):
                mgr = _safe_getattr(owner, "cudagraph_manager", None)
                if mgr is None:
                    continue
                for mname in ("capture_graphs", "capture", "recapture"):
                    fn = _safe_getattr(mgr, mname, None)
                    if callable(fn):
                        fn()
                        return
        finally:
            if unlocked and callable(lock_ws):
                lock_ws()

    def _kiln_reset_omni_state(
        self,
        omni_ctx: OmniContext,
        *,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Clear Diffusion/Omni caches (Cache-DiT, TeaCache, projection/reference/prompt caches) and reset RNG.

        Intentionally does NOT call LLM `reset_prefix_cache`.
        """
        cleared: list[str] = []
        seen_objs: set[int] = set()
        seen_cache_objs: set[int] = set()

        def _reset_cache_obj(label: str, obj: Any) -> None:
            if obj is None or id(obj) in seen_cache_objs or is_offload_placeholder_tensor(obj):
                return
            seen_cache_objs.add(id(obj))
            for mname in ("reset", "clear", "reset_cache", "clear_cache", "invalidate"):
                fn = _safe_getattr(obj, mname, None)
                if callable(fn):
                    fn()
                    cleared.append(f"{label}.{mname}")
                    return
            # Handle vLLM-Omni `RequestScopedCacheDiTRuntime` (`pipeline._cache_dit_runtime`):
            # `disable()` cleanly strips candidate-tainted Cache-DiT hooks and clears `_backend`,
            # allowing the next request's `.prepare(...)` to re-install cleanly.
            inner_backend = _safe_getattr(obj, "_backend", None)
            disable_fn = _safe_getattr(obj, "disable", None)
            is_enabled_attr = _safe_getattr(obj, "is_enabled", False)
            is_enabled_val = bool(is_enabled_attr() if callable(is_enabled_attr) else is_enabled_attr)
            if callable(disable_fn) and (is_enabled_val or inner_backend is not None):
                try:
                    sig = inspect.signature(disable_fn)
                    req_pos = [
                        p
                        for p in sig.parameters.values()
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                        and p.default is inspect.Parameter.empty
                    ]
                except (TypeError, ValueError):
                    req_pos = []
                if not req_pos:
                    disable_fn()
                    cleared.append(f"{label}.disable")
                    return
            if inner_backend is not None and inner_backend is not obj:
                _reset_cache_obj(f"{label}._backend", inner_backend)
            for sub_attr in ("cache", "state", "entries", "store", "_store"):
                sub = _safe_getattr(obj, sub_attr, None)
                if isinstance(sub, (dict, list, set)):
                    sub.clear()
                    cleared.append(f"{label}.{sub_attr}")

        runner = _safe_getattr(self, "model_runner", None)
        roots = [
            runner,
            self,
            omni_ctx.cache_backend,
            omni_ctx.pipeline,
            omni_ctx.dit,
            *(omni_ctx.dit_variants.values() if isinstance(omni_ctx.dit_variants, Mapping) else ()),
            omni_ctx.text_encoder,
            omni_ctx.extra.get("text_encoder_2") if isinstance(omni_ctx.extra, Mapping) else None,
            omni_ctx.video_vae,
            omni_ctx.audio_vae,
            omni_ctx.scheduler,
        ]

        if omni_ctx.cache_backend is not None:
            _reset_cache_obj("cache_backend", omni_ctx.cache_backend)

        for root in roots:
            if root is None:
                continue
            for obj in _iter_submodules_safe(root):
                oid = id(obj)
                if oid in seen_objs:
                    continue
                seen_objs.add(oid)
                obj_label = type(obj).__name__

                for cattr in _CACHE_BACKEND_ATTRS:
                    cobj = _safe_getattr(obj, cattr, None)
                    if cobj is not None and cobj is not obj:
                        _reset_cache_obj(f"{obj_label}.{cattr}", cobj)

                for mattr in _OMNI_CACHE_MAP_ATTRS:
                    mval = _safe_getattr(obj, mattr, None)
                    if mval is None or is_offload_placeholder_tensor(mval):
                        continue
                    if id(mval) in seen_cache_objs:
                        continue
                    seen_cache_objs.add(id(mval))
                    if isinstance(mval, (dict, list, set)):
                        mval.clear()
                        cleared.append(f"{obj_label}.{mattr}")
                    else:
                        clr = _safe_getattr(mval, "clear", None)
                        rst = _safe_getattr(mval, "reset", None)
                        if callable(clr):
                            clr()
                            cleared.append(f"{obj_label}.{mattr}.clear")
                        elif callable(rst):
                            rst()
                            cleared.append(f"{obj_label}.{mattr}.reset")

                for rmeth in _OMNI_EXPLICIT_RESET_METHODS:
                    fn = _safe_getattr(obj, rmeth, None)
                    if callable(fn):
                        fn()
                        cleared.append(f"{obj_label}.{rmeth}")

        # Reset RNG state across runner/pipeline generators and PyTorch.
        rng_reset = False
        eff_seed = int(seed)
        for owner in (runner, omni_ctx.pipeline, self):
            if owner is None:
                continue
            for rhook in ("reset_rng", "reset_generator"):
                fn = _safe_getattr(owner, rhook, None)
                if callable(fn):
                    try:
                        sig = inspect.signature(fn)
                        if len(sig.parameters) >= 1:
                            fn(eff_seed)
                        else:
                            fn()
                    except Exception:
                        fn()
                    rng_reset = True
            gen = _safe_getattr(owner, "generator", None)
            ms = _safe_getattr(gen, "manual_seed", None)
            if callable(ms):
                ms(eff_seed)
                rng_reset = True

        try:
            import torch

            torch.manual_seed(eff_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eff_seed)
            rng_reset = True
        except Exception:
            pass

        return {"cleared": cleared, "rng_reset": rng_reset}


__all__ = [
    "OmniHotReloadExt",
    "decode_probe_value",
    "serialize_probe_value",
]
