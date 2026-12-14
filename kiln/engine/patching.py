"""Engine-agnostic forward-pass, speculator, and Diffusion/Omni snapshot/restore helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kiln.patches import invoke_with_optional_context as invoke_candidate_hook

_SCALAR_ATTR_TYPES = (int, float, bool, str, tuple, type(None))
_PURE_SCALAR_TYPES = (int, float, bool, str, type(None))
_SKIP_CLS_MODULE_PREFIXES = ("builtins", "torch.", "numpy")
_OMNI_PROTECTED_ATTRS: frozenset[str] = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_forward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
        "_is_full_backward_hook",
        "weight",
        "bias",
    }
)


@dataclass
class SpecContext:
    """First-class speculative-decoding handles exposed to candidates on hot reload."""

    engine: str = "unknown"
    speculator: Any = None
    draft_model: Any = None
    draft_models: tuple[Any, ...] = ()
    draft_runners: tuple[Any, ...] = ()
    spec_config: Any = None


@dataclass
class OmniContext:
    """First-class Diffusion/Omni pipeline & component handles exposed to candidates on hot reload."""

    engine: str = "unknown"
    pipeline: Any = None
    dit: Any = None
    dit_variants: dict[str, Any] = field(default_factory=dict)
    text_encoder: Any = None
    video_vae: Any = None
    audio_vae: Any = None
    scheduler: Any = None
    cache_backend: Any = None
    offload_manager: Any = None
    stage_id: int | None = None
    model_role: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def attach_spec_context(model: Any, spec_ctx: SpecContext | None) -> None:
    """Attach `spec_ctx` onto `model._kiln_spec` without failing on restricted objects."""
    if model is None:
        return
    try:
        model._kiln_spec = spec_ctx
    except Exception:
        pass


def detach_spec_context(model: Any) -> None:
    """Remove `_kiln_spec` attribute from `model` during baseline rollback."""
    if model is not None and hasattr(model, "_kiln_spec"):
        try:
            delattr(model, "_kiln_spec")
        except Exception:
            pass


def attach_omni_context(model: Any, omni_ctx: OmniContext | None) -> None:
    """Attach `omni_ctx` onto `model._kiln_omni` without failing on restricted objects."""
    if model is None:
        return
    try:
        model._kiln_omni = omni_ctx
    except Exception:
        pass


def detach_omni_context(model: Any) -> None:
    """Remove `_kiln_omni` attribute from `model` during baseline rollback."""
    if model is not None and hasattr(model, "_kiln_omni"):
        try:
            delattr(model, "_kiln_omni")
        except Exception:
            pass


def is_offload_placeholder_tensor(t: Any) -> bool:
    """Return True if `t` looks like a meta or zero-storage layerwise-offloaded tensor placeholder.

    Never reads tensor elements, invokes `.data`/`.cpu()`/`.numpy()`, or mutates `t`.
    """
    if t is None or isinstance(t, (int, float, bool, str, bytes, dict, list, tuple, set)):
        return False
    try:
        if bool(getattr(t, "_kiln_offloaded", False)) or bool(getattr(t, "_is_offloaded", False)) or bool(
            getattr(t, "is_offloaded", False)
        ):
            return True
    except Exception:
        pass
    try:
        if bool(getattr(t, "is_meta", False)):
            return True
    except Exception:
        pass
    try:
        dev = getattr(t, "device", None)
        if dev is not None:
            dev_type = getattr(dev, "type", None)
            if dev_type == "meta":
                return True
            if isinstance(dev, str) and dev.strip().lower().split(":", 1)[0] == "meta":
                return True
    except Exception:
        pass

    numel: int | None = None
    try:
        n_attr = getattr(t, "numel", None)
        if callable(n_attr):
            val = n_attr()
            if isinstance(val, int):
                numel = val
        elif isinstance(n_attr, int):
            numel = n_attr
    except Exception:
        numel = None
    if numel is None:
        try:
            shape = getattr(t, "shape", None)
            if isinstance(shape, (tuple, list)) and all(isinstance(d, int) for d in shape):
                prod = 1
                for d in shape:
                    prod *= d
                numel = prod
        except Exception:
            numel = None

    try:
        u_storage = getattr(t, "untyped_storage", None)
        if callable(u_storage):
            st = u_storage()
            nb_attr = getattr(st, "nbytes", None)
            nbytes = nb_attr() if callable(nb_attr) else nb_attr
            if isinstance(nbytes, int) and nbytes == 0 and (numel is None or numel > 0):
                return True
    except Exception:
        pass

    try:
        storage = getattr(t, "storage", None)
        if callable(storage):
            st = storage()
            sz_attr = getattr(st, "size", None)
            sz = sz_attr() if callable(sz_attr) else sz_attr
            if isinstance(sz, int) and sz == 0 and (numel is None or numel > 0):
                return True
    except Exception:
        pass

    return False


def _iter_modules(root: Any):
    if root is None:
        return
    if hasattr(root, "named_modules") and callable(root.named_modules):
        for _, sub in root.named_modules():
            if sub is not None:
                yield sub
    else:
        yield root


def snapshot_forwards(model: Any, *extra_roots: Any) -> list[tuple]:
    """Capture original instance and class `.forward` bindings across `model` and any extra roots."""
    snap: list[tuple] = []
    seen: set[int] = set()
    for root in (model, *extra_roots):
        for sub in _iter_modules(root):
            sid = id(sub)
            if sid in seen:
                continue
            seen.add(sid)
            inst_dict = getattr(sub, "__dict__", None)
            had_inst = isinstance(inst_dict, dict) and "forward" in inst_dict
            inst_fwd = inst_dict.get("forward") if had_inst else None
            cls = type(sub)
            cls_fwd = getattr(cls, "forward", None)
            snap.append((sub, had_inst, inst_fwd, cls, cls_fwd))
    return snap


def restore_forwards(snap: list[tuple] | None) -> None:
    """Restore `.forward` bindings captured by `snapshot_forwards`."""
    if not snap:
        return
    for sub, had_inst, inst_fwd, cls, cls_fwd in snap:
        inst_dict = getattr(sub, "__dict__", None)
        if isinstance(inst_dict, dict):
            if had_inst:
                inst_dict["forward"] = inst_fwd
            else:
                inst_dict.pop("forward", None)
        if cls_fwd is not None and getattr(cls, "forward", None) is not cls_fwd:
            try:
                cls.forward = cls_fwd
            except (AttributeError, TypeError):
                pass


def _is_snapshotable_inst_val(val: Any) -> bool:
    return isinstance(val, _SCALAR_ATTR_TYPES) or callable(val)


def _is_snapshotable_cls_val(val: Any) -> bool:
    return callable(val) or isinstance(val, (staticmethod, classmethod))


def snapshot_speculator_bindings(spec_ctx: SpecContext | None) -> list[tuple]:
    """Snapshot mutable scalar/callable instance attrs and user-class methods on speculator & drafters.

    Never copies or clones tensor weights/buffers. Guarantees monkey-patched speculator/draft class
    methods (e.g. `_sample_sequential`, `embed_block`) and runtime config knobs (`num_speculative_steps`)
    roll back cleanly even if a candidate omits `restore()`.
    """
    if spec_ctx is None:
        return []
    objs: list[Any] = []
    seen_objs: set[int] = set()

    def _add_obj(obj: Any) -> None:
        if obj is None or id(obj) in seen_objs:
            return
        seen_objs.add(id(obj))
        objs.append(obj)

    _add_obj(spec_ctx.speculator)
    for runner in spec_ctx.draft_runners or ():
        _add_obj(runner)
    for dm in spec_ctx.draft_models or ():
        for sub in _iter_modules(dm):
            _add_obj(sub)
    if spec_ctx.draft_model is not None:
        for sub in _iter_modules(spec_ctx.draft_model):
            _add_obj(sub)

    inst_snaps: list[tuple] = []
    cls_snaps: list[tuple] = []
    seen_cls: set[int] = set()

    for obj in objs:
        inst_dict = getattr(obj, "__dict__", None)
        if isinstance(inst_dict, dict):
            orig_keys = set(inst_dict.keys())
            saved_vals = {
                k: v
                for k, v in inst_dict.items()
                if not k.startswith("_kiln_") and _is_snapshotable_inst_val(v)
            }
            inst_snaps.append(("inst", obj, orig_keys, saved_vals))

        cls = type(obj)
        cid = id(cls)
        if cid in seen_cls:
            continue
        seen_cls.add(cid)
        mod_name = getattr(cls, "__module__", "") or ""
        if any(mod_name == p.rstrip(".") or mod_name.startswith(p) for p in _SKIP_CLS_MODULE_PREFIXES):
            continue
        cls_dict = getattr(cls, "__dict__", None)
        if cls_dict is None:
            continue
        orig_cls_keys = set(cls_dict.keys())
        saved_cls_vals = {
            k: v
            for k, v in cls_dict.items()
            if not k.startswith("_kiln_") and _is_snapshotable_cls_val(v)
        }
        cls_snaps.append(("cls", cls, orig_cls_keys, saved_cls_vals))

    return [*inst_snaps, *cls_snaps]


def restore_speculator_bindings(snap: list[tuple] | None) -> None:
    """Restore instance scalar/callable bindings and class methods captured by `snapshot_speculator_bindings`."""
    if not snap:
        return
    for entry in snap:
        kind, target, orig_keys, saved_vals = entry
        if kind == "inst":
            inst_dict = getattr(target, "__dict__", None)
            if not isinstance(inst_dict, dict):
                continue
            for k in list(inst_dict.keys()):
                if k not in orig_keys and not k.startswith("_kiln_") and _is_snapshotable_inst_val(inst_dict[k]):
                    inst_dict.pop(k, None)
            for k, v in saved_vals.items():
                if k not in inst_dict or inst_dict[k] is not v:
                    inst_dict[k] = v
        elif kind == "cls":
            cls_dict = getattr(target, "__dict__", None)
            if cls_dict is None:
                continue
            for k in list(cls_dict.keys()):
                if k not in orig_keys and not k.startswith("_kiln_") and _is_snapshotable_cls_val(cls_dict[k]):
                    try:
                        delattr(target, k)
                    except (AttributeError, TypeError):
                        pass
            for k, v in saved_vals.items():
                cur = cls_dict.get(k, None)
                if k not in cls_dict or cur is not v:
                    try:
                        setattr(target, k, v)
                    except (AttributeError, TypeError):
                        pass


def _is_tensor_like(val: Any) -> bool:
    if isinstance(val, _PURE_SCALAR_TYPES):
        return False
    if is_offload_placeholder_tensor(val):
        return True
    cls_mod = getattr(type(val), "__module__", "") or ""
    cls_name = getattr(type(val), "__name__", "") or ""
    if cls_mod.startswith("torch") and any(
        tok in cls_name for tok in ("Tensor", "Parameter", "Storage")
    ):
        return True
    if cls_mod.startswith("numpy") and cls_name == "ndarray":
        return True
    return False


def _is_safe_omni_inst_val(val: Any) -> bool:
    if _is_tensor_like(val):
        return False
    if isinstance(val, _PURE_SCALAR_TYPES):
        return True
    if isinstance(val, tuple):
        return all(isinstance(x, _PURE_SCALAR_TYPES) for x in val)
    return callable(val)


def _is_omni_protected_key(key: str) -> bool:
    return (
        key in _OMNI_PROTECTED_ATTRS
        or key.startswith("_kiln_")
        or key.startswith("_forward_")
        or key.startswith("_backward_")
    )


def snapshot_omni_bindings(omni_ctx: OmniContext | None) -> list[tuple]:
    """Snapshot `.forward`, scalar/callable instance attrs, and user-class methods across an `OmniContext`.

    Offload-safe: NEVER dereferences or mutates tensor/parameter weights and NEVER touches
    `_forward_pre_hooks`, `_forward_hooks`, `_parameters`, `_buffers`, or `_modules` installed
    by layerwise CPU offload managers.
    """
    if omni_ctx is None:
        return []

    roots: list[Any] = [
        omni_ctx.pipeline,
        omni_ctx.dit,
        *(omni_ctx.dit_variants.values() if isinstance(omni_ctx.dit_variants, dict) else ()),
        omni_ctx.text_encoder,
        omni_ctx.video_vae,
        omni_ctx.audio_vae,
        omni_ctx.scheduler,
        omni_ctx.cache_backend,
        omni_ctx.offload_manager,
    ]

    objs: list[Any] = []
    seen_objs: set[int] = set()
    for root in roots:
        for sub in _iter_modules(root):
            sid = id(sub)
            if sid in seen_objs:
                continue
            seen_objs.add(sid)
            objs.append(sub)

    fwd_snaps: list[tuple] = []
    inst_snaps: list[tuple] = []
    cls_snaps: list[tuple] = []
    seen_cls: set[int] = set()

    for obj in objs:
        inst_dict = getattr(obj, "__dict__", None)
        had_inst_fwd = isinstance(inst_dict, dict) and "forward" in inst_dict
        inst_fwd = inst_dict.get("forward") if had_inst_fwd else None
        cls = type(obj)
        cls_fwd = getattr(cls, "forward", None)
        fwd_snaps.append(("fwd", obj, had_inst_fwd, inst_fwd, cls, cls_fwd))

        if isinstance(inst_dict, dict):
            orig_keys = set(inst_dict.keys())
            saved_vals = {
                k: v
                for k, v in inst_dict.items()
                if not _is_omni_protected_key(k) and _is_safe_omni_inst_val(v)
            }
            inst_snaps.append(("inst", obj, orig_keys, saved_vals))

        cid = id(cls)
        if cid in seen_cls:
            continue
        seen_cls.add(cid)
        mod_name = getattr(cls, "__module__", "") or ""
        if any(mod_name == p.rstrip(".") or mod_name.startswith(p) for p in _SKIP_CLS_MODULE_PREFIXES):
            continue
        cls_dict = getattr(cls, "__dict__", None)
        if cls_dict is None:
            continue
        orig_cls_keys = set(cls_dict.keys())
        saved_cls_vals = {
            k: v
            for k, v in cls_dict.items()
            if not _is_omni_protected_key(k) and _is_snapshotable_cls_val(v)
        }
        cls_snaps.append(("cls", cls, orig_cls_keys, saved_cls_vals))

    return [*fwd_snaps, *inst_snaps, *cls_snaps]


def restore_omni_bindings(snap: list[tuple] | None) -> None:
    """Restore `.forward`, scalar/callable instance attrs, and class methods from `snapshot_omni_bindings`."""
    if not snap:
        return
    for entry in snap:
        kind = entry[0]
        if kind == "fwd":
            _, sub, had_inst_fwd, inst_fwd, cls, cls_fwd = entry
            inst_dict = getattr(sub, "__dict__", None)
            if isinstance(inst_dict, dict):
                if had_inst_fwd:
                    inst_dict["forward"] = inst_fwd
                else:
                    inst_dict.pop("forward", None)
            if cls_fwd is not None and getattr(cls, "forward", None) is not cls_fwd:
                try:
                    cls.forward = cls_fwd
                except (AttributeError, TypeError):
                    pass
        elif kind == "inst":
            _, target, orig_keys, saved_vals = entry
            inst_dict = getattr(target, "__dict__", None)
            if not isinstance(inst_dict, dict):
                continue
            for k in list(inst_dict.keys()):
                if (
                    k not in orig_keys
                    and not _is_omni_protected_key(k)
                    and _is_safe_omni_inst_val(inst_dict[k])
                ):
                    inst_dict.pop(k, None)
            for k, v in saved_vals.items():
                if not _is_omni_protected_key(k) and (k not in inst_dict or inst_dict[k] is not v):
                    inst_dict[k] = v
        elif kind == "cls":
            _, target, orig_keys, saved_vals = entry
            cls_dict = getattr(target, "__dict__", None)
            if cls_dict is None:
                continue
            for k in list(cls_dict.keys()):
                if (
                    k not in orig_keys
                    and not _is_omni_protected_key(k)
                    and _is_snapshotable_cls_val(cls_dict[k])
                ):
                    try:
                        delattr(target, k)
                    except (AttributeError, TypeError):
                        pass
            for k, v in saved_vals.items():
                if _is_omni_protected_key(k):
                    continue
                cur = cls_dict.get(k, None)
                if k not in cls_dict or cur is not v:
                    try:
                        setattr(target, k, v)
                    except (AttributeError, TypeError):
                        pass


__all__ = [
    "OmniContext",
    "SpecContext",
    "attach_omni_context",
    "attach_spec_context",
    "detach_omni_context",
    "detach_spec_context",
    "invoke_candidate_hook",
    "is_offload_placeholder_tensor",
    "restore_forwards",
    "restore_omni_bindings",
    "restore_speculator_bindings",
    "snapshot_forwards",
    "snapshot_omni_bindings",
    "snapshot_speculator_bindings",
]
