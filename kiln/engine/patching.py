"""Engine-agnostic forward-pass and speculator snapshot/restore helpers for candidate hot reload."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kiln.patches import invoke_with_optional_spec as invoke_candidate_hook

_SCALAR_ATTR_TYPES = (int, float, bool, str, tuple, type(None))
_SKIP_CLS_MODULE_PREFIXES = ("builtins", "torch.", "numpy")


@dataclass
class SpecContext:
    """First-class speculative-decoding handles exposed to candidates on hot reload."""

    engine: str = "unknown"
    speculator: Any = None
    draft_model: Any = None
    draft_models: tuple[Any, ...] = ()
    draft_runners: tuple[Any, ...] = ()
    spec_config: Any = None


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


__all__ = [
    "SpecContext",
    "attach_spec_context",
    "detach_spec_context",
    "invoke_candidate_hook",
    "restore_forwards",
    "restore_speculator_bindings",
    "snapshot_forwards",
    "snapshot_speculator_bindings",
]
