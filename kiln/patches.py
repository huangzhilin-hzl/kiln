"""Modular patch contract, AST metadata/conflict inspector, and orthogonal candidate composer."""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import math
import os
import re
import sys
import types
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


VALID_PATCH_PHASES = (
    "all",
    "prefill",
    "decode",
    "draft",
    "verify",
    "spec_policy",
    "text_encode",
    "denoise",
    "dit_attn",
    "vae_decode",
    "audio_vae",
    "cache_policy",
    "offload_policy",
)
DECODE_SIDE_PHASES = ("decode", "draft", "verify", "spec_policy")
DIFFUSION_PATCH_PHASES = (
    "text_encode",
    "denoise",
    "dit_attn",
    "vae_decode",
    "audio_vae",
    "cache_policy",
    "offload_policy",
)
DENOISE_SIDE_PHASES = ("denoise", "dit_attn", "cache_policy", "offload_policy")


def normalize_pd_role(role: str | None) -> str:
    """Normalize PD role strings to `'prefill'`, `'decode'`, or `'both'`."""
    val = (role or "").strip().lower()
    if val in ("prefill", "prefill_only", "kv_producer"):
        return "prefill"
    if val in ("decode", "decode_only", "kv_consumer"):
        return "decode"
    return "both"


def current_pd_role(model: Any = None) -> str:
    """Return active PD execution role (`'prefill'`, `'decode'`, or `'both'`)."""
    if model is not None:
        attr = getattr(model, "_kiln_pd_role", None)
        if isinstance(attr, str) and attr.strip():
            return normalize_pd_role(attr)
    return normalize_pd_role(os.environ.get("KILN_PD_ROLE"))


def current_spec_context(model: Any = None) -> Any:
    """Return the active `SpecContext` attached to `model`, or `None` if absent."""
    if model is None:
        return None
    return getattr(model, "_kiln_spec", None)


def current_omni_context(model: Any = None) -> Any:
    """Return the active `OmniContext` attached to `model`, or `None` if absent."""
    if model is None:
        return None
    return getattr(model, "_kiln_omni", None)


def _current_diffusion_stage(model: Any = None, ctx: Any = None) -> str | None:
    """Return active diffusion stage name if attached to `model`, `ctx`, or `KILN_DIFFUSION_STAGE`."""
    if model is not None:
        attr = getattr(model, "_kiln_stage", None)
        if isinstance(attr, str) and attr.strip():
            return attr.strip().lower()
    if ctx is not None:
        role = getattr(ctx, "model_role", None)
        if isinstance(role, str) and role.strip():
            return role.strip().lower()
    env_stage = os.environ.get("KILN_DIFFUSION_STAGE")
    if isinstance(env_stage, str) and env_stage.strip():
        return env_stage.strip().lower()
    return None


def invoke_with_optional_context(fn: Callable, model: Any, ctx: Any = None) -> Any:
    """Call `fn(model)` or `fn(model, ctx)` (or keyword `spec_ctx`/`omni_ctx`/`ctx`) per `fn`'s signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(model)
    params = list(sig.parameters.values())
    pos_count = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if pos_count >= 2 or has_varargs:
        return fn(model, ctx)
    names = {p.name for p in params}
    for kw in ("omni_ctx", "spec_ctx", "ctx", "omni", "spec", "context"):
        if kw in names:
            return fn(model, **{kw: ctx})
    return fn(model)


def invoke_with_optional_spec(fn: Callable, model: Any, spec_ctx: Any = None) -> Any:
    """Backward-compatible wrapper over `invoke_with_optional_context` for `SpecContext`."""
    return invoke_with_optional_context(fn, model, spec_ctx)


def _resolve_patch_phase(phase: str, regime: str) -> str:
    p = str(phase or "all").strip().lower() or "all"
    if p == "both":
        p = "all"
    elif p in ("propose", "drafter"):
        p = "draft"
    elif p == "target_verify":
        p = "verify"
    elif p == "policy":
        p = "spec_policy"
    elif p in ("text_encoder",):
        p = "text_encode"
    elif p in ("dit", "dit_step"):
        p = "denoise"
    elif p in ("vae", "video_vae"):
        p = "vae_decode"
    elif p in ("cache",):
        p = "cache_policy"
    elif p in ("offload",):
        p = "offload_policy"
    if p == "all":
        reg = str(regime or "").strip().lower()
        if reg in ("prefill", "prefill_only"):
            p = "prefill"
        elif reg in ("decode", "decode_only"):
            p = "decode"
        elif reg in ("draft", "draft_only"):
            p = "draft"
        elif reg in ("verify", "verify_only"):
            p = "verify"
        elif reg == "spec_policy":
            p = "spec_policy"
        elif reg in DIFFUSION_PATCH_PHASES:
            p = reg
    if p not in VALID_PATCH_PHASES:
        raise ValueError(f"Unsupported patch phase {phase!r}; expected one of {VALID_PATCH_PHASES}")
    return p


class PatchConflictError(ValueError):
    """Raised when merging candidates that target overlapping patches or symbols."""

    def __init__(self, conflicts: list[dict]):
        self.conflicts = conflicts
        summary = ", ".join(
            f"{c['kind']}:{c['target']} ({c['job_a']} vs {c['job_b']})" for c in conflicts
        )
        super().__init__(f"Patch conflict(s) detected: {summary}")


@dataclass(frozen=True)
class PatchSpec:
    """Declarative metadata attached to a modular patch function via `@kiln_patch`."""

    name: str
    regime: str = "all"
    targets: tuple[str, ...] = ()
    description: str = ""
    returns_forward: bool = False
    phase: str = "all"


def patch_matches_pd_role(spec: PatchSpec | None, pd_role: str) -> bool:
    """Return True if `spec` should be installed on an instance serving `pd_role`."""
    role = normalize_pd_role(pd_role)
    if spec is None or role == "both" or spec.phase == "all":
        return True
    if role == "prefill":
        return spec.phase == "prefill"
    if role == "decode":
        return spec.phase in DECODE_SIDE_PHASES
    return False


def _normalize_diffusion_stage(stage: str | None) -> str:
    val = (stage or "").strip().lower()
    if not val or val in ("all", "both", "full", "e2e"):
        return "all"
    if val in ("text_encode", "text_encoder", "encode"):
        return "text_encode"
    if val in ("denoise", "dit", "dit_step", "transformer"):
        return "denoise"
    if val in ("dit_attn",):
        return "dit_attn"
    if val in ("vae_decode", "video_vae", "vae"):
        return "vae_decode"
    if val in ("audio_vae", "audio_decode", "audio"):
        return "audio_vae"
    if val in ("cache_policy", "cache"):
        return "cache_policy"
    if val in ("offload_policy", "offload"):
        return "offload_policy"
    if val in ("prefill", "prefill_only", "kv_producer"):
        return "prefill"
    if val in ("decode", "decode_only", "kv_consumer"):
        return "decode"
    return val


def patch_matches_stage(spec: PatchSpec | None, stage: str | None) -> bool:
    """Return True if `spec` applies to a Diffusion/Omni pipeline `stage` (or PD role)."""
    norm = _normalize_diffusion_stage(stage)
    if spec is None or norm == "all" or spec.phase == "all":
        return True
    if norm in ("prefill", "decode"):
        return patch_matches_pd_role(spec, norm)
    if norm == "denoise":
        return spec.phase in DENOISE_SIDE_PHASES
    return spec.phase == norm


def kiln_patch(
    name: str,
    *,
    regime: str = "all",
    phase: str = "all",
    targets: Sequence[str] = (),
    description: str = "",
    returns_forward: bool = False,
) -> Callable[[Callable], Callable]:
    """Mark a modular patch callable with its orthogonal name, regime, PD phase, and patched targets."""
    clean_regime = str(regime).strip() or "all"
    resolved_phase = _resolve_patch_phase(phase, clean_regime)
    spec = PatchSpec(
        name=str(name).strip(),
        regime=clean_regime,
        targets=tuple(str(t).strip() for t in targets if str(t).strip()),
        description=str(description).strip(),
        returns_forward=bool(returns_forward),
        phase=resolved_phase,
    )

    def _decorator(fn: Callable) -> Callable:
        fn.__kiln_patch__ = spec
        return fn

    return _decorator


def _discover_patches(namespace_or_patches: Mapping[str, Any] | Sequence[Callable]) -> list[Callable]:
    if isinstance(namespace_or_patches, Mapping):
        explicit = namespace_or_patches.get("KILN_PATCHES")
        if isinstance(explicit, (list, tuple)):
            return [fn for fn in explicit if callable(fn)]
        return [
            val
            for val in namespace_or_patches.values()
            if callable(val) and isinstance(getattr(val, "__kiln_patch__", None), PatchSpec)
        ]
    return [fn for fn in namespace_or_patches if callable(fn)]


def make_composite_forward(
    namespace_or_patches: Mapping[str, Any] | Sequence[Callable],
) -> tuple[Callable[..., Any], Callable[..., None]]:
    """Build `(make_forward, restore)` from `@kiln_patch` functions with LIFO rollback."""
    patches = _discover_patches(namespace_or_patches)
    applied_undos: list[Callable[..., Any]] = []

    def _run_undos(model: Any, ctx: Any = None) -> list[BaseException]:
        errors: list[BaseException] = []
        eff_ctx = ctx if ctx is not None else (current_spec_context(model) or current_omni_context(model))
        while applied_undos:
            undo = applied_undos.pop()
            try:
                invoke_with_optional_context(undo, model, eff_ctx)
            except BaseException as exc:
                errors.append(exc)
        return errors

    def make_forward(model: Any, ctx: Any = None):
        applied_undos.clear()
        root_forward = None
        active_role = current_pd_role(model)
        eff_ctx = ctx if ctx is not None else (current_spec_context(model) or current_omni_context(model))
        active_stage = _current_diffusion_stage(model, eff_ctx)
        try:
            for patch_fn in patches:
                spec = getattr(patch_fn, "__kiln_patch__", None)
                if isinstance(spec, PatchSpec):
                    if active_role != "both" and not patch_matches_pd_role(spec, active_role):
                        continue
                    if active_stage is not None and not patch_matches_stage(spec, active_stage):
                        continue
                res = invoke_with_optional_context(patch_fn, model, eff_ctx)
                undo_fn = None
                if isinstance(spec, PatchSpec) and spec.returns_forward:
                    if isinstance(res, tuple) and len(res) == 2:
                        cand_fwd, undo_fn = res
                    else:
                        cand_fwd = res
                    if cand_fwd is not None:
                        model.forward = cand_fwd
                        root_forward = cand_fwd
                elif isinstance(res, tuple) and len(res) == 2 and (res[0] is None or callable(res[0])):
                    cand_fwd, undo_fn = res
                    if cand_fwd is not None:
                        model.forward = cand_fwd
                        root_forward = cand_fwd
                elif callable(res):
                    undo_fn = res
                if callable(undo_fn):
                    applied_undos.append(undo_fn)
        except BaseException:
            _run_undos(model, eff_ctx)
            raise
        return root_forward

    def restore(model: Any, ctx: Any = None) -> None:
        errors = _run_undos(model, ctx)
        if errors:
            raise errors[0]

    return make_forward, restore


# --------------------------------------------------------------------------- Static AST inspection
_CANONICAL_TAG_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dspark", ("dspark", "markov_head", "embed_block")),
    ("mtp", ("mtp", "multi_token", "eagle", "dflash", "dfly")),
    ("spec_verify", ("spec_verify", "tree_verify", "rejection_sampler", "spec_sampler", "gumbel")),
    ("spec_policy", ("spec_policy", "num_speculative", "draft_steps", "tree_mask")),
    ("mhc", ("mhc", "post_collapse", "coefficients", "all_reduce_mhc")),
    ("gemv", ("gemv", "mxfp8_gemv", "wo_a", "wo_b")),
    ("moe_router", ("router", "topk", "dsv4_topk")),
    ("moe", ("moe", "humming", "experts", "grouped_gemm")),
    ("mla_rope", ("mla_rope", "inverse_rope", "rotary")),
    ("mla", ("mla", "flashmla", "sparse_mla")),
    ("dit", ("dit_block", "ditblock", "dit_attn", "dit_model", "diffusion_transformer", "mmdit")),
    ("adaln", ("adaln", "ada_ln", "indexed_mod", "modulation")),
    ("rope_3d", ("rope_3d", "rope3d", "rotary_3d", "3d_rope", "qk_norm_rope")),
    ("sparse_attn", ("sparse_attn", "sparse_video_attn", "block_sparse", "vsa_h3")),
    ("subblock", ("subblock", "sub_block")),
    ("rainfusion", ("rainfusion", "rain_fusion")),
    ("cache_dit", ("cache_dit", "cachedit", "dbcache", "taylorseer")),
    ("teacache", ("teacache", "tea_cache")),
    ("ulysses_sp", ("ulysses_sp", "ulysses", "seq_parallel_ulysses")),
    ("ring_attn", ("ring_attn", "ring_attention", "ring_p2p", "ring_sp")),
    ("conv3d", ("conv3d", "conv_3d", "causal_conv3d", "upsample3d")),
    ("video_vae", ("video_vae", "vae_decode", "autoencoder_kl", "causal_vae")),
    ("audio_vae", ("audio_vae", "audio_decode", "vocoder", "mel_vae")),
    ("qwen_vl", ("qwen_vl", "qwen3_vl", "qwen2_vl", "text_encoder")),
    ("offload", ("offload", "layerwise_dlo", "dlo_manager", "cpu_offload")),
    ("attention", ("attention", "attn", "flashinfer", "flash_attn")),
    ("all_reduce", ("allreduce", "all_reduce", "multicast", "symm_mem", "nccl")),
    ("embed", ("embed", "lm_head", "vocab_parallel")),
    ("engram", ("engram",)),
    ("norm", ("rmsnorm", "layernorm")),
)


def _literal_str_seq(node: ast.AST) -> list[str]:
    try:
        val = ast.literal_eval(node)
    except Exception:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if isinstance(x, str) and x.strip()]
    return []


def _literal_num(node: ast.AST) -> float | None:
    try:
        val = ast.literal_eval(node)
    except Exception:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) and f > 0 else None
    return None


def _literal_bucket_map(node: ast.AST) -> dict[str, float]:
    try:
        val = ast.literal_eval(node)
    except Exception:
        return {}
    if not isinstance(val, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in val.items():
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if math.isfinite(fv) and fv > 0:
                out[k] = fv
    return out


def _attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _is_kiln_patch_decorator(dec: ast.AST) -> ast.Call | None:
    if not isinstance(dec, ast.Call):
        return None
    fn = dec.func
    if isinstance(fn, ast.Name) and fn.id == "kiln_patch":
        return dec
    if isinstance(fn, ast.Attribute) and fn.attr == "kiln_patch":
        return dec
    return None


def _extract_decorator_patch(call: ast.Call) -> dict[str, Any]:
    name = ""
    if call.args:
        strs = _literal_str_seq(call.args[0])
        if strs:
            name = strs[0]
    regime = "all"
    phase = "all"
    targets: list[str] = []
    for kw in call.keywords:
        if kw.arg == "name":
            strs = _literal_str_seq(kw.value)
            if strs:
                name = strs[0]
        elif kw.arg == "regime":
            strs = _literal_str_seq(kw.value)
            if strs:
                regime = strs[0]
        elif kw.arg == "phase":
            strs = _literal_str_seq(kw.value)
            if strs:
                phase = strs[0]
        elif kw.arg == "targets":
            targets.extend(_literal_str_seq(kw.value))
    try:
        resolved_phase = _resolve_patch_phase(phase, regime)
    except ValueError:
        resolved_phase = "all"
    return {"name": name, "regime": regime, "phase": resolved_phase, "targets": targets}


_DIT_WORD_RE = re.compile(r"(?:^|[^a-z])dit(?:$|[^a-z])")


def _infer_tags(tokens: Sequence[str]) -> list[str]:
    joined_raw = " ".join(tokens)
    joined = joined_raw.lower()
    out: list[str] = []
    for tag, keywords in _CANONICAL_TAG_KEYWORDS:
        if any(kw in joined for kw in keywords):
            out.append(tag)
        elif tag == "dit" and ("DiT" in joined_raw or _DIT_WORD_RE.search(joined)):
            out.append(tag)
    return out


def _func_tail_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_composite_forward_rhs(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Call):
        return _func_tail_name(node.func) == "make_composite_forward"
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
        return _func_tail_name(node.value.func) == "make_composite_forward"
    return False


def _iter_toplevel_exec_nodes(stmts: Sequence[ast.stmt]):
    """Yield AST nodes executed at module import time (stopping at def/class boundaries)."""
    stack = list(reversed(stmts))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield cur
        for child in reversed(list(ast.iter_child_nodes(cur))):
            stack.append(child)


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_target_names(elt))
        return out
    return []


def _strip_docstring_from_body(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _normalized_func_ast_sha256(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Hash a function AST ignoring line numbers, formatting, comments, and leading docstrings."""
    cloned = copy.deepcopy(node)
    cloned.body = _strip_docstring_from_body(list(cloned.body))
    dumped = ast.dump(cloned, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def _iter_embedded_parent_sources(tree: ast.Module) -> list[tuple[str, str]]:
    """Extract embedded `(job_id, source)` specs generated by `compose_candidates` / `compose_pd_pair`."""
    embedded: list[tuple[str, str]] = []
    for stmt in tree.body:
        name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name, val_node = stmt.target.id, stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name, val_node = stmt.targets[0].id, stmt.value
        if name not in ("_PARENT_SPECS", "_PREFILL_SPEC", "_DECODE_SPEC") or val_node is None:
            continue
        try:
            val = ast.literal_eval(val_node)
        except Exception:
            continue
        if name == "_PARENT_SPECS" and isinstance(val, (list, tuple)):
            for item in val:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], str)
                ):
                    embedded.append((item[0], item[1]))
        elif name in ("_PREFILL_SPEC", "_DECODE_SPEC") and isinstance(val, (list, tuple)) and len(val) == 2:
            if isinstance(val[0], str) and isinstance(val[1], str):
                embedded.append((val[0], val[1]))
    return embedded


def extract_function_ast_hashes(source: str, *, _depth: int = 0) -> dict[str, str]:
    """Return `{func_or_patch_key: sha256}` for top-level functions, class methods, `@kiln_patch` targets, and embedded ensembles."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}

    out: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            digest = _normalized_func_ast_sha256(stmt)
            out[stmt.name] = digest
            for dec in stmt.decorator_list:
                call = _is_kiln_patch_decorator(dec)
                if call is not None:
                    pinfo = _extract_decorator_patch(call)
                    if pinfo.get("name"):
                        out[f"patch:{pinfo['name']}"] = digest
        elif isinstance(stmt, ast.ClassDef):
            for child in stmt.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{stmt.name}.{child.name}"] = _normalized_func_ast_sha256(child)
    if _depth < 4:
        for _jid, emb_src in _iter_embedded_parent_sources(tree):
            for k, v in extract_function_ast_hashes(emb_src, _depth=_depth + 1).items():
                out.setdefault(k, v)
    return out


def parse_merge_spec(spec: str) -> tuple[str, list[str] | None]:
    """Parse `<job_id>` or `<job_id>:<patch1>,<patch2>` into `(job_id, patch_names | None)`."""
    raw = str(spec).strip()
    if not raw:
        raise ValueError("Empty merge job specification")
    if ":" not in raw:
        return raw, None
    jid, patch_part = raw.split(":", 1)
    jid = jid.strip()
    if not jid:
        raise ValueError(f"Missing job ID in merge specification {spec!r}")
    patches = [p.strip() for p in patch_part.split(",") if p.strip()]
    if not patches:
        raise ValueError(f"Empty patch selection in merge specification {spec!r}")
    return jid, patches


def select_candidate_patches(source: str, patch_names: Sequence[str]) -> str:
    """Return a filtered candidate source keeping only the requested `@kiln_patch` names."""
    wanted = [str(p).strip() for p in patch_names if str(p).strip()]
    if not wanted:
        raise ValueError("patch_names must not be empty")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"Candidate source has invalid Python syntax: {exc}") from exc

    patch_defs: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, list[ast.AST]]] = []
    available: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        k_decs: list[ast.AST] = []
        pname = ""
        for dec in stmt.decorator_list:
            call = _is_kiln_patch_decorator(dec)
            if call is not None:
                k_decs.append(dec)
                info = _extract_decorator_patch(call)
                if info.get("name"):
                    pname = info["name"]
        if k_decs:
            key = pname or stmt.name
            patch_defs.append((stmt, key, k_decs))
            available[key] = stmt

    if not available:
        raise ValueError("Candidate does not declare any top-level @kiln_patch functions for selective merge")
    missing = [p for p in wanted if p not in available]
    if missing:
        raise ValueError(
            f"Patch(es) {missing!r} not found in candidate; available: {sorted(available)}"
        )

    wanted_set = set(wanted)
    selected_fn_names = [fn.name for fn, key, _ in patch_defs if key in wanted_set]
    dropped_fns = [(fn, k_decs) for fn, key, k_decs in patch_defs if key not in wanted_set]
    if not dropped_fns:
        return source

    dropped_node_ids = {id(fn) for fn, _ in dropped_fns}

    # Check which dropped function names are referenced by any kept top-level statement
    # (excluding explicit `KILN_PATCHES = [...]`, which we rewrite below).
    kiln_patches_stmts: list[ast.stmt] = []
    referenced_names: set[str] = set()
    for stmt in tree.body:
        if id(stmt) in dropped_node_ids:
            continue
        is_kp_assign = (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "KILN_PATCHES"
        ) or (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "KILN_PATCHES"
        )
        if is_kp_assign:
            kiln_patches_stmts.append(stmt)
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                referenced_names.add(node.id)

    lines = source.splitlines(keepends=True)
    remove_lines: set[int] = set()
    replace_lines: dict[int, str] = {}

    for fn, k_decs in dropped_fns:
        if fn.name not in referenced_names:
            start_ln = min([fn.lineno, *(getattr(d, "lineno", fn.lineno) for d in fn.decorator_list)])
            end_ln = getattr(fn, "end_lineno", fn.lineno) or fn.lineno
            for ln in range(start_ln, end_ln + 1):
                remove_lines.add(ln)
        else:
            for dec in k_decs:
                start_ln = getattr(dec, "lineno", fn.lineno)
                end_ln = getattr(dec, "end_lineno", start_ln) or start_ln
                for ln in range(start_ln, end_ln + 1):
                    remove_lines.add(ln)

    for stmt in kiln_patches_stmts:
        start_ln = stmt.lineno
        end_ln = getattr(stmt, "end_lineno", start_ln) or start_ln
        replace_lines[start_ln] = f"KILN_PATCHES = [{', '.join(selected_fn_names)}]\n"
        for ln in range(start_ln + 1, end_ln + 1):
            remove_lines.add(ln)

    new_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if idx in replace_lines:
            new_lines.append(replace_lines[idx])
        elif idx not in remove_lines:
            new_lines.append(line)

    filtered = "".join(new_lines)
    try:
        ast.parse(filtered)
    except SyntaxError as exc:
        raise ValueError(f"Filtered candidate source failed syntax check: {exc}") from exc
    return filtered


_DYNAMIC_NS_HINT_TOKENS = ("uuid", "uuid4", "hex", "time", "rand", "randint", "urandom", "getpid", "monotonic", "perf_counter")


def _node_looks_dynamic_namespace(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return False
    if isinstance(node, (ast.JoinedStr, ast.BinOp, ast.Call)):
        dumped = ast.dump(node, include_attributes=False).lower()
        return any(tok in dumped for tok in _DYNAMIC_NS_HINT_TOKENS) or isinstance(node, ast.JoinedStr)
    return False


_CUDA_PDL_TRIGGER_RE = re.compile(
    r"\b(?:cudaTriggerProgrammaticLaunchCompletion|pdl_launch)\s*\(|griddepcontrol\.launch_dependents\b"
)
_CUDA_WORK_RE = re.compile(
    r"\b(?:for|while)\s*\(|st\.global|cp\.async|__pipeline_commit|\batomicAdd\s*\(|\]\s*=(?!=)"
)
_PY_WORK_CALLS = frozenset({"load", "store", "dot", "mma", "copy", "atomic_add", "atomic_max", "atomic_min", "atomic_cas"})
_PY_PDL_CALLS = frozenset({"launch_dependents", "griddepcontrol_launch_dependents"})


def _is_triton_kernel_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, has_triton_import: bool) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        chain = _attr_chain(target) or _func_tail_name(target) or ""
        if chain in ("triton.jit", "triton.autotune"):
            return True
        if has_triton_import and chain in ("jit", "autotune"):
            return True
    return False


def _stmt_has_call_in(stmt: ast.AST, names: frozenset[str]) -> int | None:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            tail = _func_tail_name(node.func)
            if tail in names:
                return getattr(node, "lineno", getattr(stmt, "lineno", 0))
    return None


def _stmt_has_mem_or_loop(stmt: ast.AST) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, (ast.For, ast.While)):
            return True
        if isinstance(node, ast.Call):
            tail = _func_tail_name(node.func)
            if tail in _PY_WORK_CALLS:
                return True
    return False


def detect_triton_and_pdl_hazards(source: str) -> list[str]:
    """Statically detect Triton `equal_to_1` scalar `.to(...)` crashes and early-entry Hopper PDL starvation."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    has_triton_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "triton" or a.name.startswith("triton.") for a in node.names):
                has_triton_import = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "triton" or mod.startswith("triton."):
                has_triton_import = True

    warnings: list[str] = []
    seen: set[tuple[int, str]] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_triton_kernel_fn(node, has_triton_import):
                scalar_params: set[str] = set()
                for arg in node.args.args:
                    ann_dump = ast.dump(arg.annotation, include_attributes=False).lower() if arg.annotation else ""
                    if "constexpr" in ann_dump:
                        continue
                    scalar_params.add(arg.arg)
                reassigned: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            for nm in _target_names(tgt):
                                reassigned.add(nm)
                    elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                        reassigned.add(sub.target.id)
                pure_params = scalar_params - reassigned
                if pure_params:
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "to"
                            and isinstance(sub.func.value, ast.Name)
                            and sub.func.value.id in pure_params
                        ):
                            lineno = getattr(sub, "lineno", node.lineno)
                            pname = sub.func.value.id
                            key = (lineno, f"triton_eq1:{pname}")
                            if key not in seen:
                                seen.add(key)
                                warnings.append(
                                    f"Line {lineno}: `{pname}.to(...)` on `@triton.jit` parameter `{pname}` "
                                    f"in `{node.name}` crashes when `{pname} == 1` (Triton `equal_to_1` specializes "
                                    f"it as Python `int`); use `tl.zeros((), tl.int64) + {pname}` instead."
                                )

            # Check Python-level PDL early launch_dependents before global loads/stores/loops.
            seen_work = False
            for stmt in node.body:
                pdl_ln = _stmt_has_call_in(stmt, _PY_PDL_CALLS)
                if pdl_ln is not None and not seen_work:
                    # Only flag if the kernel actually performs later memory/loop work.
                    idx = node.body.index(stmt)
                    if any(_stmt_has_mem_or_loop(later) for later in node.body[idx + 1 :]):
                        key = (pdl_ln, "pdl_early_py")
                        if key not in seen:
                            seen.add(key)
                            warnings.append(
                                f"Line {pdl_ln}: early PDL `launch_dependents` near entry of `{node.name}` "
                                f"can launch dependent CTAs onto all SMs spinning in `griddepcontrol.wait` and "
                                f"starve remaining multi-wave producer CTAs; place `launch_dependents` near kernel end."
                            )
                if _stmt_has_mem_or_loop(stmt):
                    seen_work = True

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if "__global__" not in text or not _CUDA_PDL_TRIGGER_RE.search(text):
                continue
            base_line = getattr(node, "lineno", 1)
            for m in re.finditer(r"__global__\b", text):
                brace_start = text.find("{", m.end())
                if brace_start < 0:
                    continue
                depth = 0
                brace_end = -1
                for pos in range(brace_start, len(text)):
                    ch = text[pos]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            brace_end = pos
                            break
                if brace_end < 0:
                    continue
                body = text[brace_start + 1 : brace_end]
                pdl_m = _CUDA_PDL_TRIGGER_RE.search(body)
                if pdl_m is None:
                    continue
                work_m = _CUDA_WORK_RE.search(body)
                if work_m is not None and pdl_m.start() < work_m.start():
                    rel_lines = text[: brace_start + 1 + pdl_m.start()].count("\n")
                    lineno = base_line + rel_lines
                    key = (lineno, "pdl_early_cuda")
                    if key not in seen:
                        seen.add(key)
                        warnings.append(
                            f"Line {lineno}: early PDL `launch_dependents` / `cudaTriggerProgrammaticLaunchCompletion` "
                            f"near CUDA `__global__` kernel entry can cause downstream CTAs to occupy all SMs "
                            f"spinning on `griddepcontrol.wait` and starve remaining producer waves; move it near kernel end."
                        )

    return warnings


def detect_dynamic_torch_library_namespaces(source: str) -> list[str]:
    """Detect dynamic/UUID `torch.library.Library` or `custom_op` namespaces that bust `FXGraphCache`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    warnings: list[str] = []
    seen: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attr_chain(node.func) or _func_tail_name(node.func) or ""
        is_lib = chain.endswith("torch.library.Library") or chain == "Library"
        is_custom_op = chain.endswith("torch.library.custom_op") or chain == "custom_op"
        if not (is_lib or is_custom_op):
            continue
        ns_arg = node.args[0] if node.args else None
        if ns_arg is None:
            for kw in node.keywords:
                if kw.arg in ("ns", "name"):
                    ns_arg = kw.value
                    break
        if _node_looks_dynamic_namespace(ns_arg):
            lineno = getattr(node, "lineno", 0)
            if lineno not in seen:
                seen.add(lineno)
                api = "torch.library.Library" if is_lib else "torch.library.custom_op"
                warnings.append(
                    f"Line {lineno}: dynamic/UUID namespace passed to `{api}(...)` busts FXGraphCache "
                    f"and leaks registrations across hot reloads; use a static deterministic namespace."
                )
    return warnings


def inspect_candidate_source(source: str, *, _depth: int = 0) -> dict[str, Any]:
    """Statically parse candidate source for tags, parent IDs, regimes, patches, targets, phases, and build triggers."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {
            "syntax_ok": False,
            "tags": [],
            "parents": [],
            "regimes": [],
            "phases": [],
            "effective_phase": "all",
            "only_kiln_patches": False,
            "allows_spec_drop": False,
            "allows_lossy_diffusion": False,
            "needs_prebuild": False,
            "build_triggers": [],
            "patches": [],
            "targets": [],
            "func_ast_hashes": {},
            "warnings": [],
            "mock_speedup": None,
            "mock_prefill_speedup": None,
            "mock_bucket_speedups": {},
        }

    tags: list[str] = []
    parents: list[str] = []
    regimes: list[str] = []
    phases: list[str] = []
    patches: list[dict[str, Any]] = []
    targets: list[str] = []
    build_triggers: list[str] = []
    seen_tags: set[str] = set()
    seen_parents: set[str] = set()
    seen_regimes: set[str] = set()
    seen_phases: set[str] = set()
    seen_targets: set[str] = set()
    seen_triggers: set[str] = set()
    symbol_tokens: list[str] = []
    imported_aliases: dict[str, str] = {}
    mock_speedup: float | None = None
    mock_prefill_speedup: float | None = None
    mock_bucket_speedups: dict[str, float] = {}
    explicit_phase: str | None = None
    explicit_only_patches: bool | None = None
    explicit_prebuild: bool | None = None
    explicit_allow_spec_drop: bool = False
    explicit_allow_lossy: bool = False
    emb_allows_lossy: bool = False
    has_custom_make_forward = False
    has_toplevel_mutation = False
    imports_subprocess = False
    string_literals: set[str] = set()

    def _add_tag(val: str) -> None:
        v = val.strip()
        if v and v not in seen_tags:
            seen_tags.add(v)
            tags.append(v)

    def _add_parent(val: str) -> None:
        v = val.strip()
        if v and v not in seen_parents:
            seen_parents.add(v)
            parents.append(v)

    def _add_regime(val: str) -> None:
        v = val.strip()
        if v and v not in seen_regimes:
            seen_regimes.add(v)
            regimes.append(v)

    def _add_target(val: str) -> None:
        v = val.strip()
        if v and v not in seen_targets:
            seen_targets.add(v)
            targets.append(v)

    def _add_trigger(val: str) -> None:
        if val and val not in seen_triggers:
            seen_triggers.add(val)
            build_triggers.append(val)

    # Top-level imports & metadata constants
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local = alias.asname or alias.name.split(".")[0]
                imported_aliases[local] = alias.name
                symbol_tokens.append(alias.name)
                if alias.name == "subprocess" or alias.name.startswith("subprocess."):
                    imports_subprocess = True
                if "cpp_extension" in alias.name:
                    _add_trigger("cpp_extension")
                if "tvm_ffi" in alias.name:
                    _add_trigger("tvm_ffi")
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            symbol_tokens.append(mod)
            if mod == "subprocess" or mod.startswith("subprocess."):
                imports_subprocess = True
            if "cpp_extension" in mod:
                _add_trigger("cpp_extension")
            if "tvm_ffi" in mod:
                _add_trigger("tvm_ffi")
            for alias in stmt.names:
                local = alias.asname or alias.name
                full = f"{mod}.{alias.name}" if mod else alias.name
                imported_aliases[local] = full
                symbol_tokens.append(alias.name)
                if alias.name == "load_inline":
                    _add_trigger("load_inline")
                elif alias.name in ("cpp_extension", "CUDAExtension", "CppExtension", "compile_extension"):
                    _add_trigger("cpp_extension")
                elif alias.name == "tvm_ffi":
                    _add_trigger("tvm_ffi")
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "kiln_build":
            _add_trigger("kiln_build")
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if not isinstance(tgt, ast.Name):
                    continue
                if tgt.id == "KILN_TAGS":
                    for item in _literal_str_seq(stmt.value):
                        _add_tag(item)
                elif tgt.id == "KILN_PARENTS":
                    for item in _literal_str_seq(stmt.value):
                        _add_parent(item)
                elif tgt.id == "KILN_PHASE":
                    vals = _literal_str_seq(stmt.value)
                    if vals:
                        try:
                            explicit_phase = _resolve_patch_phase(vals[0], "all")
                        except ValueError:
                            explicit_phase = "all"
                elif tgt.id == "KILN_ONLY_PATCHES":
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                        explicit_only_patches = stmt.value.value
                elif tgt.id == "KILN_PREBUILD":
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                        explicit_prebuild = stmt.value.value
                elif tgt.id == "KILN_ALLOW_SPEC_DROP":
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                        explicit_allow_spec_drop = stmt.value.value
                elif tgt.id == "KILN_ALLOW_LOSSY":
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                        explicit_allow_lossy = stmt.value.value
                elif tgt.id == "SPEEDUP":
                    num = _literal_num(stmt.value)
                    if num is not None:
                        mock_speedup = num
                elif tgt.id == "PREFILL_SPEEDUP":
                    num = _literal_num(stmt.value)
                    if num is not None:
                        mock_prefill_speedup = num
                elif tgt.id == "BUCKET_SPEEDUPS":
                    mock_bucket_speedups = _literal_bucket_map(stmt.value)

    for top_node in _iter_toplevel_exec_nodes(tree.body):
        if isinstance(top_node, ast.Assign):
            for tgt in top_node.targets:
                if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                    has_toplevel_mutation = True
                if "make_forward" in _target_names(tgt) and not _is_composite_forward_rhs(top_node.value):
                    has_custom_make_forward = True
        elif isinstance(top_node, ast.AnnAssign) and top_node.target is not None:
            if isinstance(top_node.target, (ast.Attribute, ast.Subscript)):
                has_toplevel_mutation = True
            if "make_forward" in _target_names(top_node.target) and not _is_composite_forward_rhs(top_node.value):
                has_custom_make_forward = True
        elif isinstance(top_node, ast.AugAssign) and isinstance(top_node.target, (ast.Attribute, ast.Subscript)):
            has_toplevel_mutation = True

    # Walk AST for @kiln_patch decorators, class/module patching targets, build calls, and symbol hints
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbol_tokens.append(node.name)
            if node.name == "make_forward":
                has_custom_make_forward = True
            elif node.name == "kiln_build":
                _add_trigger("kiln_build")
            for dec in node.decorator_list:
                call = _is_kiln_patch_decorator(dec)
                if call is None:
                    continue
                pinfo = _extract_decorator_patch(call)
                pinfo["fn"] = node.name
                patches.append(pinfo)
                if pinfo["name"]:
                    _add_tag(pinfo["name"])
                    symbol_tokens.append(pinfo["name"])
                if pinfo["regime"] and pinfo["regime"] != "all":
                    _add_regime(pinfo["regime"])
                if pinfo["phase"] and pinfo["phase"] != "all" and pinfo["phase"] not in seen_phases:
                    seen_phases.add(pinfo["phase"])
                    phases.append(pinfo["phase"])
                for t in pinfo["targets"]:
                    _add_target(t)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess" or alias.name.startswith("subprocess."):
                    imports_subprocess = True
                if "cpp_extension" in alias.name:
                    _add_trigger("cpp_extension")
                if "tvm_ffi" in alias.name:
                    _add_trigger("tvm_ffi")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "subprocess" or mod.startswith("subprocess."):
                imports_subprocess = True
            if "cpp_extension" in mod:
                _add_trigger("cpp_extension")
            if "tvm_ffi" in mod:
                _add_trigger("tvm_ffi")
            for alias in node.names:
                if alias.name == "load_inline":
                    _add_trigger("load_inline")
                elif alias.name in ("cpp_extension", "CUDAExtension", "CppExtension", "compile_extension"):
                    _add_trigger("cpp_extension")
                elif alias.name == "tvm_ffi":
                    _add_trigger("tvm_ffi")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 64:
            string_literals.add(node.value)
        elif isinstance(node, ast.ClassDef):
            symbol_tokens.append(node.name)
        elif isinstance(node, ast.Call):
            tail = _func_tail_name(node.func)
            if tail == "load_inline":
                _add_trigger("load_inline")
            elif tail in ("compile_extension", "CUDAExtension", "CppExtension"):
                _add_trigger("cpp_extension")
            # isinstance(x, ClassName) or isinstance(x, (A, B))
            if isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) >= 2:
                cls_arg = node.args[1]
                cls_nodes = cls_arg.elts if isinstance(cls_arg, (ast.Tuple, ast.List)) else [cls_arg]
                for cnode in cls_nodes:
                    chain = _attr_chain(cnode)
                    if chain and chain not in ("dict", "list", "tuple", "str", "int", "float", "bool"):
                        _add_target(chain.split(".")[-1])
            # type(m).__name__ == "Foo" or type(m).__name__.endswith("MLP")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "endswith" and node.args:
                recv = node.func.value
                if (
                    isinstance(recv, ast.Attribute)
                    and recv.attr == "__name__"
                    and isinstance(recv.value, ast.Call)
                    and isinstance(recv.value.func, ast.Name)
                    and recv.value.func.id == "type"
                ):
                    for s in _literal_str_seq(node.args[0]):
                        _add_target(f"*{s}")
        elif isinstance(node, ast.Compare):
            left = node.left
            if (
                isinstance(left, ast.Attribute)
                and left.attr == "__name__"
                and isinstance(left.value, ast.Call)
                and isinstance(left.value.func, ast.Name)
                and left.value.func.id == "type"
            ):
                for comp in node.comparators:
                    for s in _literal_str_seq(comp):
                        _add_target(s)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                chain = _attr_chain(tgt)
                if not chain or "." not in chain:
                    continue
                root_name, rest = chain.split(".", 1)
                if root_name in imported_aliases:
                    _add_target(f"{imported_aliases[root_name]}.{rest}")
                elif root_name == "model" and rest != "forward":
                    _add_target(chain)

    if imports_subprocess and (
        "nvcc" in string_literals
        or ("-shared" in string_literals and "-fPIC" in string_literals)
    ):
        _add_trigger("c_compiler")

    if explicit_only_patches is not None:
        only_kiln_patches = bool(explicit_only_patches) and not has_toplevel_mutation
    else:
        only_kiln_patches = bool(patches) and (not has_custom_make_forward) and (not has_toplevel_mutation)

    if explicit_phase is not None:
        effective_phase = explicit_phase
    elif only_kiln_patches:
        patch_phases = {p["phase"] for p in patches}
        if patch_phases == {"prefill"}:
            effective_phase = "prefill"
        elif patch_phases and patch_phases.issubset(set(DECODE_SIDE_PHASES)):
            effective_phase = next(iter(patch_phases)) if len(patch_phases) == 1 else "decode"
        elif patch_phases and patch_phases.issubset(set(DENOISE_SIDE_PHASES)):
            effective_phase = next(iter(patch_phases)) if len(patch_phases) == 1 else "denoise"
        elif len(patch_phases) == 1 and next(iter(patch_phases)) in DIFFUSION_PATCH_PHASES:
            effective_phase = next(iter(patch_phases))
        else:
            effective_phase = "all"
    else:
        effective_phase = "all"

    if explicit_prebuild is False:
        needs_prebuild = False
    elif explicit_prebuild is True:
        _add_trigger("explicit")
        needs_prebuild = True
    else:
        needs_prebuild = bool(build_triggers)

    for inferred in _infer_tags([*symbol_tokens, *targets]):
        _add_tag(inferred)

    warnings = [
        *detect_dynamic_torch_library_namespaces(source),
        *detect_triton_and_pdl_hazards(source),
    ]
    seen_warnings = set(warnings)
    seen_patch_keys = {(p.get("name", ""), p.get("fn", "")) for p in patches}
    if _depth < 4:
        for _jid, emb_src in _iter_embedded_parent_sources(tree):
            emb_info = inspect_candidate_source(emb_src, _depth=_depth + 1)
            if not emb_info.get("syntax_ok"):
                continue
            for p in emb_info.get("patches", ()):
                pkey = (p.get("name", ""), p.get("fn", ""))
                if pkey not in seen_patch_keys:
                    seen_patch_keys.add(pkey)
                    patches.append(dict(p))
            for t in emb_info.get("targets", ()):
                _add_target(t)
            for reg in emb_info.get("regimes", ()):
                _add_regime(reg)
            for tag in emb_info.get("tags", ()):
                _add_tag(tag)
            for ph in emb_info.get("phases", ()):
                if ph and ph != "all" and ph not in seen_phases:
                    seen_phases.add(ph)
                    phases.append(ph)
            if emb_info.get("allows_lossy_diffusion"):
                emb_allows_lossy = True
            for w in emb_info.get("warnings", ()):
                if w not in seen_warnings:
                    seen_warnings.add(w)
                    warnings.append(w)

    allows_spec_drop = bool(
        explicit_allow_spec_drop
        or effective_phase == "spec_policy"
        or "spec_policy" in seen_tags
        or "spec_policy" in seen_phases
    )
    allows_lossy_diffusion = bool(
        explicit_allow_lossy
        or emb_allows_lossy
        or effective_phase == "cache_policy"
        or "cache_policy" in seen_phases
    )

    return {
        "syntax_ok": True,
        "tags": tags,
        "parents": parents,
        "regimes": regimes,
        "phases": phases,
        "effective_phase": effective_phase,
        "only_kiln_patches": only_kiln_patches,
        "allows_spec_drop": allows_spec_drop,
        "allows_lossy_diffusion": allows_lossy_diffusion,
        "needs_prebuild": needs_prebuild,
        "build_triggers": build_triggers,
        "patches": patches,
        "targets": targets,
        "func_ast_hashes": extract_function_ast_hashes(source, _depth=_depth),
        "warnings": warnings,
        "mock_speedup": mock_speedup,
        "mock_prefill_speedup": mock_prefill_speedup,
        "mock_bucket_speedups": mock_bucket_speedups,
    }


def detect_candidate_conflicts(inspected: Sequence[tuple[str, dict[str, Any]]]) -> list[dict[str, str]]:
    """Find overlapping `@kiln_patch` names or target symbols across pairs of candidates."""
    conflicts: list[dict[str, str]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    for i in range(len(inspected)):
        jid_a, info_a = inspected[i]
        names_a = {p["name"] for p in info_a.get("patches", ()) if p.get("name")}
        targets_a = set(info_a.get("targets", ()))
        for j in range(i + 1, len(inspected)):
            jid_b, info_b = inspected[j]
            names_b = {p["name"] for p in info_b.get("patches", ()) if p.get("name")}
            targets_b = set(info_b.get("targets", ()))
            for pname in sorted(names_a & names_b):
                key = ("patch_name", pname, jid_a, jid_b)
                if key not in seen_keys:
                    seen_keys.add(key)
                    conflicts.append({
                        "kind": "patch_name",
                        "target": pname,
                        "job_a": jid_a,
                        "job_b": jid_b,
                    })
            for tname in sorted(targets_a & targets_b):
                key = ("target", tname, jid_a, jid_b)
                if key not in seen_keys:
                    seen_keys.add(key)
                    conflicts.append({
                        "kind": "target",
                        "target": tname,
                        "job_a": jid_a,
                        "job_b": jid_b,
                    })
    return conflicts


def _safe_ident(jid: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", jid)


def compose_candidates(
    items: Sequence[tuple[str, str]],
    *,
    allow_target_overlap: bool = False,
) -> dict[str, Any]:
    """Compose two or more candidate sources into a self-contained orthogonal forward module."""
    if len(items) < 2:
        raise ValueError("compose_candidates requires at least two (job_id, source) items")

    inspected: list[tuple[str, dict[str, Any]]] = []
    merged_tags: list[str] = []
    seen_tags: set[str] = set()
    parent_ids: list[str] = []

    for jid, src in items:
        info = inspect_candidate_source(src)
        if not info["syntax_ok"]:
            raise ValueError(f"Candidate {jid} has invalid Python syntax")
        parent_ids.append(jid)
        inspected.append((jid, info))
        for tag in info["tags"]:
            if tag not in seen_tags:
                seen_tags.add(tag)
                merged_tags.append(tag)

    conflicts = detect_candidate_conflicts(inspected)
    if conflicts and not allow_target_overlap:
        raise PatchConflictError(conflicts)

    # Combine mock speedups multiplicatively for CPU dry runs.
    has_mock_speedup = any(info["mock_speedup"] is not None for _, info in inspected)
    combined_speedup = 1.0
    for _, info in inspected:
        if info["mock_speedup"] is not None:
            combined_speedup *= info["mock_speedup"]

    all_bucket_keys: list[str] = []
    for _, info in inspected:
        for bkey in info["mock_bucket_speedups"]:
            if bkey not in all_bucket_keys:
                all_bucket_keys.append(bkey)
    combined_buckets: dict[str, float] = {}
    for bkey in all_bucket_keys:
        prod = 1.0
        for _, info in inspected:
            bmap = info["mock_bucket_speedups"]
            if bkey in bmap:
                prod *= bmap[bkey]
            elif info["mock_speedup"] is not None:
                prod *= info["mock_speedup"]
        combined_buckets[bkey] = round(prod, 6)

    parent_phases = {info["effective_phase"] for _, info in inspected}
    merged_phase = next(iter(parent_phases)) if len(parent_phases) == 1 else "all"
    merged_only_patches = all(bool(info.get("only_kiln_patches")) for _, info in inspected)
    merged_needs_prebuild = any(bool(info.get("needs_prebuild")) for _, info in inspected)
    merged_allows_lossy = any(bool(info.get("allows_lossy_diffusion")) for _, info in inspected)

    lines: list[str] = [
        '"""Auto-composed orthogonal candidate synthesized by `kiln merge`."""',
        "from __future__ import annotations",
        "",
        "import linecache",
        "import sys",
        "import types",
        "",
        f"KILN_PARENTS = {parent_ids!r}",
        f"KILN_TAGS = {merged_tags!r}",
    ]
    if merged_phase in ("prefill", "decode", *DIFFUSION_PATCH_PHASES):
        lines.append(f"KILN_PHASE = {merged_phase!r}")
    if merged_only_patches:
        lines.append("KILN_ONLY_PATCHES = True")
    if merged_needs_prebuild:
        lines.append("KILN_PREBUILD = True")
    if merged_allows_lossy:
        lines.append("KILN_ALLOW_LOSSY = True")
    if has_mock_speedup:
        lines.append(f"SPEEDUP = {round(combined_speedup, 6)!r}")
    if combined_buckets:
        lines.append(f"BUCKET_SPEEDUPS = {combined_buckets!r}")

    lines.extend([
        "",
        "_PARENT_SPECS: list[tuple[str, str]] = [",
    ])
    for jid, src in items:
        lines.append(f"    ({jid!r}, {src!r}),")
    lines.extend([
        "]",
        "",
        "_LOADED_PARENTS: list[tuple[str, types.ModuleType]] = []",
        "",
        "",
        "def _load_parent_module(idx: int, jid: str, src: str) -> types.ModuleType:",
        "    safe_id = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in jid)",
        "    mod_name = f'_kiln_merged_{idx}_{safe_id}'",
        "    mod = types.ModuleType(mod_name)",
        "    mod.__file__ = f'<kiln_merged:{jid}>'",
        "    linecache.cache[mod.__file__] = (len(src), None, src.splitlines(keepends=True), mod.__file__)",
        "    sys.modules[mod_name] = mod",
        "    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)",
        "    return mod",
        "",
        "",
        "def _cleanup_loaded() -> None:",
        "    for mod_name, mod in reversed(_LOADED_PARENTS):",
        "        linecache.cache.pop(getattr(mod, '__file__', None), None)",
        "        sys.modules.pop(mod_name, None)",
        "    _LOADED_PARENTS.clear()",
        "",
        "",
        "def _restore_applied(applied: list[tuple[str, types.ModuleType]], model, ctx=None) -> None:",
        "    from kiln.patches import invoke_with_optional_context",
        "    first_err = None",
        "    for mod_name, mod in reversed(applied):",
        "        restore_fn = getattr(mod, 'restore', None)",
        "        if callable(restore_fn):",
        "            try:",
        "                invoke_with_optional_context(restore_fn, model, ctx)",
        "            except BaseException as exc:",
        "                if first_err is None:",
        "                    first_err = exc",
        "        linecache.cache.pop(getattr(mod, '__file__', None), None)",
        "        sys.modules.pop(mod_name, None)",
        "    if first_err is not None:",
        "        raise first_err",
        "",
        "",
        "def make_forward(model, ctx=None):",
        "    from kiln.patches import current_omni_context, current_spec_context, invoke_with_optional_context",
        "    eff_ctx = ctx if ctx is not None else (current_spec_context(model) or current_omni_context(model))",
        "    restore(model, eff_ctx)",
        "    root_forward = None",
        "    applied: list[tuple[str, types.ModuleType]] = []",
        "    try:",
        "        for idx, (jid, src) in enumerate(_PARENT_SPECS):",
        "            mod = _load_parent_module(idx, jid, src)",
        "            applied.append((mod.__name__, mod))",
        "            _LOADED_PARENTS.append((mod.__name__, mod))",
        "            mk = getattr(mod, 'make_forward', None)",
        "            if not callable(mk):",
        "                from kiln.patches import make_composite_forward",
        "                mk, auto_restore = make_composite_forward(vars(mod))",
        "                if not hasattr(mod, 'restore'):",
        "                    mod.restore = auto_restore",
        "            new_fwd = invoke_with_optional_context(mk, model, eff_ctx)",
        "            if new_fwd is not None:",
        "                model.forward = new_fwd",
        "                root_forward = new_fwd",
        "    except BaseException:",
        "        _LOADED_PARENTS.clear()",
        "        _restore_applied(applied, model, eff_ctx)",
        "        raise",
        "    return root_forward",
        "",
        "",
        "def restore(model, ctx=None) -> None:",
        "    applied = list(_LOADED_PARENTS)",
        "    _LOADED_PARENTS.clear()",
        "    if applied:",
        "        _restore_applied(applied, model, ctx)",
        "",
    ])
    if merged_needs_prebuild:
        lines.extend([
            "def kiln_build() -> None:",
            "    loaded: list[tuple[str, types.ModuleType]] = []",
            "    try:",
            "        for idx, (jid, src) in enumerate(_PARENT_SPECS):",
            "            mod = _load_parent_module(idx, jid, src)",
            "            loaded.append((mod.__name__, mod))",
            "            build_fn = getattr(mod, 'kiln_build', None)",
            "            if callable(build_fn):",
            "                build_fn()",
            "    finally:",
            "        for mod_name, mod in reversed(loaded):",
            "            linecache.cache.pop(getattr(mod, '__file__', None), None)",
            "            sys.modules.pop(mod_name, None)",
            "",
        ])

    return {
        "source": "\n".join(lines),
        "parent_ids": parent_ids,
        "tags": merged_tags,
        "conflicts": conflicts,
    }


def compose_pd_pair(
    prefill_item: tuple[str, str],
    decode_item: tuple[str, str],
) -> dict[str, Any]:
    """Bundle asymmetric `(prefill_id, prefill_src)` + `(decode_id, decode_src)` into one PD-aware candidate.

    At hot-reload time, `make_forward(model)` inspects `current_pd_role(model)`:
    - `'prefill'` instances execute ONLY `prefill_src`.
    - `'decode'` instances execute ONLY `decode_src`.
    - `'both'` (colocated fallback) executes both if their targets are disjoint, else `decode_src`.
    Because P and D workers run in isolated processes under PD disaggregation, overlapping targets
    between `prefill_src` and `decode_src` are safe and never raise `PatchConflictError`.
    """
    p_id, p_src = prefill_item
    d_id, d_src = decode_item
    info_p = inspect_candidate_source(p_src)
    if not info_p["syntax_ok"]:
        raise ValueError(f"Prefill candidate {p_id} has invalid Python syntax")
    info_d = inspect_candidate_source(d_src)
    if not info_d["syntax_ok"]:
        raise ValueError(f"Decode candidate {d_id} has invalid Python syntax")

    parent_ids: list[str] = []
    for jid in (p_id, d_id):
        if jid and jid not in parent_ids:
            parent_ids.append(jid)

    merged_tags: list[str] = []
    for tag in [*info_p["tags"], *info_d["tags"], "pd_pair"]:
        if tag and tag not in merged_tags:
            merged_tags.append(tag)

    colocated_conflicts = (
        [] if p_id == d_id else detect_candidate_conflicts([(p_id, info_p), (d_id, info_d)])
    )
    has_colocated_overlap = bool(colocated_conflicts)

    mock_decode_sp = info_d["mock_speedup"]
    mock_prefill_sp = (
        info_p["mock_prefill_speedup"]
        or info_p["mock_bucket_speedups"].get("prefill_large")
        or info_p["mock_speedup"]
    )
    combined_buckets: dict[str, float] = {}
    for k in ("decode_small", "decode_mid"):
        if k in info_d["mock_bucket_speedups"]:
            combined_buckets[k] = round(float(info_d["mock_bucket_speedups"][k]), 6)
        elif mock_decode_sp is not None:
            combined_buckets[k] = round(float(mock_decode_sp), 6)
    if "prefill_large" in info_p["mock_bucket_speedups"]:
        combined_buckets["prefill_large"] = round(float(info_p["mock_bucket_speedups"]["prefill_large"]), 6)
    elif mock_prefill_sp is not None:
        combined_buckets["prefill_large"] = round(float(mock_prefill_sp), 6)

    pd_needs_prebuild = bool(info_p.get("needs_prebuild") or info_d.get("needs_prebuild"))

    lines: list[str] = [
        '"""Asymmetric Prefill/Decode candidate pair synthesized by `kiln merge --prefill --decode`."""',
        "from __future__ import annotations",
        "",
        "import linecache",
        "import os",
        "import sys",
        "import types",
        "",
        f"KILN_PARENTS = {parent_ids!r}",
        f"KILN_TAGS = {merged_tags!r}",
        f"KILN_PD_PAIR = {{'prefill': {p_id!r}, 'decode': {d_id!r}}}",
    ]
    if pd_needs_prebuild:
        lines.append("KILN_PREBUILD = True")
    if mock_decode_sp is not None:
        lines.append(f"SPEEDUP = {round(float(mock_decode_sp), 6)!r}")
    if mock_prefill_sp is not None:
        lines.append(f"PREFILL_SPEEDUP = {round(float(mock_prefill_sp), 6)!r}")
    if combined_buckets:
        lines.append(f"BUCKET_SPEEDUPS = {combined_buckets!r}")

    lines.extend([
        "",
        f"_PREFILL_SPEC: tuple[str, str] = ({p_id!r}, {p_src!r})",
        f"_DECODE_SPEC: tuple[str, str] = ({d_id!r}, {d_src!r})",
        f"_HAS_COLOCATED_OVERLAP: bool = {has_colocated_overlap!r}",
        "_LOADED: list[tuple[str, types.ModuleType]] = []",
        "",
        "",
        "def _active_role(model) -> str:",
        "    attr = getattr(model, '_kiln_pd_role', None) if model is not None else None",
        "    raw = (attr if isinstance(attr, str) and attr.strip() else os.environ.get('KILN_PD_ROLE', '')).strip().lower()",
        "    if raw in ('prefill', 'prefill_only', 'kv_producer'):",
        "        return 'prefill'",
        "    if raw in ('decode', 'decode_only', 'kv_consumer'):",
        "        return 'decode'",
        "    return 'both'",
        "",
        "",
        "def _load_role_module(role_tag: str, jid: str, src: str) -> types.ModuleType:",
        "    safe_id = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in jid)",
        "    mod_name = f'_kiln_pd_{role_tag}_{safe_id}'",
        "    mod = types.ModuleType(mod_name)",
        "    mod.__file__ = f'<kiln_pd:{role_tag}:{jid}>'",
        "    linecache.cache[mod.__file__] = (len(src), None, src.splitlines(keepends=True), mod.__file__)",
        "    sys.modules[mod_name] = mod",
        "    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)",
        "    return mod",
        "",
        "",
        "def _restore_applied(applied: list[tuple[str, types.ModuleType]], model) -> None:",
        "    first_err = None",
        "    for mod_name, mod in reversed(applied):",
        "        restore_fn = getattr(mod, 'restore', None)",
        "        if callable(restore_fn):",
        "            try:",
        "                restore_fn(model)",
        "            except BaseException as exc:",
        "                if first_err is None:",
        "                    first_err = exc",
        "        linecache.cache.pop(getattr(mod, '__file__', None), None)",
        "        sys.modules.pop(mod_name, None)",
        "    if first_err is not None:",
        "        raise first_err",
        "",
        "",
        "def make_forward(model):",
        "    restore(model)",
        "    role = _active_role(model)",
        "    if role == 'prefill':",
        "        specs = [('prefill', *_PREFILL_SPEC)]",
        "    elif role == 'decode':",
        "        specs = [('decode', *_DECODE_SPEC)]",
        "    elif _PREFILL_SPEC[0] == _DECODE_SPEC[0] or _HAS_COLOCATED_OVERLAP:",
        "        specs = [('decode', *_DECODE_SPEC)]",
        "    else:",
        "        specs = [('prefill', *_PREFILL_SPEC), ('decode', *_DECODE_SPEC)]",
        "    root_forward = None",
        "    applied: list[tuple[str, types.ModuleType]] = []",
        "    try:",
        "        for role_tag, jid, src in specs:",
        "            mod = _load_role_module(role_tag, jid, src)",
        "            applied.append((mod.__name__, mod))",
        "            _LOADED.append((mod.__name__, mod))",
        "            mk = getattr(mod, 'make_forward', None)",
        "            if not callable(mk):",
        "                from kiln.patches import make_composite_forward",
        "                mk, auto_restore = make_composite_forward(vars(mod))",
        "                if not hasattr(mod, 'restore'):",
        "                    mod.restore = auto_restore",
        "            new_fwd = mk(model)",
        "            if new_fwd is not None:",
        "                model.forward = new_fwd",
        "                root_forward = new_fwd",
        "    except BaseException:",
        "        _LOADED.clear()",
        "        _restore_applied(applied, model)",
        "        raise",
        "    return root_forward",
        "",
        "",
        "def restore(model) -> None:",
        "    applied = list(_LOADED)",
        "    _LOADED.clear()",
        "    if applied:",
        "        _restore_applied(applied, model)",
        "",
    ])
    if pd_needs_prebuild:
        lines.extend([
            "def kiln_build() -> None:",
            "    role = _active_role(None)",
            "    specs = [('prefill', *_PREFILL_SPEC)] if role == 'prefill' else (",
            "        [('decode', *_DECODE_SPEC)] if role == 'decode' else [('prefill', *_PREFILL_SPEC), ('decode', *_DECODE_SPEC)]",
            "    )",
            "    loaded: list[tuple[str, types.ModuleType]] = []",
            "    try:",
            "        for role_tag, jid, src in specs:",
            "            mod = _load_role_module(role_tag, jid, src)",
            "            loaded.append((mod.__name__, mod))",
            "            build_fn = getattr(mod, 'kiln_build', None)",
            "            if callable(build_fn):",
            "                build_fn()",
            "    finally:",
            "        for mod_name, mod in reversed(loaded):",
            "            linecache.cache.pop(getattr(mod, '__file__', None), None)",
            "            sys.modules.pop(mod_name, None)",
            "",
        ])

    return {
        "source": "\n".join(lines),
        "parent_ids": parent_ids,
        "prefill_id": p_id,
        "decode_id": d_id,
        "tags": merged_tags,
        "colocated_conflicts": colocated_conflicts,
    }
