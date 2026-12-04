KILN_ONLY_PATCHES = True
import types
import torch
from vllm.triton_utils import triton, tl
from vllm.utils.torch_utils import direct_register_custom_op
from kiln.patches import kiln_patch, make_composite_forward

@triton.jit(do_not_specialize=['M'])
def _a3_relu2_mx_preserving(X, Y, M, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (r[:, None] < M) & (c[None, :] < K)
    raw = tl.load(X + r[:, None] * K + c[None, :], mask, other=0)
    x = raw.to(tl.float32)
    positive = tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)
    relu_store = tl.where(raw < 0, tl.full((), 0.0, tl.bfloat16), raw)
    tl.store(X + r[:, None] * K + c[None, :], relu_store, mask)
    x = (positive * positive).to(tl.bfloat16).to(tl.float32)
    x = tl.reshape(x, (BM, BK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1.1754943508222875e-38)
    sb = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    rescale = tl.exp2(127.0 - sb)
    q = (x * rescale[:, :, None]).to(tl.float8e4nv).to(tl.float32)
    sbi = sb.to(tl.int32)
    descale = tl.where(sbi > 0, sbi << 23, 1 << 22).to(tl.float32, bitcast=True)
    y = tl.reshape(q * descale[:, :, None], (BM, BK))
    tl.store(Y + r[:, None] * K + c[None, :], y.to(Y.dtype.element_ty), mask)

def _relu2_mx_impl(input: torch.Tensor, output: torch.Tensor) -> None:
    m, k = input.shape
    if m:
        bm, bk = ((1, 512) if m <= 64 else (4, 256)) if k == 4096 else (4, 512)
        _a3_relu2_mx_preserving[triton.cdiv(m, bm), triton.cdiv(k, bk)](input, output, m, k, BM=bm, BK=bk, num_warps=2)

def _relu2_mx_fake(input: torch.Tensor, output: torch.Tensor) -> None:
    return None
_A3_OP_NAME = 'kiln_ergo_relu2_mx_a3_preserve_v5'
if not hasattr(torch.ops.vllm, _A3_OP_NAME):
    direct_register_custom_op(op_name=_A3_OP_NAME, op_func=_relu2_mx_impl, mutates_args=['input', 'output'], fake_impl=_relu2_mx_fake)
_A3_OP = getattr(torch.ops.vllm, _A3_OP_NAME)

@kiln_patch('marlin_activation', regime='all', targets=['MarlinExperts.activation'])
def patch_marlin_activation(model):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    saved = []
    seen = set()
    for _, mod in model.named_modules():
        runner = getattr(mod, 'experts', None)
        routed = getattr(runner, 'routed_experts', None)
        quant = getattr(routed, 'quant_method', None)
        kernel = getattr(quant, 'moe_kernel', None)
        experts = getattr(kernel, 'fused_experts', None)
        if experts is None or experts.__class__.__name__ != 'MarlinExperts' or id(experts) in seen:
            continue
        seen.add(id(experts))
        if not getattr(experts, 'emulate_mxfp8_activations', False):
            continue
        had_instance = 'activation' in vars(experts)
        old_instance = vars(experts).get('activation')
        original = experts.activation

        def fused(self, activation, output, input, _original=original, **kwargs):
            if (getattr(self, '_lora_context', None) is None and (not input.requires_grad)) and (activation == MoEActivation.RELU2_NO_MUL and input.dtype == torch.bfloat16 and (input.ndim == 2) and (input.shape[-1] % 32 == 0) and input.is_contiguous() and output.is_contiguous() and (output.shape == input.shape) and (output.dtype == input.dtype) and (kwargs.get('valid_token_counts') is None)):
                _A3_OP(input, output)
            else:
                _original(activation, output, input, **kwargs)
        experts.activation = types.MethodType(fused, experts)
        saved.append((experts, had_instance, old_instance))

    def undo(model):
        for experts, had_instance, old_instance in reversed(saved):
            if had_instance:
                experts.activation = old_instance
            else:
                del experts.activation
    print(f'[agent_3] preserving_activation_v5 installed={len(saved)}', flush=True)
    return undo

def micro_padded_kernel(x, valid_rows):
    x = x.to(torch.bfloat16)
    y = torch.empty_like(x)
    _A3_OP(x, y)
    return y
import importlib
import torch
from vllm.triton_utils import triton, tl
from kiln.patches import kiln_patch, make_composite_forward
from vllm.models.ergo.nvidia.ops.norm import _residual_norm_impl as _a3flat1_native_impl, residual_norm as _a3flat1_native_frontend
_a3flat1_AUDIT = None

@triton.jit
def _a5_residual_schedule_kernel(branch_ptr, shared_ptr, shared_scale_ptr, post_weight_ptr, branch_coef_ptr, residual_coef_ptr, residual_ptr, next_weight_ptr, residual_out_ptr, next_input_ptr, hidden_size, eps, HAS_SHARED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    offs = row * hidden_size + cols
    branch = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch = branch * rstd * post_weight
    residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
    residual = tl.fma(branch_coef, branch, residual_coef * residual)
    tl.store(residual_out_ptr + offs, residual, mask=mask)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_size + eps)
    tl.store(next_input_ptr + offs, (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty), mask=mask)

def _a3flat1_cuda_impl(branch, shared, shared_scale, post_weight, branch_coef, residual_coef, residual, next_weight, eps, residual_out, next_input):
    m, h = residual.shape
    eligible = 0 < m <= 64 and h == 8192 and (shared is None) and (eps == 1e-12) and (branch.dtype == torch.bfloat16) and (residual.dtype == torch.float32) and all((x.dtype == torch.float32 for x in (post_weight, branch_coef, residual_coef, next_weight))) and (branch.shape == residual.shape == residual_out.shape == next_input.shape) and (residual_out.dtype == torch.float32) and (next_input.dtype == torch.bfloat16) and all((x.numel() == h and x.is_contiguous() for x in (post_weight, branch_coef, residual_coef, next_weight))) and branch.is_contiguous() and residual.is_contiguous() and residual_out.is_contiguous() and next_input.is_contiguous()
    if _a3flat1_AUDIT is not None:
        _a3flat1_AUDIT.append((m, shared is not None, eligible))
    if eligible:
        _a5_residual_schedule_kernel[m,](branch, shared, shared_scale, post_weight, branch_coef, residual_coef, residual, next_weight, residual_out, next_input, h, eps, HAS_SHARED=False, BLOCK=8192, num_warps=16)
    else:
        _a3flat1_native_impl(branch, shared, shared_scale, post_weight, branch_coef, residual_coef, residual, next_weight, eps, residual_out, next_input)

def _a3flat1_install_dispatch():
    lib = torch.library.Library('vllm', 'IMPL', 'CUDA')
    try:
        lib.impl('ergo_residual_norm', _a3flat1_cuda_impl, allow_override=True)
    except BaseException:
        lib._destroy()
        raise
    return lib

@kiln_patch('residual_schedule', phase='all', regime='M<=64,H8192,BF16/no_shared', targets=['vllm.models.ergo.nvidia.model.residual_norm', 'torch.ops.vllm.ergo_residual_norm.CUDA'], description='Same exact kernel, override existing CUDA impl; retain native frontend/schema/fake/output buffers')
def patch_residual_dispatch(model):
    count = 0
    for _, layer in model.named_modules():
        if type(layer).__name__ == 'ErgoDecoderLayer':
            mod = importlib.import_module(type(layer).__module__)
            if mod.residual_norm is not _a3flat1_native_frontend:
                raise RuntimeError('Conflicting residual frontend; do not compose both residual versions')
            count += 1
    if not count:
        print('[agent_5] residual CUDA dispatch inactive: no ErgoDecoderLayer', flush=True)
        return
    lib = _a3flat1_install_dispatch()
    print(f'[agent_5] native residual CUDA override installed layers={count}; frontend/schema unchanged', flush=True)

    def undo(_model):
        try:
            torch.cuda.synchronize()
        finally:
            lib._destroy()
    return undo
import importlib
import torch
from vllm.triton_utils import triton, tl
from kiln.patches import kiln_patch, make_composite_forward
from vllm.models.ergo.nvidia.ops import attention as _a3flat2_native
_a3flat2_native_impl = _a3flat2_native._qk_norm_rope_impl
_a3flat2_native_frontend = _a3flat2_native.qk_norm_rope

@triton.jit(do_not_specialize=['num_tokens'])
def _a4_rope_packed_io(qkv_ptr, qkv_stride, positions_ptr, q_weight_ptr, k_weight_ptr, cos_sin_ptr, cos_sin_stride, q_out_ptr, k_out_ptr, num_tokens, eps, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_T: tl.constexpr):
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    row = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM + 2 * pairs
    raw = tl.load(row.to(tl.pointer_type(tl.uint32)), mask=mask, other=0)
    x0 = (raw & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    x1 = (raw >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)
    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rms = tl.sqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 / rms * w0).to(out_ty).to(tl.float32)
    n1 = (x1 / rms * w1).to(out_ty).to(tl.float32)
    pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0)
    cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride + pairs
    cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)
    r0 = n0 * cos - n1 * sin
    n1 = n1 * cos + n0 * sin
    n0 = r0
    q_out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    k_head = head - NUM_Q_HEADS
    k_out = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    packed = tl.inline_asm_elementwise('cvt.rn.bf16x2.f32 $0, $2, $1;', constraints='=r,f,f', args=[n0, n1], dtype=tl.uint32, is_pure=True, pack=1)
    tl.store(q_out.to(tl.pointer_type(tl.uint32)), packed, mask=mask & is_q)
    tl.store(k_out.to(tl.pointer_type(tl.uint32)), packed, mask=mask & ~is_q)

def _a3flat2_cuda_impl(qkv, positions, q_weight, k_weight, cos_sin_cache, eps, q_out, k_out):
    m = qkv.shape[0]
    eligible = 0 < m <= 256 and qkv.ndim == 2 and (qkv.shape[1] == 1280) and (qkv.dtype == torch.bfloat16) and (q_out.dtype == qkv.dtype) and (k_out.dtype == qkv.dtype) and (q_weight.shape == (128,)) and (k_weight.shape == (128,)) and (q_weight.dtype == torch.float32) and (k_weight.dtype == torch.float32) and q_weight.is_contiguous() and k_weight.is_contiguous() and (cos_sin_cache.ndim == 2) and (cos_sin_cache.shape[1] == 128) and (cos_sin_cache.dtype == torch.float32) and (cos_sin_cache.stride(1) == 1) and (positions.ndim == 1) and (positions.dtype == torch.int64) and (positions.stride(0) == 1) and (positions.numel() >= m) and (q_out.shape == (m, 1024)) and (k_out.shape == (m, 128)) and all((t.device == qkv.device for t in (positions, q_weight, k_weight, cos_sin_cache, q_out, k_out))) and q_out.is_contiguous() and k_out.is_contiguous() and (qkv.stride(-1) == 1) and (qkv.stride(0) % 2 == 0) and (qkv.storage_offset() % 2 == 0) and (q_out.storage_offset() % 2 == 0) and (k_out.storage_offset() % 2 == 0) and (eps == 1e-12)
    if eligible:
        _a4_rope_packed_io[triton.cdiv(m, 8), 9](qkv, qkv.stride(0), positions, q_weight, k_weight, cos_sin_cache, cos_sin_cache.stride(0), q_out, k_out, m, eps, NUM_Q_HEADS=8, NUM_KV_HEADS=1, HEAD_DIM=128, BLOCK_T=8, num_warps=4)
    else:
        _a3flat2_native_impl(qkv, positions, q_weight, k_weight, cos_sin_cache, eps, q_out, k_out)

@kiln_patch('qk_rope_packed_io', phase='all', regime='M<=256,D128,H8HK1', targets=['ErgoAttention.forward.__globals__.qk_norm_rope', 'torch.ops.vllm.ergo_qk_norm_rope.CUDA'], description='Original frontend/schema/output buffers; exact packed IO CUDA implementation')
def patch_rope_dispatch(model):
    count = 0
    for _, layer in model.named_modules():
        if type(layer).__name__ != 'ErgoAttention' or layer.rotary_emb is None:
            continue
        forward = getattr(layer.forward, '__func__', layer.forward)
        namespace = getattr(forward, '__globals__', {})
        if namespace.get('qk_norm_rope') is not _a3flat2_native_frontend:
            raise RuntimeError('Conflicting RoPE frontend; do not combine RoPE variants')
        count += 1
    if not count:
        return
    lib = torch.library.Library('vllm', 'IMPL', 'CUDA')
    try:
        lib.impl('ergo_qk_norm_rope', _a3flat2_cuda_impl, allow_override=True)
    except BaseException:
        lib._destroy()
        raise
    print(f'[agent_3] native RoPE CUDA override installed layers={count}', flush=True)

    def undo(_model):
        try:
            torch.cuda.synchronize()
        finally:
            lib._destroy()
    return undo
import dataclasses
import functools
import hashlib
import importlib
import os
from pathlib import Path
import types
import torch
from kiln.patches import kiln_patch, make_composite_forward
_K_BUFFER = 'constexpr uint32_t nbKBuffers = 2;'

@functools.cache
def _variant_spec(kind, *args):
    from flashinfer.jit.xqa import gen_xqa_module
    original = gen_xqa_module(*args)
    source = original.sources[0]
    text = source.read_text()
    if text.count(_K_BUFFER) != 1 or 'constexpr uint32_t nbValidRows = rowsPerBlock;' not in text:
        raise RuntimeError('Native XQA source anchors differ')
    if kind == 'm16k1':
        prefetch = '          loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n          ldgsts::commitGroup();'
        wait = '          if constexpr (!syncKTileEarly) {\n            // synchronize k\n            ldgsts::waitGroup<1>();\n          }'
        advance = '          idxCurrSMemKBuf++;\n        }\n        return acc;'
        for needle in (prefetch, wait, advance):
            if text.count(needle) != 1:
                raise RuntimeError('Native K pipeline anchors differ')
        text = text.replace(prefetch, '          if constexpr (nbKBuffers > 1) {\n            loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n            ldgsts::commitGroup();\n          }')
        text = text.replace(wait, '          if constexpr (!syncKTileEarly) {\n            // Synchronize the current tile; K1 has no in-flight next-tile buffer.\n            if constexpr (nbKBuffers == 1) {\n              ldgsts::waitGroup<0>();\n              __syncwarp();\n            } else {\n              ldgsts::waitGroup<1>();\n            }\n          }')
        text = text.replace(advance, "          if constexpr (nbKBuffers == 1) {\n            // K is private to this gemm0 warp. Complete every lane's reads before reuse.\n            __syncwarp();\n            loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n            ldgsts::commitGroup();\n          }\n          idxCurrSMemKBuf++;\n        }\n        return acc;")
        text = text.replace(_K_BUFFER, 'constexpr uint32_t nbKBuffers = 1;')
    elif kind != 'm16k2':
        raise ValueError(kind)
    text = '#define kernel_mha _a2_xqa_' + kind + '\n' + text
    flags = [*(original.extra_cuda_cflags or []), '-DM_TILESIZE=16']
    key = hashlib.sha256((text + repr(flags)).encode()).hexdigest()[:12]
    directory = Path(os.environ.get('KILN_CACHE_DIR', str(Path.home() / '.cache/kiln'))) / 'a2_xqa_m16' / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'mha.cu'
    if not target.exists() or target.read_text() != text:
        temporary = directory / f'mha.{os.getpid()}.tmp'
        temporary.write_text(text)
        os.replace(temporary, target)
    specific = original.extra_cuda_cflags_by_source
    if specific:
        specific = {str(target) if Path(k) == source else k: v for k, v in specific.items()}
    return dataclasses.replace(original, name=original.name + '_a2_' + kind + '_' + key, sources=[target, *original.sources[1:]], extra_cuda_cflags=flags, extra_cflags=[*(original.extra_cflags or []), '-DM_TILESIZE=16'], extra_cuda_cflags_by_source=specific, extra_include_dirs=[*(original.extra_include_dirs or []), source.parent])

@functools.cache
def _variant_getter(kind):
    module = importlib.import_module('flashinfer.xqa')
    original = module._get_xqa_module_cached.__wrapped__
    namespace = dict(original.__globals__)
    namespace['gen_xqa_module'] = functools.partial(_variant_spec, kind)
    clone = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    return functools.cache(clone)

def _a3_global_kiln_build():
    for kind in ('m16k2', 'm16k1'):
        _variant_spec(kind, torch.bfloat16, torch.bfloat16, 64, 128, 8, False, torch.bfloat16, 9, False).build()

def patch_xqa(model):
    module = importlib.import_module('flashinfer.xqa')
    original = module.get_xqa_module
    chosen = _variant_getter('m16k1')
    chosen(torch.bfloat16, torch.bfloat16, 64, 128, 8, False, torch.bfloat16, 9, False)
    active = [False]

    def getter(input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q=False):
        args = (input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q)
        if args == (torch.bfloat16, torch.bfloat16, 64, 128, 8, False, torch.bfloat16, 9, False):
            if not active[0]:
                active[0] = True
                print('[agent_2] XQA M16/K1 globalQ9 active', flush=True)
            return chosen(*args)
        return original(input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q)
    module.get_xqa_module = getter

    def undo(_):
        module.get_xqa_module = original
    return undo
_LOCAL_N32_K_BUFFER = 'constexpr uint32_t nbKBuffers = 2;'

@functools.cache
def _local_variant_spec(kind, *args):
    from flashinfer.jit.xqa import gen_xqa_module
    original = gen_xqa_module(*args)
    source = original.sources[0]
    text = source.read_text()
    if text.count(_LOCAL_N32_K_BUFFER) != 1 or 'constexpr uint32_t nbValidRows = rowsPerBlock;' not in text:
        raise RuntimeError('Native XQA source anchors differ')
    if kind in ('m16k1', 'm8k1', 'm8k1n32', 'm16k1n32'):
        prefetch = '          loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n          ldgsts::commitGroup();'
        wait = '          if constexpr (!syncKTileEarly) {\n            // synchronize k\n            ldgsts::waitGroup<1>();\n          }'
        advance = '          idxCurrSMemKBuf++;\n        }\n        return acc;'
        for needle in (prefetch, wait, advance):
            if text.count(needle) != 1:
                raise RuntimeError('Native K pipeline anchors differ')
        text = text.replace(prefetch, '          if constexpr (nbKBuffers > 1) {\n            loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n            ldgsts::commitGroup();\n          }')
        text = text.replace(wait, '          if constexpr (!syncKTileEarly) {\n            // Synchronize the current tile; K1 has no in-flight next-tile buffer.\n            if constexpr (nbKBuffers == 1) {\n              ldgsts::waitGroup<0>();\n              __syncwarp();\n            } else {\n              ldgsts::waitGroup<1>();\n            }\n          }')
        text = text.replace(advance, "          if constexpr (nbKBuffers == 1) {\n            // K is private to this gemm0 warp. Complete every lane's reads before reuse.\n            __syncwarp();\n            loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext);\n            ldgsts::commitGroup();\n          }\n          idxCurrSMemKBuf++;\n        }\n        return acc;")
        text = text.replace(_LOCAL_N32_K_BUFFER, 'constexpr uint32_t nbKBuffers = 1;')
    elif kind != 'm16k2':
        raise ValueError(kind)
    if kind in ('m8k1', 'm8k1n32'):
        anchor = '#if __CUDA_ARCH__ == 900 && M_TILESIZE == 16'
        if text.count(anchor) != 1:
            raise RuntimeError('Native launch bounds anchor differs')
        text = text.replace(anchor, '#if __CUDA_ARCH__ == 900 && M_TILESIZE <= 16')
    if kind in ('m8k1n32', 'm16k1n32'):
        qbase = 'uint32_t const idxHeadTokenInGrp = (blockIdx.y % nbTokenBlocksPerGrp) * warpTile.y;'
        qwin = 'uint32_t const ctaTokenRowBeg = min(idxHeadTokenInGrp / headGrpSize, actualQSeqLen - 1);'
        if text.count(qbase) != 1 or text.count(qwin) != 1:
            raise RuntimeError('Native Q base/window anchors differ')
        text = text.replace(qbase, qbase.replace('warpTile.y', 'rowsPerBlock'))
        text = text.replace(qwin, 'uint32_t const ctaTokenRowBeg = min((idxHeadTokenInGrp / 32u) * (32u / headGrpSize), actualQSeqLen - 1);')
    text = '#define kernel_mha _a2_xqa_' + kind + '\n' + text
    flags = [*(original.extra_cuda_cflags or []), f"-DM_TILESIZE={(8 if kind in ('m8k1', 'm8k1n32') else 16)}"]
    key = hashlib.sha256((text + repr(flags)).encode()).hexdigest()[:12]
    directory = Path(os.environ.get('KILN_CACHE_DIR', str(Path.home() / '.cache/kiln'))) / 'a2_xqa_m16' / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'mha.cu'
    if not target.exists() or target.read_text() != text:
        temporary = directory / f'mha.{os.getpid()}.tmp'
        temporary.write_text(text)
        os.replace(temporary, target)
    specific = original.extra_cuda_cflags_by_source
    if specific:
        specific = {str(target) if Path(k) == source else k: v for k, v in specific.items()}
    return dataclasses.replace(original, name=original.name + '_a2_' + kind + '_' + key, sources=[target, *original.sources[1:]], extra_cuda_cflags=flags, extra_cflags=[*(original.extra_cflags or []), f"-DM_TILESIZE={(8 if kind in ('m8k1', 'm8k1n32') else 16)}"], extra_cuda_cflags_by_source=specific, extra_include_dirs=[*(original.extra_include_dirs or []), source.parent])

@functools.cache
def _local_variant_getter(kind):
    module = importlib.import_module('flashinfer.xqa')
    original = module._get_xqa_module_cached.__wrapped__
    namespace = dict(original.__globals__)
    namespace['gen_xqa_module'] = functools.partial(_local_variant_spec, kind)
    clone = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    return functools.cache(clone)

def _a3_local_kiln_build():
    for kind in ('m16k1n32',):
        _local_variant_spec(kind, torch.bfloat16, torch.bfloat16, 64, 128, 8, True, torch.bfloat16, 9, False).build()

class PrivateState:

    def __init__(self, device):
        self.scratch = torch.empty(32 * 1024 * 1024, device=device, dtype=torch.uint8)
        self.sem = torch.zeros(8 * 1024 * 1024, device=device, dtype=torch.uint8)

def _local_module(native, chosen, state):
    active = [False]

    def xqa(run_sm90_fp8_mha, sm_count, num_kv_heads, sliding_win_size, q_scale, output, rcp_out_scale, q, sinks, k_cache, v_cache, k_sf_cache, v_sf_cache, page_table, max_seq_len, seq_lens, batch_size, kv_scale, semaphores, workspace_buffer, enable_pdl, q_seq_len, q_cu_seq_lens, mask):
        eligible = not run_sm90_fp8_mha and sliding_win_size == 512 and (q_seq_len == 9) and (q_cu_seq_lens is None) and (sinks is None) and (k_sf_cache is None) and (v_sf_cache is None) and (num_kv_heads == 1) and (0 < batch_size <= 32) and (sm_count is not None) and (sm_count > 0) and (seq_lens.shape[0] == batch_size) and (q.shape[-2:] == (8, 128)) and output.is_contiguous() and (output.numel() <= 4096 * 1024) and (q.device == state.scratch.device)
        fn = native.xqa
        if eligible:
            fn = chosen.xqa
            sm_count = min(sm_count, 6 * batch_size * num_kv_heads)
            workspace_buffer = state.scratch
            semaphores = state.sem
            enable_pdl = False
            if not active[0]:
                active[0] = True
                print('[agent_2] LOCAL M16/K1 private6 SW512/Q9 active', flush=True)
        return fn(run_sm90_fp8_mha, sm_count, num_kv_heads, sliding_win_size, q_scale, output, rcp_out_scale, q, sinks, k_cache, v_cache, k_sf_cache, v_sf_cache, page_table, max_seq_len, seq_lens, batch_size, kv_scale, semaphores, workspace_buffer, enable_pdl, q_seq_len, q_cu_seq_lens, mask)
    return types.SimpleNamespace(xqa=xqa)

def patch_xqa_local(model):
    module = importlib.import_module('flashinfer.xqa')
    original = module.get_xqa_module
    fixed = (torch.bfloat16, torch.bfloat16, 64, 128, 8, True, torch.bfloat16, 9, False)
    native = original(*fixed)
    chosen = _local_variant_getter('m16k1n32')(*fixed)
    with torch.inference_mode():
        state = PrivateState(next(model.parameters()).device)
    selected = _local_module(native, chosen, state)

    def getter(input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q=False):
        args = (input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q)
        return selected if args == fixed else original(*args)
    module.get_xqa_module = getter

    def undo(_):
        try:
            torch.cuda.synchronize(state.scratch.device)
        finally:
            module.get_xqa_module = original
    return undo

@kiln_patch('xqa_global_local_m16', phase='decode', regime='BF16/H128/GQA8/Q9/uniform;global|SW512', targets=['FlashInferImpl.XQA'], description='Compose disjoint global and local XQA specializations with atomic LIFO restoration')
def patch_xqa_global_local(model):
    undos = []

    def rollback(owner):
        first_error = None
        try:
            torch.cuda.synchronize(next(owner.parameters()).device)
        except BaseException as exc:
            first_error = exc
        while undos:
            try:
                undos.pop()(owner)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
    try:
        for install in (patch_xqa, patch_xqa_local):
            undo = install(model)
            if callable(undo):
                undos.append(undo)
    except BaseException:
        rollback(model)
        raise
    return rollback

def _a2_tma_base_kiln_build():
    _a3_global_kiln_build()
    _a3_local_kiln_build()
'Skip TMA metadata/barrier work when this CTA can never have a full K tile.'

def _a2_tma_apply_tma_guard(text):
    anchor = '    uint32_t a2TmaState = 0; // bit0 expected parity, bit1 pending TMA'
    assert text.count(anchor) == 1
    start = text.index(anchor) + len(anchor)
    end = text.index('\n    auto loadKTilePart =', start)
    setup = text[start:end]
    text = text[:start] + '\n    if (seqIterInit + 1 < nbSeqIters) {' + setup + '\n    }' + text[end:]
    begin = text.index('    // All TMA copies have been consumed; retire the valid object once.')
    end = text.index('\n  } else {\n    assert(warpIdx.z == 1);', begin)
    cleanup = text[begin:end]
    text = text[:begin] + '    if (seqIterInit + 1 < nbSeqIters) {\n' + cleanup + '\n    }' + text[end:]
    return text
'Reuse a valid TMA barrier across phases; preserve the tested copy/math path.'

def _a2_tma_apply_tma_reuse(text):

    def once(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise RuntimeError('TMA reuse anchor differs: ' + old[:80])
        text = text.replace(old, new)
    once('    bool a2KIsTma = false;', '    uint32_t a2TmaState = 0; // bit0 expected parity, bit1 pending TMA\n    if (laneId() == 0) {\n      uint32_t const bar = static_cast<uint32_t>(\n          __cvta_generic_to_shared(&smem.a2_k_tma_bar[warpIdx.x]));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");\n      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    }\n    __syncwarp();')
    once('        a2KIsTma = true;', '        a2TmaState |= 2u;')
    once('        a2KIsTma = false;', '        a2TmaState &= 1u;')
    once('          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");\n          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n', '')
    once("        __syncwarp(); // Publish lane 0's barrier initialization to all waiters.\n", '')
    once('              if (a2KIsTma) {', '              if (a2TmaState & 2u) {')
    once('mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;', 'mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;')
    once(': "=r"(ready) : "r"(bar) : "memory");', ': "=r"(ready) : "r"(bar), "r"(a2TmaState & 1u) : "memory");')
    once('                // Every lane must finish waiting before the owner invalidates.\n                __syncwarp();\n                if (laneId() == 0) {\n                  asm volatile("mbarrier.inval.shared::cta.b64 [%0];"\n                               :: "r"(bar) : "memory");\n                }', '                a2TmaState ^= 1u;')
    once('      unused(xBar.produced.arrive());\n    }\n  } else {\n    assert(warpIdx.z == 1);', '      unused(xBar.produced.arrive());\n    }\n    // All TMA copies have been consumed; retire the valid object once.\n    __syncwarp();\n    if (laneId() == 0) {\n      uint32_t const bar = static_cast<uint32_t>(\n          __cvta_generic_to_shared(&smem.a2_k_tma_bar[warpIdx.x]));\n      asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");\n    }\n  } else {\n    assert(warpIdx.z == 1);')
    if 'a2KIsTma' in text:
        raise RuntimeError('Old pending-state reference remains')
    return text
'CPU source transform for strict BF16 global XQA TMA K-copy research.'

def _a2_tma_apply_tma(text):

    def replace_once(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise RuntimeError('TMA source anchor differs: ' + old[:80])
        text = text.replace(old, new)
    replace_once('struct alignas(128) SharedMem {', 'struct alignas(1024) SharedMem {\n  uint64_t a2_k_tma_bar[4];')
    replace_once('  uint64_t a2_k_tma_bar[4];', '')
    replace_once('  KSmemBuffer k[ctaShapeInWarps.x][nbKBuffers];', '  KSmemBuffer k[ctaShapeInWarps.x][nbKBuffers];\n  uint64_t a2_k_tma_bar[4];')
    replace_once('float const qScaleValue = qScalePtr != nullptr ? qScalePtr[0] : qScale;', '// Strict specialization: caller supplies original q_scale == 1.0.\n  float const qScaleValue = 1.0F;')
    replace_once('    auto loadKTilePart =', '    bool a2KIsTma = false;\n    if (laneId() == 0) {\n      asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;"\n                   :: "l"(qScalePtr) : "memory");\n    }\n    auto loadKTilePart =')
    begin = text.index('    auto loadKTilePart =')
    end = text.index('\n    };', begin)
    body = text[begin:end]
    anchor = '      bool const isFullTile = (seqIter + 1 < nbSeqIters);'
    assert body.count(anchor) == 1
    body = body.replace(anchor, anchor + '\n      // Every warp covers one 64-token page; tails retain native zero-fill.\n      if (isFullTile && (pageIdx[0] & (1U << 31)) == 0) {\n        a2KIsTma = true;\n        // All K readers cross the generic-to-async proxy before buffer reuse.\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        __syncwarp();\n        if (laneId() == 0) {\n          uint32_t const bar = static_cast<uint32_t>(\n              __cvta_generic_to_shared(&smem.a2_k_tma_bar[warpIdx.x]));\n          uint32_t const tile = static_cast<uint32_t>(__cvta_generic_to_shared(&dst));\n          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");\n          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 8192;"\n                       :: "r"(bar) : "memory");\n          auto const* descriptor = reinterpret_cast<CUtensorMap const*>(qScalePtr);\n          uint32_t const col = idxPart * 64;\n          uint32_t const token = 0;\n          uint32_t const page = pageIdx[0];\n          asm volatile(\n              "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "\n              "[%0], [%1, {%2, %3, %4}], [%5];"\n              :: "r"(tile), "l"(descriptor), "r"(col), "r"(token), "r"(page),\n                 "r"(bar) : "memory");\n        }\n        __syncwarp(); // Publish lane 0\'s barrier initialization to all waiters.\n      } else {\n        a2KIsTma = false;\n')
    tail = '#if BEAM_WIDTH > 1\n      // to make sure all threads has finished usage of cache indir and pages'
    assert body.count(tail) == 1
    body = body.replace(tail, '      } // native copy fallback; retain the common next-page advance\n\n' + tail)
    text = text[:begin] + body + text[end:]
    wait = '              ldgsts::waitGroup<0>();\n              __syncwarp();'
    replace_once(wait, '              ldgsts::waitGroup<0>();\n              if (a2KIsTma) {\n                uint32_t const bar = static_cast<uint32_t>(\n                    __cvta_generic_to_shared(&smem.a2_k_tma_bar[warpIdx.x]));\n                uint32_t ready;\n                do {\n                  asm volatile(\n                      "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; "\n                      "selp.b32 %0, 1, 0, p; }"\n                      : "=r"(ready) : "r"(bar) : "memory");\n                } while (!ready);\n                // Every lane must finish waiting before the owner invalidates.\n                __syncwarp();\n                if (laneId() == 0) {\n                  asm volatile("mbarrier.inval.shared::cta.b64 [%0];"\n                               :: "r"(bar) : "memory");\n                }\n              }\n              __syncwarp();')
    return '#include <cuda.h>\n' + text
'Research: native XQA 16-row tile, optionally one K shared-memory buffer.'
import dataclasses
import functools
import hashlib
import importlib
import os
from pathlib import Path
import types
import torch
from kiln.patches import kiln_patch, make_composite_forward
_a2_tma_K_BUFFER = 'constexpr uint32_t nbKBuffers = 2;'

def apply_qk_serial_halves(text):
    original = text
    anchor = 'template <typename KElemType>\n__device__ inline void smemQKPartGemm('
    assert text.count(anchor) == 1
    begin = text.index(anchor)
    end_marker = '// acc is used as both input and output\n// v needs transpose'
    end = text.index(end_marker, begin)
    native = text[begin:end]
    helper = native.replace('template <typename KElemType>', 'template <uint32_t A2_HALF, typename KElemType>', 1)
    helper = helper.replace('void smemQKPartGemm(', 'void a2_smemQKHalfPartGemm(', 1)
    assertion = '  assert(qColBeg % (SharedMem::KSmemBuffer::cols) == 0);'
    assert helper.count(assertion) == 1
    helper = helper.replace(assertion, assertion + '\n  static_assert(A2_HALF < 2 && warpTile.x == 64 && SPEC_DEC && !SLIDING_WINDOW &&\n                BEAM_WIDTH == 1 && inputElemSize == 2 && cacheElemSize == 2 &&\n                !ENABLE_4BIT_KV_CACHE);')
    rows = 'exactDiv(warpTile.x, 8 * mnExK)'
    assert helper.count(rows) == 2
    helper = helper.replace(rows, 'exactDiv(warpTile.x, 16 * mnExK)')
    load = 'warp, k, 0, kExK * kSliceCols * s);'
    assert helper.count(load) == 1
    helper = helper.replace(load, 'warp, k, A2_HALF * (warpTile.x / 2), kExK * kSliceCols * s);')
    destination = 'acc(i, j * mnExK + n).data'
    assert helper.count(destination) == 1
    helper = helper.replace(destination, 'acc(i, (A2_HALF * kSliceRows + j) * mnExK + n).data')
    call_begin = text.index('          smemQKPartGemm<KElemType>(')
    call_end = text.index('\n          );', call_begin) + len('\n          );')
    call = text[call_begin:call_end]
    assert text.count(call) == 1
    pair = '\n'.join((call.replace('smemQKPartGemm<KElemType>', f'a2_smemQKHalfPartGemm<{half}, KElemType>') for half in (0, 1)))
    text = text.replace(call, pair)
    text = text.replace(end_marker, helper + end_marker, 1)
    inverse = text.replace(helper, '', 1).replace(pair, call, 1)
    assert inverse == original, 'serial-half source inverse changed unrelated bytes'
    return text

def apply_khalf_cp_pipeline(text):
    original = text
    changes = []

    def once(old, new):
        nonlocal text
        assert text.count(old) == 1, (old, text.count(old))
        text = text.replace(old, new)
        changes.append((old, new))
    once('constexpr uint32_t nbKBuffers = 2;', 'constexpr uint32_t nbKBuffers = 1;')
    begin = text.index('    auto loadKTilePart =')
    end = text.index('\n    };', begin) + len('\n    };')
    loader = text[begin:end]
    modified = loader.replace('uint32_t idxPart) mutable {', 'uint32_t idxPart, uint32_t idxHalf) mutable {')
    assert modified != loader
    anchor = '      assert(idxBeam < beamWidth);'
    assert modified.count(anchor) == 1
    modified = modified.replace(anchor, anchor + '\n      static_assert(SPEC_DEC && !SLIDING_WINDOW && BEAM_WIDTH == 1 &&\n                    inputElemSize == 2 && cacheElemSize == 2 && warpTile.x == 64 &&\n                    !ENABLE_4BIT_KV_CACHE);\n      if (seqIter >= nbSeqIters) return;')
    assert modified.count('uint32_t const dstHeadOffset = 0;') == 1
    modified = modified.replace('uint32_t const dstHeadOffset = 0;', 'uint32_t const dstHeadOffset = (warpTile.x / 2) * idxHalf;')
    offset = 'ctaTile.x * seqIter + warpTile.x * warpIdx.x;'
    assert modified.count(offset) == 1
    modified = modified.replace(offset, 'ctaTile.x * seqIter + warpTile.x * warpIdx.x + (warpTile.x / 2) * idxHalf;')
    copy_anchor = 'copyPartialHeadsAsync<PaddedCacheHead, warpTile.x, nbPartsPerCacheKHead,'
    assert modified.count(copy_anchor) == 2
    modified = modified.replace(copy_anchor, 'copyPartialHeadsAsync<PaddedCacheHead, warpTile.x / 2, nbPartsPerCacheKHead,')
    advance = 'if (idxPart + 1 == nbPartsPerCacheKHead) {'
    assert modified.count(advance) == 1
    modified = modified.replace(advance, 'if (idxPart + 1 == nbPartsPerCacheKHead && idxHalf == 1) {')
    once(loader, modified)
    initial = '    loadKTilePart(seqIterInit, 0, 0);\n    ldgsts::commitGroup();  // @fixme: do prefetch for next iter tile if last part\n    idxCurrSMemKBuf++;'
    once(initial, '    loadKTilePart(seqIterInit, 0, 0, 0);\n    ldgsts::commitGroup();\n    loadKTilePart(seqIterInit, 0, 0, 1);\n    ldgsts::commitGroup();\n    idxCurrSMemKBuf++;')
    begin = text.index('          constexpr bool syncKTileEarly =', text.index('      auto runGemm0 ='))
    end = text.index('          idxCurrSMemKBuf++;\n        }\n        return acc;', begin) + len('          idxCurrSMemKBuf++;')
    body = text[begin:end]
    pipeline = '          static_assert(nbKBuffers == 1);\n#ifdef __CUDA_ARCH__\n          static_assert(nbPartsPerKHead == 2);\n#endif\n          uint32_t idxPartNext, idxBeamNext, nNextBias;\n          mha::tie(idxPartNext, idxBeamNext, nNextBias) =\n              isConvergedTile(seqIter) ? carryLE<nbPartsPerKHead, 1U>(p + 1, idxBeam, 0U)\n                                       : carryLE<nbPartsPerKHead, beamWidth>(p + 1, idxBeam, 0U);\n          SharedMem::QSmemBuffer const& smemQ = smem.q[warpIdx.y][0];\n          constexpr uint32_t qOffsetPerPart = exactDiv(elemsPerKHeadPart, inputElemsPerGrain);\n          uint32_t const smemQOffset = qOffsetPerPart * p;\n          SharedMem::KSmemBuffer const& smemKPart = getSMemKTile(0);\n          ldgsts::waitGroup<1>();\n          __syncwarp();\n          a2_smemQKHalfPartGemm<0, KElemType>(warp, acc, smemQ, smemQOffset, smemKPart);\n          __syncwarp();\n          loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext, 0);\n          ldgsts::commitGroup();\n          ldgsts::waitGroup<1>();\n          __syncwarp();\n          a2_smemQKHalfPartGemm<1, KElemType>(warp, acc, smemQ, smemQOffset, smemKPart);\n          __syncwarp();\n          loadKTilePart(seqIter + seqStrideIters * nNextBias, idxBeamNext, idxPartNext, 1);\n          ldgsts::commitGroup();'
    once(body, pipeline)
    finish = '      unused(xBar.produced.arrive());\n    }\n  } else {\n    assert(warpIdx.z == 1);'
    once(finish, '      unused(xBar.produced.arrive());\n    }\n    ldgsts::waitGroup<0>();\n    __syncwarp();\n  } else {\n    assert(warpIdx.z == 1);')
    inverse = text
    for old, new in reversed(changes):
        assert inverse.count(new) == 1
        inverse = inverse.replace(new, old)
    assert inverse == original, 'half-copy pipeline inverse changed unrelated bytes'
    return text

def apply_khalf_tma_pipeline(text):
    original = text
    changes = []

    def once(old, new):
        nonlocal text
        assert text.count(old) == 1, (old, text.count(old))
        text = text.replace(old, new)
        changes.append((old, new))
    once('struct alignas(128) SharedMem {', 'struct alignas(1024) SharedMem {')
    once('  KSmemBuffer k[ctaShapeInWarps.x][nbKBuffers];', '  KSmemBuffer k[ctaShapeInWarps.x][nbKBuffers];\n  uint64_t a2_k_half_bar[4][2];')
    once('float const qScaleValue = qScalePtr != nullptr ? qScalePtr[0] : qScale;', '// Strict specialization: original q_scale is one; pointer carries tile32 descriptor.\n  float const qScaleValue = 1.0F;')
    setup = '    uint32_t a2HalfTmaState = 0;\n    if (seqIterInit + 1 < nbSeqIters) {\n      if (laneId() == 0) {\n        asm volatile("fence.proxy.tensormap::generic.acquire.sys [%0], 128;" :: "l"(qScalePtr) : "memory");\n#pragma unroll\n        for (uint32_t half = 0; half < 2; ++half) {\n          uint32_t const bar = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.a2_k_half_bar[warpIdx.x][half]));\n          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");\n        }\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      }\n      __syncwarp();\n    }\n'
    once('    auto loadKTilePart =', setup + '    auto loadKTilePart =')
    begin = text.index('    auto loadKTilePart =')
    end = text.index('\n    };', begin)
    old = text[begin:end]
    new = old
    anchor = '      bool const isFullTile = (seqIter + 1 < nbSeqIters);'
    tma = '\n      uint32_t const halfShift = 2 * idxHalf;\n      if (isFullTile && (pageIdx[0] & (1U << 31)) == 0) {\n        a2HalfTmaState |= 2u << halfShift;\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        __syncwarp();\n        if (laneId() == 0) {\n#ifdef __CUDA_ARCH__\n          static_assert(sizeof(SharedMem::KSmemBuffer) == 8192);\n#endif\n          uint32_t const bar = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.a2_k_half_bar[warpIdx.x][idxHalf]));\n          uint32_t const tile = static_cast<uint32_t>(__cvta_generic_to_shared(&dst)) + 4096u * idxHalf;\n          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 4096;" :: "r"(bar) : "memory");\n          auto const* descriptor = reinterpret_cast<CUtensorMap const*>(qScalePtr);\n          uint32_t const col = idxPart * 64;\n          uint32_t const token = 32 * idxHalf;\n          uint32_t const page = pageIdx[0];\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "\n                       "[%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(tile), "l"(descriptor), "r"(col), "r"(token), "r"(page), "r"(bar) : "memory");\n        }\n        __syncwarp();\n      } else {\n        a2HalfTmaState &= ~(2u << halfShift);\n'
    assert new.count(anchor) == 1
    new = new.replace(anchor, anchor + tma)
    tail = '#if BEAM_WIDTH > 1\n      // to make sure all threads has finished usage of cache indir and pages'
    assert new.count(tail) == 1
    new = new.replace(tail, '      } // Native half-copy fallback, with common page advance below.\n' + tail)
    once(old, new)
    for half in (0, 1):
        anchor = f'          a2_smemQKHalfPartGemm<{half}, KElemType>'
        wait = f'          if (a2HalfTmaState & (2u << {2 * half})) {{\n            uint32_t const bar = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.a2_k_half_bar[warpIdx.x][{half}]));\n            uint32_t ready;\n            do {{\n              asm volatile("{{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "\n                           "selp.b32 %0, 1, 0, p; }}"\n                           : "=r"(ready) : "r"(bar), "r"((a2HalfTmaState >> {2 * half}) & 1u) : "memory");\n            }} while (!ready);\n            __syncwarp();\n            a2HalfTmaState ^= 1u << {2 * half};\n          }}\n'
        once(anchor, wait + anchor)
    finish = '    ldgsts::waitGroup<0>();\n    __syncwarp();\n  } else {\n    assert(warpIdx.z == 1);'
    cleanup = '    ldgsts::waitGroup<0>();\n    __syncwarp();\n    if (seqIterInit + 1 < nbSeqIters) {\n      if (laneId() == 0) {\n#pragma unroll\n        for (uint32_t half = 0; half < 2; ++half) {\n          uint32_t const bar = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.a2_k_half_bar[warpIdx.x][half]));\n          asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");\n        }\n      }\n    }\n  } else {\n    assert(warpIdx.z == 1);'
    once(finish, cleanup)
    inverse = text
    for old, new in reversed(changes):
        assert inverse.count(new) == 1
        inverse = inverse.replace(new, old)
    assert inverse == original, 'TMA-half inverse changed unrelated source'
    return '#include <cuda.h>\n' + text

def apply_query_first(text):
    original = text
    grid = 'dim3 const dimGrid{nbSubSeqPerSeq, nbKHeads * nbTokenBlocksPerGrp, batchSize};'
    swapped = 'dim3 const dimGrid{nbKHeads * nbTokenBlocksPerGrp, nbSubSeqPerSeq, batchSize};'
    assert text.count(grid) == 2
    text = text.replace('gridDim.', '_a2_qf_logicalGrid().').replace('blockIdx.', '_a2_qf_logicalBlock().')
    text = text.replace(grid, swapped)
    helpers = '__device__ __forceinline__ uint3 _a2_qf_logicalGrid() {\n  return uint3{gridDim.y, gridDim.x, gridDim.z};\n}\n__device__ __forceinline__ uint3 _a2_qf_logicalBlock() {\n  return uint3{blockIdx.y, blockIdx.x, blockIdx.z};\n}\n\n'
    marker = '// There are 4 ways to pass ctaRowMax backward'
    assert text.count(marker) == 1
    text = text.replace(marker, helpers + marker)
    inverse = text.replace(helpers, '').replace(swapped, grid)
    inverse = inverse.replace('_a2_qf_logicalGrid().', 'gridDim.').replace('_a2_qf_logicalBlock().', 'blockIdx.')
    assert inverse == original, 'query-first inverse must preserve every original byte'
    return text

@functools.cache
def _a2_tma_variant_spec(kind, *args):
    from flashinfer.jit.xqa import gen_xqa_module
    original = gen_xqa_module(*args)
    source = original.sources[0]
    text = source.read_text()
    if text.count(_a2_tma_K_BUFFER) != 1 or 'constexpr uint32_t nbValidRows = rowsPerBlock;' not in text:
        raise RuntimeError('Native XQA source anchors differ')
    assert kind == 'm16khalftma'
    text = apply_qk_serial_halves(text)
    text = apply_khalf_cp_pipeline(text)
    text = apply_khalf_tma_pipeline(text)
    text = apply_query_first(text)
    text = '#define kernel_mha _a2_xqa_tma32pipe_' + kind + '\n' + text
    flags = [*(original.extra_cuda_cflags or []), '-DM_TILESIZE=16', '-Xptxas=--register-usage-level=2']
    key = hashlib.sha256((text + repr(flags)).encode()).hexdigest()[:12]
    directory = Path(os.environ.get('KILN_CACHE_DIR', str(Path.home() / '.cache/kiln'))) / 'a2_xqa_m16' / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'mha.cu'
    if not target.exists() or target.read_text() != text:
        temporary = directory / f'mha.{os.getpid()}.tmp'
        temporary.write_text(text)
        os.replace(temporary, target)
    specific = original.extra_cuda_cflags_by_source
    if specific:
        specific = {str(target) if Path(k) == source else k: v for k, v in specific.items()}
    return dataclasses.replace(original, name=original.name + '_a2_' + kind + '_' + key, sources=[target, *original.sources[1:]], extra_cuda_cflags=flags, extra_cflags=[*(original.extra_cflags or []), '-DM_TILESIZE=16'], extra_cuda_cflags_by_source=specific, extra_include_dirs=[*(original.extra_include_dirs or []), source.parent])

@functools.cache
def _a2_tma_variant_getter(kind):
    module = importlib.import_module('flashinfer.xqa')
    original = module._get_xqa_module_cached.__wrapped__
    namespace = dict(original.__globals__)
    namespace['gen_xqa_module'] = functools.partial(_a2_tma_variant_spec, kind)
    clone = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    return functools.cache(clone)
'Strict descriptor ownership and dispatch for the experimental TMA leaf.'
import ctypes as _a2_tma_ctypes
from kiln.patches import current_pd_role
_a2_tma_retained_attr = '_kiln_a2_tma_retained_descriptors'

def _a2_tma_float32_one(value):
    return type(value) is float and _a2_tma_ctypes.c_float(value).value == 1.0

def _a2_tma_cache_geometry(k):
    if k.dtype != torch.bfloat16 or k.ndim != 4 or tuple(k.shape[1:]) != (64, 1, 128) or (not k.is_cuda) or (not 0 < k.shape[0] <= 1 << 31) or (k.stride(-1) != 1) or (k.stride(1) != 256) or (k.stride(0) != 16384) or k.data_ptr() % 128:
        return None
    return (k.device.type, k.device.index, k.dtype, k.data_ptr(), tuple(k.shape[1:]), k.stride(0), k.stride(1), k.stride(3))

def _a2_tma_encode_descriptor(k):
    C = _a2_tma_ctypes
    backing = C.create_string_buffer(256)
    address = C.addressof(backing) + 63 & ~63
    dims = (C.c_uint64 * 3)(128, 64, 1 << 31)
    strides = (C.c_uint64 * 2)(k.stride(1) * 2, k.stride(0) * 2)
    box = (C.c_uint32 * 3)(64, 32, 1)
    element = (C.c_uint32 * 3)(1, 1, 1)
    driver = C.CDLL('libcuda.so.1')
    error = driver.cuTensorMapEncodeTiled(C.c_void_p(address), C.c_int(1), C.c_uint32(3), C.c_void_p(k.data_ptr()), dims, strides, box, element, C.c_int(0), C.c_int(3), C.c_int(0), C.c_int(0))
    if error:
        raise RuntimeError(f'TensorMap encode error {error}')
    payload = torch.tensor(list(C.string_at(address, 128)), dtype=torch.uint8)
    return payload.to(k.device).view(torch.float32)

class _a2_tma_DescriptorState:

    def __init__(self, device):
        self.device = device
        self.by_geometry = {}
        self.by_view = {}

    def prime(self, k):
        geometry = _a2_tma_cache_geometry(k)
        if geometry is None or k.device != self.device:
            return False
        if geometry not in self.by_geometry:
            self.by_geometry[geometry] = _a2_tma_encode_descriptor(k)
        return True

    def lookup(self, k):
        geometry = _a2_tma_cache_geometry(k)
        if geometry is None or k.device != self.device:
            return None
        key = (geometry, tuple(k.shape), tuple(k.stride()))
        descriptor = self.by_view.get(key)
        if descriptor is None:
            descriptor = self.by_geometry.get(geometry)
            if descriptor is not None:
                self.by_view[key] = descriptor
        return descriptor

    def clear(self):
        self.by_view.clear()
        self.by_geometry.clear()

def _a2_tma_prime_model(model, state):
    count = 0
    for layer in model.modules():
        impl = getattr(layer, 'impl', None)
        cache = getattr(layer, 'kv_cache', None)
        if type(impl).__name__ != 'FlashInferImpl' or tuple(getattr(impl, 'sliding_window', ())) != (-1, -1) or getattr(impl, 'num_kv_heads', None) != 1 or (getattr(impl, 'head_size', None) != 128) or (not isinstance(cache, torch.Tensor)) or (cache.ndim != 4) or (tuple(cache.shape[1:]) != (1, 64, 256)):
            continue
        k = cache.transpose(1, 2).split(128, dim=-1)[0]
        count += int(state.prime(k))
    return count

def _a2_tma_module(native, chosen, state):
    active = [False]

    def xqa(run_sm90_fp8_mha, sm_count, num_kv_heads, sliding_win_size, q_scale, output, rcp_out_scale, q, sinks, k_cache, v_cache, k_sf_cache, v_sf_cache, page_table, max_seq_len, seq_lens, batch_size, kv_scale, semaphores, workspace_buffer, enable_pdl, q_seq_len, q_cu_seq_lens, mask):
        eligible = not run_sm90_fp8_mha and num_kv_heads == 1 and (sliding_win_size == 0) and (max_seq_len > 256) and _a2_tma_float32_one(q_scale) and _a2_tma_float32_one(rcp_out_scale) and _a2_tma_float32_one(kv_scale) and (q_seq_len == 9) and (q_cu_seq_lens is None) and (sinks is None) and (k_sf_cache is None) and (v_sf_cache is None) and (0 < batch_size <= 16) and (q.dtype == torch.bfloat16) and (output.dtype == torch.bfloat16) and (k_cache.dtype == torch.bfloat16) and (v_cache.dtype == torch.bfloat16) and q.is_contiguous() and (q.shape[-2:] == (8, 128)) and (q.numel() == batch_size * 9 * 1024) and (output.numel() == q.numel()) and output.is_contiguous() and (seq_lens.shape[0] == batch_size) and (q.device == state.device) and (output.device == state.device) and (k_cache.device == state.device) and (v_cache.device == state.device) and (k_cache.shape == v_cache.shape) and (k_cache.stride() == v_cache.stride())
        descriptor = state.lookup(k_cache) if eligible else None
        fn = native.xqa
        if descriptor is not None:
            fn = chosen.xqa
            q_scale = descriptor
            if not active[0]:
                active[0] = True
                print('[agent_2] TMA global half32 pipeline active', flush=True)
        return fn(run_sm90_fp8_mha, sm_count, num_kv_heads, sliding_win_size, q_scale, output, rcp_out_scale, q, sinks, k_cache, v_cache, k_sf_cache, v_sf_cache, page_table, max_seq_len, seq_lens, batch_size, kv_scale, semaphores, workspace_buffer, enable_pdl, q_seq_len, q_cu_seq_lens, mask)
    return types.SimpleNamespace(xqa=xqa)

def _a2_tma_drain_retained():
    module = importlib.import_module('flashinfer.xqa')
    retained = getattr(module, _a2_tma_retained_attr, ())
    for device in {state.device for state in retained}:
        torch.cuda.synchronize(device)
    for state in retained:
        state.clear()
    if hasattr(module, _a2_tma_retained_attr):
        delattr(module, _a2_tma_retained_attr)

def _a2_tma_leaf_kiln_build():
    _a2_tma_variant_spec('m16khalftma', torch.bfloat16, torch.bfloat16, 64, 128, 8, False, torch.bfloat16, 9, False).build()

@kiln_patch('xqa_global_tma_guard', phase='decode', regime='globalBF16/H128/GQA8/Q9/uniform', targets=['FlashInferImpl.XQA:global'], description='Native K halves overlap through reusable TMA barriers')
def patch_xqa_tma(model):
    if current_pd_role(model) == 'prefill':
        return lambda _: None
    _a2_tma_drain_retained()
    module = importlib.import_module('flashinfer.xqa')
    original = module.get_xqa_module
    fixed = (torch.bfloat16, torch.bfloat16, 64, 128, 8, False, torch.bfloat16, 9, False)
    native = original(*fixed)
    chosen = _a2_tma_variant_getter('m16khalftma')(*fixed)
    state = _a2_tma_DescriptorState(next(model.parameters()).device)
    primed = _a2_tma_prime_model(model, state)
    print(f'[agent_2] TMA half32 descriptors primed for {primed} global layers', flush=True)
    if not primed:
        state.clear()
        return lambda _: None
    selected = _a2_tma_module(native, chosen, state)

    def getter(input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q=False):
        args = (input_dtype, kv_cache_dtype, page_size, head_dim, head_group_ratio, use_sliding_window, output_dtype, q_seq_len, use_ragged_q)
        return selected if args == fixed else original(*args)
    module.get_xqa_module = getter

    def undo(_):
        try:
            torch.cuda.synchronize(state.device)
        except BaseException:
            retained = list(getattr(module, _a2_tma_retained_attr, ()))
            retained.append(state)
            setattr(module, _a2_tma_retained_attr, retained)
            module.get_xqa_module = original
            raise
        module.get_xqa_module = original
        state.clear()
    return undo
KILN_PARENTS = ['215339-022d56']
KILN_TAGS = ['moe', 'marlin_activation', 'residual_schedule', 'residual_cuda_dispatch', 'qk_rope_packed_io', 'native_cuda_dispatch', 'attention', 'xqa_global_local_m16_native_window', 'xqa_global_tma_guard']

def kiln_build():
    _a2_tma_base_kiln_build()
    _a2_tma_leaf_kiln_build()
make_forward, _a2_tma_composite_restore = make_composite_forward([patch_marlin_activation, patch_residual_dispatch, patch_rope_dispatch, patch_xqa_global_local, patch_xqa_tma])

def restore(model):
    _a2_tma_composite_restore(model)
    _a2_tma_drain_retained()


"""UNQUALIFIED two-fresh-output collective prototype; no production installer."""
import uuid
import torch
from vllm.triton_utils import triton,tl
_COMM=None
_CA=None
_FALLBACK=None
_NCCL_SYMM=None

def _would_use_ca(x):
    comm = _COMM
    if comm is None:
        return False
    fi = getattr(comm, 'fi_ar_comm', None)
    use_fi = fi is not None and not fi.disabled and fi.should_use_fi_ar(x)
    nccl = getattr(comm, 'pynccl_comm', None)
    # The real native predicate is injected from the installed vLLM utility.
    if nccl is not None and not use_fi and _NCCL_SYMM(nccl.world_size, x):
        return False
    quick = getattr(comm, 'qr_comm', None)
    if quick is not None and not quick.disabled and quick.should_quick_allreduce(x):
        return False
    pcie = getattr(comm, 'fi_pcie_ipc_ar_comm', None)
    if pcie is not None and pcie.should_use(x):
        return False
    if use_fi:
        return False
    aiter = getattr(comm, 'aiter_ar_comm', None)
    if comm.use_aiter_allreduce and aiter is not None and not aiter.disabled and aiter.should_custom_ar(x):
        return False
    ca = comm.ca_comm
    return ca is not None and not ca.disabled and ca.should_custom_ar(x)

def _eligible(routed, shared):
    return (routed.device.type == 'cuda' and routed.ndim == 2
            and routed.shape[0] in (18, 27, 36)
            and routed.shape[1] == 8192 and routed.shape == shared.shape
            and routed.dtype == shared.dtype == torch.bfloat16
            and routed.device == shared.device and routed.is_contiguous()
            and shared.is_contiguous() and _CA is not None
            and _CA is getattr(_COMM, 'ca_comm', None)
            and routed.nbytes * 2 < _CA.max_size
            and _would_use_ca(routed) and _would_use_ca(shared))

def _check_metadata(routed, shared):
    if (routed.ndim != 2 or routed.shape != shared.shape
            or routed.dtype != shared.dtype or routed.device != shared.device):
        raise ValueError('paired inputs require matching two-dimensional metadata')

@triton.jit(do_not_specialize=['N'])
def _a4_split_bf16_bits_kernel(Joined, Routed, Shared, N, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    src=Joined.to(tl.pointer_type(tl.uint16))
    r=Routed.to(tl.pointer_type(tl.uint16))
    s=Shared.to(tl.pointer_type(tl.uint16))
    a=tl.load(src+i,i<N,other=0)
    b=tl.load(src+N+i,i<N,other=0)
    tl.store(r+i,a,i<N)
    tl.store(s+i,b,i<N)


def _split_to(joined,routed,shared):
    n=routed.numel()
    if routed.device.type=='cuda':
        _a4_split_bf16_bits_kernel[(triton.cdiv(n,1024),)](joined,routed,shared,n,BLOCK=1024,num_warps=4)
    else:
        routed.copy_(joined[:routed.shape[0]])
        shared.copy_(joined[routed.shape[0]:])


def _fresh_native_pair(routed_result,shared_result,routed,shared):
    # Preserve native values and guarantee the advertised fresh-output schema.
    r=routed_result.contiguous();s=shared_result.contiguous()
    aliases=torch._C._is_alias_of(r,s) or any(torch._C._is_alias_of(a,b) for a in (r,s) for b in (routed,shared))
    if aliases:
        r=r.clone(memory_format=torch.contiguous_format)
        s=s.clone(memory_format=torch.contiguous_format)
    return r,s


def _two_impl(routed:torch.Tensor,shared:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    _check_metadata(routed,shared)
    if _eligible(routed,shared):
        joined=_CA.custom_all_reduce(torch.cat((routed,shared),dim=0))
        assert joined is not None
        r=torch.empty_like(routed);s=torch.empty_like(shared)
        _split_to(joined,r,s)
        return r,s
    shared_result=_FALLBACK(shared)
    routed_result=_FALLBACK(routed)
    return _fresh_native_pair(routed_result,shared_result,routed,shared)


def _two_fake(routed,shared):
    _check_metadata(routed,shared)
    return routed.new_empty(routed.shape),shared.new_empty(shared.shape)

_TWO_OP=None


def paired(routed,shared):
    return _TWO_OP(routed,shared)



import types
from functools import partial
from kiln.patches import kiln_patch,make_composite_forward
from vllm.distributed import get_tp_group,tensor_model_parallel_all_reduce
from vllm.distributed.device_communicators.all_reduce_utils import should_nccl_symm_mem_allreduce
from vllm.model_executor.layers.linear import RowParallelLinear,apply_flattened
from vllm.models.ergo.nvidia.moe import ErgoMoE
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

KILN_TAGS=['paired_collective_two_fresh','all_reduce','moe']
KILN_PARENTS=['050804-9207f8','004423-e80ceb']
_A4_PAIR_RESTORE_ATTR='_kiln_a4_two_fresh_collective_restore_v1'


def _a4_shared_down_local(self,input_):
    output=apply_flattened(partial(self.quant_method.apply,self,bias=None),input_)
    return (output,None) if self.return_bias else output


def _a4_moe_paired(self,x):
    shared=self._shared_expert(x)
    logits=torch.mm(x,self.gate_kernel.t(),out_dtype=torch.float32)
    routed=self.experts(hidden_states=x,router_logits=logits)
    return paired(routed,shared)


def _a4_owner_eligible(owner):
    if type(owner).__name__!='ErgoMoE' or owner.is_sequence_parallel:
        return False
    down=owner.shared_down_proj;runner=owner.experts;cfg=runner.moe_config
    return (getattr(owner.forward,'__func__',None) is ErgoMoE.forward
        and getattr(down.forward,'__func__',None) is RowParallelLinear.forward
        and down.bias is None and down.input_is_parallel and down.reduce_results and down.tp_size==8
        and not runner._fused_output_is_reduced and not cfg.skip_final_all_reduce
        and not runner.enable_dbo and not cfg.moe_parallel_config.use_all2all_kernels
        and cfg.dp_size==1 and not cfg.is_sequence_parallel
        and runner.routed_input_transform is None and runner.routed_output_transform is None
        and runner.shared_experts is None
        and cfg.hidden_dim==8192 and cfg.hidden_dim_unpadded==8192
        and not isinstance(runner.router,ZeroExpertRouter))


def _a4_pair_drain(model):
    records=getattr(model,_A4_PAIR_RESTORE_ATTR,[])
    first=None
    for record in reversed(records):
        if record['done']:continue
        try:record['synchronize'](record['device'])
        except BaseException as exc:
            if first is None:first=exc
            continue
        for entry in reversed(record['entries']):
            if entry['done']:continue
            try:
                if entry['had']:setattr(entry['object'],entry['name'],entry['value'])
                elif entry['name'] in vars(entry['object']):delattr(entry['object'],entry['name'])
                entry['done']=True
            except BaseException as exc:
                if first is None:first=exc
        if not all(entry['done'] for entry in record['entries']):continue
        try:
            if record['op'] is not None and not record['destroyed']:
                record['op']._lib._destroy();record['destroyed']=True
            record['clear']()
            record['done']=True
        except BaseException as exc:
            if first is None:first=exc
    if records and all(record['done'] for record in records):
        try:delattr(model,_A4_PAIR_RESTORE_ATTR)
        except BaseException as exc:
            if first is None:first=exc
    if first is not None:raise first


@kiln_patch('paired_collective_two_fresh',regime='CA M18/27/36',phase='all',targets=['ErgoMoE.forward','RowParallelLinear.forward','FusedMoEConfig.skip_final_all_reduce'])
def patch_two_fresh_collective(model):
    global _COMM,_CA,_FALLBACK,_NCCL_SYMM,_TWO_OP
    _a4_pair_drain(model)
    if _TWO_OP is not None:raise RuntimeError('another pairedcollective owner is active')
    comm=get_tp_group().device_communicator
    ca=getattr(comm,'ca_comm',None)
    if ca is None or ca.disabled or ca.world_size!=8 or not ca.fully_connected or ca.mnnvl_only:return None
    owners=[m for m in model.modules() if type(m).__name__=='ErgoMoE']
    # A shared configuration can affect unpatched owners. Admit only unique owner configurations.
    cfg_counts={}
    for owner in owners:
        key=id(owner.experts.moe_config);cfg_counts[key]=cfg_counts.get(key,0)+1
    selected=[m for m in owners if cfg_counts[id(m.experts.moe_config)]==1 and _a4_owner_eligible(m)]
    if not selected:return None
    torch.cuda.synchronize(ca.device)
    record=dict(entries=[],device=ca.device,synchronize=torch.cuda.synchronize,op=None,destroyed=False,done=False)
    def clear():
        global _COMM,_CA,_FALLBACK,_NCCL_SYMM,_TWO_OP
        _COMM=_CA=_FALLBACK=_NCCL_SYMM=_TWO_OP=None
    record['clear']=clear
    setattr(model,_A4_PAIR_RESTORE_ATTR,[record])
    try:
        _COMM=comm;_CA=ca;_FALLBACK=tensor_model_parallel_all_reduce;_NCCL_SYMM=should_nccl_symm_mem_allreduce
        assert _CA is _COMM.ca_comm
        op=torch.library.custom_op('kiln_a4::paired_two_fresh_'+uuid.uuid4().hex[:12],_two_impl,mutates_args=())
        record['op']=op;op.register_fake(_two_fake);_TWO_OP=op
        for owner in selected:
            down=owner.shared_down_proj;cfg=owner.experts.moe_config
            for obj,name,value in ((cfg,'skip_final_all_reduce',True),(down,'forward',types.MethodType(_a4_shared_down_local,down)),(owner,'forward',types.MethodType(_a4_moe_paired,owner))):
                record['entries'].append(dict(object=obj,name=name,had=name in vars(obj),value=vars(obj).get(name),done=False))
                setattr(obj,name,value)
    except BaseException:
        try:_a4_pair_drain(model)
        except BaseException:pass
        raise
    print('[agent_4] paired_two_fresh installed='+str(len(selected)),flush=True)
    return _a4_pair_drain


_a4_auto_make,_a4_auto_restore=make_composite_forward([patch_marlin_activation,patch_residual_dispatch,patch_rope_dispatch,patch_xqa_global_local,patch_xqa_tma,patch_two_fresh_collective])

def _a4_pair_tma_drain(model):
    _a2_tma_drain_retained()


def restore(model):
    first=None
    for call in (_a4_auto_restore,_a4_pair_drain,_a4_pair_tma_drain):
        try:call(model)
        except BaseException as exc:
            if first is None:first=exc
    if first is not None:raise first


def make_forward(model):
    restore(model)
    try:return _a4_auto_make(model)
    except BaseException:
        try:restore(model)
        except BaseException:pass
        raise

KILN_TAGS=['moe', 'marlin_activation', 'residual_schedule', 'residual_cuda_dispatch', 'qk_rope_packed_io', 'native_cuda_dispatch', 'attention', 'xqa_global_local_m16_native_window', 'xqa_global_tma_guard', 'paired_collective_two_fresh', 'all_reduce', 'xqa_tma_half32_pipeline']
KILN_PARENTS=['050804-9207f8','004423-e80ceb']
