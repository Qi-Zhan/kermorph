"""
Fused Attention
===============

This is a Triton implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf)

Credits: OpenAI kernel team

Extra Credits:

* Original flash attention paper (https://arxiv.org/abs/2205.14135)
* Rabe and Staats (https://arxiv.org/pdf/2112.05682v2.pdf)

"""
import pytest
import torch
import os
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

@triton.jit
def _kernmorph_delta_0(__load_arg0_1, __index_p1, __index_p2, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len):
    return tl.where(~((__index_p2 <= __index_p1) & (__index_p1 - __index_p2 < __km_scalar_params_mask_window_size) | (__index_p2 < __km_scalar_params_mask_global_tokens)), -float('inf'), __load_arg0_1)
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == 'hip'

def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == 'cuda'

def supports_host_descriptor():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9

def is_blackwell():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 10

def is_hopper():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 9

@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, desc_k, desc_v, offset_y, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len, dtype: tl.constexpr, start_m, qk_scale, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr, N_CTX: tl.constexpr, warp_specialize: tl.constexpr, IS_HOPPER: tl.constexpr):
    lo, hi = (0, N_CTX)
    offsetk_y = offset_y + lo
    if dtype == tl.float8e5:
        offsetv_y = offset_y * HEAD_DIM + lo
    else:
        offsetv_y = offset_y + lo
    for start_n in tl.range(lo, tl.minimum(hi, __km_scalar_params_mask_global_tokens + 1 - 1), BLOCK_N, warp_specialize=warp_specialize):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = desc_k.load([offsetk_y, 0]).T
        qk = tl.dot(q, k)
        qk = _kernmorph_delta_0(qk, offs_m[:, None], start_n + offs_n[None, :], __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len)
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        if not IS_HOPPER and warp_specialize and (BLOCK_M == 128) and (HEAD_DIM == 128):
            BM: tl.constexpr = acc.shape[0]
            BN: tl.constexpr = acc.shape[1]
            acc0, acc1 = acc.reshape([BM, 2, BN // 2]).permute(0, 2, 1).split()
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc = tl.join(acc0, acc1).permute(0, 2, 1).reshape([BM, BN])
        else:
            acc = acc * alpha[:, None]
        if dtype == tl.float8e5:
            v = desc_v.load([0, offsetv_y]).T
        else:
            v = desc_v.load([offsetv_y, 0])
        p = p.to(dtype)
        acc = tl.dot(p, v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        offsetk_y += BLOCK_N
        offsetv_y += BLOCK_N
    lo, hi = (tl.maximum(tl.maximum(lo, start_m * BLOCK_M + 0 - __km_scalar_params_mask_window_size - BLOCK_N + 2), (tl.minimum(hi, __km_scalar_params_mask_global_tokens + 1 - 1) + (BLOCK_N - 1)) // BLOCK_N * BLOCK_N), N_CTX)
    offsetk_y = offset_y + lo
    if dtype == tl.float8e5:
        offsetv_y = offset_y * HEAD_DIM + lo
    else:
        offsetv_y = offset_y + lo
    for start_n in tl.range(lo, tl.minimum(hi, start_m * BLOCK_M + BLOCK_M), BLOCK_N, warp_specialize=warp_specialize):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = desc_k.load([offsetk_y, 0]).T
        qk = tl.dot(q, k)
        qk = _kernmorph_delta_0(qk, offs_m[:, None], start_n + offs_n[None, :], __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len)
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        if not IS_HOPPER and warp_specialize and (BLOCK_M == 128) and (HEAD_DIM == 128):
            BM: tl.constexpr = acc.shape[0]
            BN: tl.constexpr = acc.shape[1]
            acc0, acc1 = acc.reshape([BM, 2, BN // 2]).permute(0, 2, 1).split()
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc = tl.join(acc0, acc1).permute(0, 2, 1).reshape([BM, BN])
        else:
            acc = acc * alpha[:, None]
        if dtype == tl.float8e5:
            v = desc_v.load([0, offsetv_y]).T
        else:
            v = desc_v.load([offsetv_y, 0])
        p = p.to(dtype)
        acc = tl.dot(p, v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        offsetk_y += BLOCK_N
        offsetv_y += BLOCK_N
    return (acc, l_i, m_i)

def _host_descriptor_pre_hook(nargs):
    BLOCK_M = nargs['BLOCK_M']
    BLOCK_N = nargs['BLOCK_N']
    HEAD_DIM = nargs['HEAD_DIM']
    if not isinstance(nargs['desc_q'], TensorDescriptor):
        return
    nargs['desc_q'].block_shape = [BLOCK_M, HEAD_DIM]
    if nargs['FP8_OUTPUT']:
        nargs['desc_v'].block_shape = [HEAD_DIM, BLOCK_N]
    else:
        nargs['desc_v'].block_shape = [BLOCK_N, HEAD_DIM]
    nargs['desc_k'].block_shape = [BLOCK_N, HEAD_DIM]
    nargs['desc_o'].block_shape = [BLOCK_M, HEAD_DIM]
if is_hip():
    NUM_STAGES_OPTIONS = [1]
elif supports_host_descriptor():
    NUM_STAGES_OPTIONS = [2, 3, 4]
else:
    NUM_STAGES_OPTIONS = [2, 3, 4]
configs = [triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN}, num_stages=s, num_warps=w, pre_hook=_host_descriptor_pre_hook) for BM in [64, 128] for BN in [32, 64, 128] for s in NUM_STAGES_OPTIONS for w in [4, 8]]
if 'PYTEST_VERSION' in os.environ:
    configs = [triton.Config(dict(BLOCK_M=128, BLOCK_N=64), num_stages=2, num_warps=4, pre_hook=_host_descriptor_pre_hook)]

def keep(conf):
    BLOCK_M = conf.kwargs['BLOCK_M']
    BLOCK_N = conf.kwargs['BLOCK_N']
    return not (is_cuda() and torch.cuda.get_device_capability()[0] == 9 and (BLOCK_M * BLOCK_N < 128 * 128) and (conf.num_warps == 8))

def prune_invalid_configs(configs, named_args, **kwargs):
    N_CTX = kwargs['N_CTX']
    return [conf for conf in configs if conf.kwargs.get('BLOCK_M', 0) <= N_CTX]

@triton.jit
def _maybe_make_tensor_desc(desc_or_ptr, shape, strides, block_shape):
    if isinstance(desc_or_ptr, tl.tensor_descriptor):
        return desc_or_ptr
    else:
        return tl.make_tensor_descriptor(desc_or_ptr, shape, strides, block_shape)

@triton.autotune(configs=list(filter(keep, configs)), key=['N_CTX', 'HEAD_DIM', 'FP8_OUTPUT', 'warp_specialize'], prune_configs_by={'early_config_prune': prune_invalid_configs})
@triton.jit
def _attn_fwd(sm_scale, M, Z, Q_H, KV_H, desc_q, desc_k, desc_v, desc_o, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len, N_CTX, GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FP8_OUTPUT: tl.constexpr, warp_specialize: tl.constexpr, IS_HOPPER: tl.constexpr):
    dtype = tl.float8e5 if FP8_OUTPUT else tl.float16
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // Q_H
    off_h = off_hz % Q_H
    off_kv_h = off_h // GROUP_SIZE
    qo_y_dim = Z * Q_H * N_CTX
    kv_y_dim = Z * KV_H * N_CTX
    desc_q = _maybe_make_tensor_desc(desc_q, shape=[qo_y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BLOCK_M, HEAD_DIM])
    if FP8_OUTPUT:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[HEAD_DIM, kv_y_dim], strides=[N_CTX, 1], block_shape=[HEAD_DIM, BLOCK_N])
    else:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[kv_y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BLOCK_N, HEAD_DIM])
    desc_k = _maybe_make_tensor_desc(desc_k, shape=[kv_y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BLOCK_N, HEAD_DIM])
    desc_o = _maybe_make_tensor_desc(desc_o, shape=[qo_y_dim, HEAD_DIM], strides=[HEAD_DIM, 1], block_shape=[BLOCK_M, HEAD_DIM])
    offset_y = off_z * (N_CTX * KV_H) + off_kv_h * N_CTX
    qo_offset_y = off_z * (N_CTX * Q_H) + off_h * N_CTX + start_m * BLOCK_M
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1e+20
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale
    qk_scale *= 1.44269504
    q = desc_q.load([qo_offset_y, 0])
    acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, desc_k, desc_v, offset_y, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, __km_scalar_seq_len, dtype, start_m, qk_scale, BLOCK_M, HEAD_DIM, BLOCK_N, offs_m, offs_n, N_CTX, warp_specialize, IS_HOPPER)
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * N_CTX + offs_m
    tl.store(m_ptrs, m_i)
    desc_o.store([qo_offset_y, 0], acc.to(dtype))

@triton.jit
def _attn_bwd_preprocess(O, DO, Delta, Z, H, N_CTX, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    off_n = tl.arange(0, HEAD_DIM)
    o = tl.load(O + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :])
    do = tl.load(DO + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :]).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_hz * N_CTX + off_m, delta)

@triton.jit
def _attn_bwd_dkdv(dk, dv, Q, k, v, sm_scale, DO, M, D, stride_tok, stride_d, H, N_CTX, BLOCK_M1: tl.constexpr, BLOCK_N1: tl.constexpr, HEAD_DIM: tl.constexpr, start_n, start_m, num_steps):
    offs_m = start_m + tl.arange(0, BLOCK_M1)
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    offs_k = tl.arange(0, HEAD_DIM)
    qT_ptrs = Q + offs_m[None, :] * stride_tok + offs_k[:, None] * stride_d
    do_ptrs = DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    curr_m = start_m
    step_m = BLOCK_M1
    for blk_idx in range(num_steps):
        qT = tl.load(qT_ptrs)
        offs_m = curr_m + tl.arange(0, BLOCK_M1)
        m = tl.load(M + offs_m)
        qkT = tl.dot(k, qT)
        pT = tl.math.exp2(qkT - m[None, :])
        do = tl.load(do_ptrs)
        ppT = pT
        ppT = ppT.to(tl.float16)
        dv += tl.dot(ppT, do)
        Di = tl.load(D + offs_m)
        dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
        dsT = pT * (dpT - Di[None, :])
        dsT = dsT.to(tl.float16)
        dk += tl.dot(dsT, tl.trans(qT))
        curr_m += step_m
        qT_ptrs += step_m * stride_tok
        do_ptrs += step_m * stride_tok
    return (dk, dv)

@triton.jit
def _attn_bwd_dq(dq, q, K, V, do, m, D, stride_tok, stride_d, H, N_CTX, BLOCK_M2: tl.constexpr, BLOCK_N2: tl.constexpr, HEAD_DIM: tl.constexpr, start_m, start_n, num_steps):
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    offs_n = start_n + tl.arange(0, BLOCK_N2)
    offs_k = tl.arange(0, HEAD_DIM)
    kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    Di = tl.load(D + offs_m)
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    curr_n = start_n
    step_n = BLOCK_N2
    for blk_idx in range(num_steps):
        kT = tl.load(kT_ptrs)
        vT = tl.load(vT_ptrs)
        qk = tl.dot(q, kT)
        p = tl.math.exp2(qk - m)
        dp = tl.dot(do, vT).to(tl.float32)
        ds = p * (dp - Di[:, None])
        ds = ds.to(tl.float16)
        dq += tl.dot(ds, tl.trans(kT))
        curr_n += step_n
        kT_ptrs += step_n * stride_tok
        vT_ptrs += step_n * stride_tok
    return dq

@triton.jit
def _attn_bwd(Q, K, V, sm_scale, DO, DQ, DK, DV, M, D, stride_z, stride_h, stride_tok, stride_d, H, N_CTX, BLOCK_M1: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_M2: tl.constexpr, BLOCK_N2: tl.constexpr, HEAD_DIM: tl.constexpr):
    LN2: tl.constexpr = 0.6931471824645996
    bhid = tl.program_id(2)
    off_chz = (bhid * N_CTX).to(tl.int64)
    adj = (stride_h * (bhid % H) + stride_z * (bhid // H)).to(tl.int64)
    pid = tl.program_id(0)
    Q += adj
    K += adj
    V += adj
    DO += adj
    DQ += adj
    DK += adj
    DV += adj
    M += off_chz
    D += off_chz
    offs_k = tl.arange(0, HEAD_DIM)
    start_n = pid * BLOCK_N1
    start_m = 0
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
    k = tl.load(K + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
    v = tl.load(V + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
    num_steps = (N_CTX - start_m) // BLOCK_M1
    dk, dv = _attn_bwd_dkdv(dk, dv, Q, k, v, sm_scale, DO, M, D, stride_tok, stride_d, H, N_CTX, BLOCK_M1, BLOCK_N1, HEAD_DIM, start_n, start_m, num_steps)
    dv_ptrs = DV + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dv_ptrs, dv)
    dk *= sm_scale
    dk_ptrs = DK + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dk_ptrs, dk)
    start_m = pid * BLOCK_M2
    start_n = 0
    num_steps = N_CTX // BLOCK_N2
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    q = tl.load(Q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
    dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
    do = tl.load(DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
    m = tl.load(M + offs_m)
    m = m[:, None]
    dq = _attn_bwd_dq(dq, q, K, V, do, m, D, stride_tok, stride_d, H, N_CTX, BLOCK_M2, BLOCK_N2, HEAD_DIM, start_m, start_n, num_steps)
    dq_ptrs = DQ + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    dq *= LN2
    tl.store(dq_ptrs, dq)

class _attention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, sm_scale, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, warp_specialize=True):
        HEAD_DIM_Q, HEAD_DIM_K = (q.shape[-1], k.shape[-1])
        HEAD_DIM_V = v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
        assert HEAD_DIM_K in {16, 32, 64, 128, 256}
        assert q.shape[0] == k.shape[0] and k.shape[0] == v.shape[0]
        assert q.shape[2] == k.shape[2] and k.shape[2] == v.shape[2]
        assert k.shape[1] == v.shape[1]
        assert q.shape[1] % k.shape[1] == 0
        kv_group_size = q.shape[1] // k.shape[1]
        o = torch.empty_like(q)
        extra_kern_args = {}
        if is_hip():
            waves_per_eu = 3 if HEAD_DIM_K <= 64 else 2
            extra_kern_args = {'waves_per_eu': waves_per_eu, 'allow_flush_denorm': True}
        M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        if supports_host_descriptor() and (not (is_hopper() and warp_specialize)):
            qo_y_dim = q.shape[0] * q.shape[1] * q.shape[2]
            kv_y_dim = k.shape[0] * k.shape[1] * k.shape[2]
            dummy_block = [1, 1]
            desc_q = TensorDescriptor(q, shape=[qo_y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            if q.dtype == torch.float8_e5m2:
                desc_v = TensorDescriptor(v, shape=[HEAD_DIM_K, kv_y_dim], strides=[q.shape[2], 1], block_shape=dummy_block)
            else:
                desc_v = TensorDescriptor(v, shape=[kv_y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            desc_k = TensorDescriptor(k, shape=[kv_y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            desc_o = TensorDescriptor(o, shape=[qo_y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
        else:
            desc_q = q
            desc_v = v
            desc_k = k
            desc_o = o

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device='cuda')
        triton.set_allocator(alloc_fn)

        def grid(META):
            return (triton.cdiv(q.shape[2], META['BLOCK_M']), q.shape[0] * q.shape[1], 1)
        ctx.grid = grid
        if is_blackwell() and warp_specialize:
            if HEAD_DIM_K == 128 and q.dtype == torch.float16:
                extra_kern_args['maxnreg'] = 168
            else:
                extra_kern_args['maxnreg'] = 80
        _attn_fwd[grid](sm_scale, M, q.shape[0], q.shape[1], k.shape[1], desc_q, desc_k, desc_v, desc_o, __km_scalar_params_mask_global_tokens, __km_scalar_params_mask_window_size, int(q.shape[2]), N_CTX=q.shape[2], GROUP_SIZE=kv_group_size, HEAD_DIM=HEAD_DIM_K, FP8_OUTPUT=q.dtype == torch.float8_e5m2, warp_specialize=warp_specialize, IS_HOPPER=is_hopper(), **extra_kern_args)
        ctx.save_for_backward(q, k, v, o, M)
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = HEAD_DIM_K
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        assert do.is_contiguous()
        assert q.stride() == k.stride() == v.stride() == o.stride() == do.stride()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        PRE_BLOCK = 128
        NUM_WARPS, NUM_STAGES = (4, 5)
        BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = (32, 128, 128, 32)
        RCP_LN2 = 1.4426950408889634
        arg_k = k
        arg_k = arg_k * (ctx.sm_scale * RCP_LN2)
        PRE_BLOCK = 128
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](o, do, delta, BATCH, N_HEAD, N_CTX, BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM)
        grid = (N_CTX // BLOCK_N1, 1, BATCH * N_HEAD)
        _attn_bwd[grid](q, arg_k, v, ctx.sm_scale, do, dq, dk, dv, M, delta, q.stride(0), q.stride(1), q.stride(2), q.stride(3), N_HEAD, N_CTX, BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1, BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2, HEAD_DIM=ctx.HEAD_DIM, num_warps=NUM_WARPS, num_stages=NUM_STAGES)
        return (dq, dk, dv, None, None)
attention = _attention.apply
TORCH_HAS_FP8 = hasattr(torch, 'float8_e5m2')

@pytest.mark.parametrize('Z', [1, 4])
@pytest.mark.parametrize('H', [2, 48])
@pytest.mark.parametrize('N_CTX', [128, 1024, (2 if is_hip() else 4) * 1024])
@pytest.mark.parametrize('HEAD_DIM', [64, 128])
@pytest.mark.parametrize('warp_specialize', [False, True] if is_blackwell() else [False])
@pytest.mark.parametrize('mode', ['fwd', 'bwd'])
@pytest.mark.parametrize('provider', ['triton-fp16'] + (['triton-fp8'] if TORCH_HAS_FP8 else []))
def test_op(Z, H, N_CTX, HEAD_DIM, warp_specialize, mode, provider, dtype=torch.float16):
    if mode == 'fwd' and 'fp16' in provider:
        pytest.skip('Avoid running the forward computation twice.')
    if mode == 'bwd' and 'fp8' in provider:
        pytest.skip('Backward pass with FP8 is not supported.')
    torch.manual_seed(20)
    q = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_()
    k = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_()
    v = torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=dtype, device=DEVICE).normal_(mean=0.0, std=0.5).requires_grad_()
    sm_scale = 0.5
    ref_dtype = dtype
    if mode == 'fwd' and 'fp8' in provider:
        ref_dtype = torch.float32
    q = q.to(ref_dtype)
    k = k.to(ref_dtype)
    v = v.to(ref_dtype)
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    p = torch.softmax(p.float(), dim=-1)
    p = p.to(ref_dtype)
    ref_out = torch.matmul(p, v).half()
    if mode == 'bwd':
        dout = torch.randn_like(q)
        ref_out.backward(dout)
        ref_dv, v.grad = (v.grad.clone(), None)
        ref_dk, k.grad = (k.grad.clone(), None)
        ref_dq, q.grad = (q.grad.clone(), None)
    if mode == 'fwd' and 'fp8' in provider:
        q = q.to(torch.float8_e5m2)
        k = k.to(torch.float8_e5m2)
        v = v.permute(0, 1, 3, 2).contiguous()
        v = v.permute(0, 1, 3, 2)
        v = v.to(torch.float8_e5m2)
    tri_out = attention(q, k, v, sm_scale, warp_specialize).half()
    if mode == 'fwd':
        atol = 3 if 'fp8' in provider else 0.01
        torch.testing.assert_close(tri_out, ref_out, atol=atol, rtol=0)
        return
    tri_out.backward(dout)
    tri_dv, v.grad = (v.grad.clone(), None)
    tri_dk, k.grad = (k.grad.clone(), None)
    tri_dq, q.grad = (q.grad.clone(), None)
    torch.testing.assert_close(tri_out, ref_out, atol=0.01, rtol=0)
    rtol = 0.0
    if torch.version.hip is not None and triton.runtime.driver.active.get_current_target().arch == 'gfx90a':
        rtol = 0.01
    torch.testing.assert_close(tri_dv, ref_dv, atol=0.01, rtol=rtol)
    torch.testing.assert_close(tri_dk, ref_dk, atol=0.01, rtol=rtol)
    torch.testing.assert_close(tri_dq, ref_dq, atol=0.01, rtol=rtol)
try:
    from flash_attn.flash_attn_interface import flash_attn_qkvpacked_func as flash_attn_func
    HAS_FLASH = True
except BaseException:
    HAS_FLASH = False
TORCH_HAS_FP8 = hasattr(torch, 'float8_e5m2')
BATCH, N_HEADS = (4, 32)
configs = []
for HEAD_DIM in [64, 128]:
    for mode in ['fwd', 'bwd']:
        enable_ws = mode == 'fwd' and (is_blackwell() or is_hopper())
        for warp_specialize in [False, True] if enable_ws else [False]:
            configs.append(triton.testing.Benchmark(x_names=['N_CTX'], x_vals=[2 ** i for i in range(10, 15)], line_arg='provider', line_vals=['triton-fp16'] + (['triton-fp8'] if TORCH_HAS_FP8 else []) + (['flash'] if HAS_FLASH else []), line_names=['Triton [FP16]'] + (['Triton [FP8]'] if TORCH_HAS_FP8 else []) + (['Flash-2'] if HAS_FLASH else []), styles=[('red', '-'), ('blue', '-'), ('green', '-')], ylabel='TFLOPS', plot_name=f'fused-attention-batch{BATCH}-head{N_HEADS}-d{HEAD_DIM}-{mode}-warp_specialize={warp_specialize}', args={'H': N_HEADS, 'BATCH': BATCH, 'HEAD_DIM': HEAD_DIM, 'mode': mode, 'warp_specialize': warp_specialize}))

@triton.testing.perf_report(configs)
def bench_flash_attention(BATCH, H, N_CTX, HEAD_DIM, warp_specialize, mode, provider, device=DEVICE):
    assert mode in ['fwd', 'bwd']
    dtype = torch.float16
    if 'triton' in provider:
        q = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.randn((BATCH, H, N_CTX, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        if mode == 'fwd' and 'fp8' in provider:
            q = q.to(torch.float8_e5m2)
            k = k.to(torch.float8_e5m2)
            v = v.permute(0, 1, 3, 2).contiguous()
            v = v.permute(0, 1, 3, 2)
            v = v.to(torch.float8_e5m2)
        sm_scale = 1.3
        fn = lambda: attention(q, k, v, sm_scale, warp_specialize)
        if mode == 'bwd':
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)
    if provider == 'flash':
        qkv = torch.randn((BATCH, N_CTX, 3, H, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        fn = lambda: flash_attn_func(qkv)
        if mode == 'bwd':
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)
    flops_per_matmul = 2.0 * BATCH * H * N_CTX * N_CTX * HEAD_DIM
    total_flops = 2 * flops_per_matmul
    if mode == 'bwd':
        total_flops *= 2.5
    return total_flops * 1e-12 / (ms * 0.001)
if __name__ == '__main__':
    bench_flash_attention.run(save_path='.', print_data=True)

def generated_kernel(q, k, v, params):
    __kernmorph_output_dtype = getattr(q, 'dtype', None)
    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()
    if q.dtype != torch.float16:
        q = q.to(torch.float16)
        k = k.to(torch.float16)
        v = v.to(torch.float16)
    batch, heads, seq_len, head_dim = (int(dim) for dim in q.shape)
    sm_scale = 1.0 / head_dim ** 0.5
    __kernmorph_result = attention(q, k, v, sm_scale, params['mask']['global_tokens'], params['mask']['window_size'], False)
    if __kernmorph_output_dtype is not None and hasattr(__kernmorph_result, 'dtype') and (__kernmorph_result.dtype != __kernmorph_output_dtype):
        __kernmorph_result = __kernmorph_result.to(__kernmorph_output_dtype)
    return __kernmorph_result
