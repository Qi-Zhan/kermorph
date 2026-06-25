import math

import torch
import triton
import triton.language as tl


def _expand_kv(k, v, q_heads: int):
    if k.shape[1] == q_heads:
        return k, v
    if q_heads % k.shape[1] != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={k.shape[1]}")
    repeats = q_heads // k.shape[1]
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _triton_dtype(dtype):
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float32:
        return tl.float32
    raise TypeError(f"unsupported dtype: {dtype}")


def _causal_mask(nq: int, nk: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    return k_idx <= q_idx


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=4, num_stages=2)
        for bm in [16, 32, 64, 128]
        for bn in [16, 32, 64, 128]
    ],
    key=["N_CTX", "HEAD_DIM"],
)
@triton.jit
def _causal_sigmoid_attn(
    Q,
    K,
    V,
    O,
    sm_scale,
    Z,
    H,
    N_CTX,
    HEAD_DIM,
    stride_z,
    stride_h,
    stride_n,
    stride_d,
    OUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_z = pid_bh // H
    off_h = pid_bh % H
    base = off_z * stride_z + off_h * stride_h

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    q_mask = offs_m[:, None] < N_CTX
    q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n[:, None] < N_CTX

        k_ptrs = K + base + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d
        v_ptrs = V + base + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d

        k = tl.load(k_ptrs, mask=n_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=n_mask, other=0.0).to(tl.float32)

        qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * sm_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        mask = q_mask & (offs_n[None, :] < N_CTX) & causal
        p = tl.sigmoid(qk) * mask.to(tl.float32)

        acc += tl.sum(p[:, :, None] * v[None, :, :], axis=1)

    acc = acc / N_CTX

    o_ptrs = O + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    tl.store(o_ptrs, acc.to(OUT_DTYPE), mask=q_mask)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs
    del params

    k, v = _expand_kv(k, v, q.shape[1])

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    sm_scale = 1.0 / math.sqrt(q.shape[-1])
    out = torch.empty_like(q)

    grid = (triton.cdiv(q.shape[2], 16), q.shape[0] * q.shape[1], 1)

    _causal_sigmoid_attn[grid](
        q,
        k,
        v,
        out,
        sm_scale,
        q.shape[0],
        q.shape[1],
        q.shape[2],
        q.shape[3],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        OUT_DTYPE=_triton_dtype(q.dtype),
    )
    return out


attention = generated_kernel


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
