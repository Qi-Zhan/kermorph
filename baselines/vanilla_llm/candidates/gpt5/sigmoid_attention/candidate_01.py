import math
from typing import Any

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


def _causal_mask(nq: int, nk: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    return k_idx <= q_idx


@triton.jit
def _fwd_causal_sigmoid(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    Z,
    H,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    stride_z,
    stride_h,
    stride_n,
    stride_d,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_z = pid_bh // H
    off_h = pid_bh % H
    base = off_z * stride_z + off_h * stride_h

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    q_mask = offs_m[:, None] < N_CTX
    q_ptrs = q_ptr + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d

    if USE_DOT:
        q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        cols = start_n + offs_n
        k_mask = cols[:, None] < N_CTX
        valid = q_mask & (cols[None, :] < N_CTX) & (cols[None, :] <= offs_m[:, None])

        k_ptrs = k_ptr + base + cols[:, None] * stride_n + offs_d[None, :] * stride_d
        v_ptrs = v_ptr + base + cols[:, None] * stride_n + offs_d[None, :] * stride_d

        if USE_DOT:
            k = tl.load(k_ptrs, mask=k_mask, other=0.0)
            qk = tl.dot(q, tl.trans(k))
            weights = tl.sigmoid(qk * sm_scale)
            weights = tl.where(valid, weights, 0.0)
            weights = weights.to(k.dtype)
            v = tl.load(v_ptrs, mask=k_mask, other=0.0)
            acc += tl.dot(weights, v)
        else:
            k = tl.load(k_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
            weights = tl.sigmoid(qk * sm_scale)
            weights = tl.where(valid, weights, 0.0)
            acc += tl.sum(weights[:, :, None] * v[None, :, :], axis=1)

    acc = acc / N_CTX
    o_ptrs = o_ptr + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    tl.store(o_ptrs, acc.to(tl.load(q_ptrs, mask=q_mask, other=0.0).dtype), mask=q_mask)


def generated_kernel(*task_inputs):
    if len(task_inputs) < 3:
        raise ValueError("expected at least (q, k, v)")

    q, k, v = task_inputs[:3]
    params = task_inputs[3] if len(task_inputs) > 3 else {}

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    k, v = _expand_kv(k, v, q.shape[1])

    if not q.is_cuda:
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
        mask = _causal_mask(scores.shape[-2], scores.shape[-1], q.device)
        weights = torch.sigmoid(scores).masked_fill(~mask, 0.0) / scores.shape[-1]
        return torch.matmul(weights, v.float()).to(dtype=q.dtype)

    Z, H, N_CTX, HEAD_DIM = q.shape
    o = torch.empty_like(q)

    q_dtype = q.dtype
    use_dot = q_dtype in (torch.float16, torch.bfloat16)

    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    grid = (triton.cdiv(N_CTX, 64), Z * H, 1)

    _fwd_causal_sigmoid[grid](
        q,
        k,
        v,
        o,
        Z,
        H,
        N_CTX,
        HEAD_DIM=HEAD_DIM,
        stride_z=q.stride(0),
        stride_h=q.stride(1),
        stride_n=q.stride(2),
        stride_d=q.stride(3),
        sm_scale=sm_scale,
        BLOCK_M=64,
        BLOCK_N=64,
        USE_DOT=use_dot,
        num_warps=4,
    )
    return o
