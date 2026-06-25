import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_causal_relpos(
    acc, l_i, m_i, q,
    K, V,
    batch_id: tl.constexpr, q_head_id: tl.constexpr, kv_head_id: tl.constexpr,
    q_start,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    qk_scale_log2,
    rel_slope_log2,
    DTYPE_CODE: tl.constexpr,
):
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K
            + batch_id * k_stride_b
            + kv_head_id * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k))
        qk = qk * qk_scale_log2

        # Target semantic change:
        #   1. add relative position bias slope * (q_idx - k_idx)
        #   2. apply causal mask k_idx <= q_idx
        #
        # For causal attention, signed_distance and absolute_distance are identical
        # on all unmasked entries because q_idx - k_idx >= 0.
        rel_bias = (offs_m[:, None] - offs_n[None, :]) * rel_slope_log2
        qk = qk + rel_bias

        causal_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & (offs_n[None, :] <= offs_m[:, None])
        qk = tl.where(causal_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            V
            + batch_id * v_stride_b
            + kv_head_id * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = acc * alpha[:, None]
        if DTYPE_CODE == 1:
            p_dot = p.to(tl.float32)
        elif DTYPE_CODE == 2:
            p_dot = p.to(tl.bfloat16)
        else:
            p_dot = p.to(tl.float16)
        acc = tl.dot(p_dot, v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_relpos_kernel(
    Q, K, V, O,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    qk_scale_log2,
    rel_slope_log2,
    DTYPE_CODE: tl.constexpr,
):
    start_m_block = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_id: tl.constexpr = off_bh // Q_HEADS
    q_head_id: tl.constexpr = off_bh - batch_id * Q_HEADS
    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id: tl.constexpr = q_head_id // REPEATS

    q_start = start_m_block * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q
        + batch_id * q_stride_b
        + q_head_id * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_causal_relpos(
        acc, l_i, m_i, q,
        K, V,
        batch_id, q_head_id, kv_head_id,
        q_start,
        q_stride_b, q_stride_h, q_stride_n, q_stride_d,
        k_stride_b, k_stride_h, k_stride_n, k_stride_d,
        v_stride_b, v_stride_h, v_stride_n, v_stride_d,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
        qk_scale_log2,
        rel_slope_log2,
        DTYPE_CODE,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O
        + batch_id * o_stride_b
        + q_head_id * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q_heads := int(q.shape[1]):
        pass
    kv_heads = int(k.shape[1])
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    mode = rel["mode"]
    if mode not in ("signed_distance", "absolute_distance"):
        raise KeyError(f"unsupported relative position mode {mode!r}")

    batch = int(q.shape[0])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    out = torch.empty_like(q)

    block_m = 16 if seq_len <= 1024 else 32
    block_m = min(block_m, _next_power_of_2(seq_len))
    block_n = 32 if head_dim <= 64 else 64
    block_d = _next_power_of_2(head_dim)

    if q.dtype is torch.float32:
        dtype_code = 1
    elif q.dtype is torch.bfloat16:
        dtype_code = 2
    else:
        dtype_code = 0

    scale = 1.0 / math.sqrt(head_dim)
    log2e = 1.4426950408889634
    qk_scale_log2 = scale * log2e
    rel_slope_log2 = float(rel["slope"]) * log2e

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _attn_fwd_causal_relpos_kernel[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        qk_scale_log2=qk_scale_log2,
        rel_slope_log2=rel_slope_log2,
        DTYPE_CODE=dtype_code,
        num_warps=4,
        num_stages=3,
    )
    return out
