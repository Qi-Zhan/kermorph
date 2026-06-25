import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    batch_id,
    q_head_id,
    kv_head_id,
    slope,
    qk_scale,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,
    Q_STRIDE_B: tl.constexpr,
    Q_STRIDE_H: tl.constexpr,
    Q_STRIDE_T: tl.constexpr,
    Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr,
    K_STRIDE_H: tl.constexpr,
    K_STRIDE_T: tl.constexpr,
    K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr,
    V_STRIDE_H: tl.constexpr,
    V_STRIDE_T: tl.constexpr,
    V_STRIDE_D: tl.constexpr,
    start_m: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    k_base = K + batch_id * K_STRIDE_B + kv_head_id * K_STRIDE_H
    v_base = V + batch_id * V_STRIDE_B + kv_head_id * V_STRIDE_H

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            k_base + offs_n[None, :] * K_STRIDE_T + offs_d[:, None] * K_STRIDE_D,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k) * qk_scale

        rel = offs_m[:, None] - offs_n[None, :]
        if MODE == 0:
            bias = slope * rel
        else:
            abs_rel = tl.abs(rel)
            bias = slope * abs_rel
        qk += bias

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        key_mask = offs_n[None, :] < N_CTX
        qk = tl.where(causal_mask & key_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask & key_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * V_STRIDE_T + offs_d[None, :] * V_STRIDE_D,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    O,
    slope,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,
    Q_STRIDE_B: tl.constexpr,
    Q_STRIDE_H: tl.constexpr,
    Q_STRIDE_T: tl.constexpr,
    Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr,
    K_STRIDE_H: tl.constexpr,
    K_STRIDE_T: tl.constexpr,
    K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr,
    V_STRIDE_H: tl.constexpr,
    V_STRIDE_T: tl.constexpr,
    V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr,
    O_STRIDE_H: tl.constexpr,
    O_STRIDE_T: tl.constexpr,
    O_STRIDE_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    batch_id = off_bh // Q_HEADS
    q_head_id = off_bh - batch_id * Q_HEADS

    heads_per_kv: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // heads_per_kv

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q + batch_id * Q_STRIDE_B + q_head_id * Q_STRIDE_H
    q = tl.load(
        q_base + offs_m[:, None] * Q_STRIDE_T + offs_d[None, :] * Q_STRIDE_D,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        batch_id,
        q_head_id,
        kv_head_id,
        slope,
        qk_scale,
        N_CTX,
        Q_HEADS,
        KV_HEADS,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        MODE,
        Q_STRIDE_B,
        Q_STRIDE_H,
        Q_STRIDE_T,
        Q_STRIDE_D,
        K_STRIDE_B,
        K_STRIDE_H,
        K_STRIDE_T,
        K_STRIDE_D,
        V_STRIDE_B,
        V_STRIDE_H,
        V_STRIDE_T,
        V_STRIDE_D,
        start_m,
    )

    acc = acc / l_i[:, None]

    o_base = O + batch_id * O_STRIDE_B + q_head_id * O_STRIDE_H
    tl.store(
        o_base + offs_m[:, None] * O_STRIDE_T + offs_d[None, :] * O_STRIDE_D,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _pick_block_sizes(seq_len: int, head_dim: int):
    if head_dim <= 32:
        block_m = 16
        block_n = 32
    elif head_dim <= 64:
        block_m = 16
        block_n = 32
    else:
        block_m = 16
        block_n = 16
    block_m = min(block_m, triton.next_power_of_2(seq_len))
    block_n = min(block_n, triton.next_power_of_2(seq_len))
    return int(block_m), int(block_n)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    slope = float(rel["slope"])
    mode = rel["mode"]
    if mode == "signed_distance":
        mode_id = 0
    elif mode == "absolute_distance":
        mode_id = 1
    else:
        raise KeyError(f"unsupported relative position mode {mode!r}")

    out = torch.empty_like(q)

    block_m, block_n = _pick_block_sizes(seq_len, head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd[grid](
        q,
        k,
        v,
        out,
        slope,
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        MODE=mode_id,
        Q_STRIDE_B=q.stride(0),
        Q_STRIDE_H=q.stride(1),
        Q_STRIDE_T=q.stride(2),
        Q_STRIDE_D=q.stride(3),
        K_STRIDE_B=k.stride(0),
        K_STRIDE_H=k.stride(1),
        K_STRIDE_T=k.stride(2),
        K_STRIDE_D=k.stride(3),
        V_STRIDE_B=v.stride(0),
        V_STRIDE_H=v.stride(1),
        V_STRIDE_T=v.stride(2),
        V_STRIDE_D=v.stride(3),
        O_STRIDE_B=out.stride(0),
        O_STRIDE_H=out.stride(1),
        O_STRIDE_T=out.stride(2),
        O_STRIDE_D=out.stride(3),
        num_warps=4,
        num_stages=3,
    )
    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
