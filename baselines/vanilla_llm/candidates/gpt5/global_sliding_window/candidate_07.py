import math
import torch
import triton
import triton.language as tl


@triton.jit
def _global_sliding_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    batch_id,
    q_head_id,
    kv_head_id,
    offs_m,
    offs_d,
    qk_scale,
    window_size: tl.constexpr,
    global_tokens: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vd: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_n_base = tl.arange(0, BLOCK_N)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K
            + batch_id * stride_kb
            + kv_head_id * stride_kh
            + offs_n[None, :] * stride_kt
            + offs_d[:, None] * stride_kd,
            mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k)

        valid_q = offs_m < N_CTX
        valid_k = offs_n < N_CTX

        local_mask = (offs_n[None, :] <= offs_m[:, None]) & ((offs_m[:, None] - offs_n[None, :]) < window_size)
        global_mask = offs_n[None, :] < global_tokens
        attn_mask = valid_q[:, None] & valid_k[None, :] & (local_mask | global_mask)

        qk = qk * qk_scale
        qk = tl.where(attn_mask, qk, -float("inf"))

        m_ij_raw = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij = tl.where(valid_q, m_ij_raw, 0.0)

        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(valid_q, alpha, 0.0)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + batch_id * stride_vb
            + kv_head_id * stride_vh
            + offs_n[:, None] * stride_vt
            + offs_d[None, :] * stride_vd,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _global_sliding_attn_fwd(
    Q,
    K,
    V,
    O,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qt: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_od: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_id = off_bh // H_Q
    q_head_id = off_bh - batch_id * H_Q
    kv_head_id = q_head_id // KV_GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + batch_id * stride_qb
        + q_head_id * stride_qh
        + offs_m[:, None] * stride_qt
        + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _global_sliding_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        batch_id,
        q_head_id,
        kv_head_id,
        offs_m,
        offs_d,
        qk_scale,
        WINDOW_SIZE,
        GLOBAL_TOKENS,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
    )

    out = acc / l_i[:, None]

    tl.store(
        O
        + batch_id * stride_ob
        + q_head_id * stride_oh
        + offs_m[:, None] * stride_ot
        + offs_d[None, :] * stride_od,
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    mask_cfg = params["mask"]
    window_size = int(mask_cfg["window_size"])
    global_tokens = int(mask_cfg["global_tokens"])

    output = torch.empty_like(q)

    block_m = 16
    if seq_len >= 128:
        block_m = 32

    block_n = 32
    if seq_len >= 512:
        block_n = 64

    block_m = min(block_m, _next_power_of_2(max(1, seq_len)))
    block_n = min(block_n, _next_power_of_2(max(1, seq_len)))

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _global_sliding_attn_fwd[grid](
        q,
        k,
        v,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        KV_GROUP_SIZE=q_heads // kv_heads,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
