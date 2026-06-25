import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    base_kv: tl.constexpr,
    stride_k_tok: tl.constexpr,
    stride_k_d: tl.constexpr,
    stride_v_tok: tl.constexpr,
    stride_v_d: tl.constexpr,
    offs_m,
    offs_d: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    qk_scale: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
):
    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + base_kv + offs_n[None, :] * stride_k_tok + offs_d[:, None] * stride_k_d,
            mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            V + base_kv + offs_n[:, None] * stride_v_tok + offs_d[None, :] * stride_v_d,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        causal_window_mask = (
            (offs_n[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            & (offs_n[None, :] < N_CTX)
            & (offs_m[:, None] < N_CTX)
        )
        qk = tl.where(causal_window_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_window_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float32), v.to(tl.float32), acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _sliding_attn_fwd_kernel(
    Q,
    K,
    V,
    O,
    stride_q_b: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_tok: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_k_b: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_tok: tl.constexpr,
    stride_k_d: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_tok: tl.constexpr,
    stride_v_d: tl.constexpr,
    stride_o_b: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_tok: tl.constexpr,
    stride_o_d: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    QK_SCALE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_b = off_hz // H_Q
    off_hq = off_hz - off_b * H_Q
    off_hkv = off_hq // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    base_q = off_b * stride_q_b + off_hq * stride_q_h
    base_kv = off_b * stride_k_b + off_hkv * stride_k_h
    base_v = off_b * stride_v_b + off_hkv * stride_v_h
    base_o = off_b * stride_o_b + off_hq * stride_o_h

    q = tl.load(
        Q + base_q + offs_m[:, None] * stride_q_tok + offs_d[None, :] * stride_q_d,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    q = q.to(tl.float32)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    acc, l_i, m_i = _sliding_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        base_kv,
        stride_k_tok,
        stride_k_d,
        stride_v_tok,
        stride_v_d,
        offs_m,
        offs_d,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
        QK_SCALE,
        WINDOW_SIZE,
    )

    out = acc / l_i[:, None]
    tl.store(
        O + base_o + offs_m[:, None] * stride_o_tok + offs_d[None, :] * stride_o_d,
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq_len, head_dim]")

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v batch sizes must match")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v sequence lengths must match")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v head dimensions must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = int(params["mask"]["window_size"])
    window_size = max(1, window_size)

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    o = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if head_dim >= 128:
        num_warps = 8
    else:
        num_warps = 4

    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _sliding_attn_fwd_kernel[grid](
        q,
        k,
        v,
        o,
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
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        GROUP_SIZE=q_heads // kv_heads,
        WINDOW_SIZE=window_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        QK_SCALE=qk_scale,
        num_warps=num_warps,
        num_stages=3,
    )

    return o
