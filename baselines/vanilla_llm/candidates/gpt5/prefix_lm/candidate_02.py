import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    k_base: tl.constexpr,
    v_base: tl.constexpr,
    offs_m,
    offs_n,
    offs_d: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LENGTH,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    for start_n in tl.range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cur_n = start_n + offs_n

        k = tl.load(
            K + k_base + offs_d[:, None] + cur_n[None, :] * HEAD_DIM,
            mask=cur_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k)

        prefix_mask = cur_n[None, :] < PREFIX_LENGTH
        causal_mask = cur_n[None, :] <= offs_m[:, None]
        valid_mask = (cur_n[None, :] < N_CTX) & (prefix_mask | causal_mask)
        qk = tl.where(valid_mask, qk, -1.0e20)

        qk = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + v_base + cur_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=cur_n[:, None] < N_CTX,
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _prefix_lm_attn_fwd(
    Q,
    K,
    V,
    O,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LENGTH,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REPEAT: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_b = off_hz // Q_HEADS
    off_qh = off_hz - off_b * Q_HEADS
    off_kvh = off_qh // REPEAT

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base: tl.constexpr = 0
    k_base: tl.constexpr = 0
    v_base: tl.constexpr = 0
    o_base: tl.constexpr = 0

    q_base = ((off_b * Q_HEADS + off_qh) * N_CTX) * HEAD_DIM
    k_base = ((off_b * KV_HEADS + off_kvh) * N_CTX) * HEAD_DIM
    v_base = ((off_b * KV_HEADS + off_kvh) * N_CTX) * HEAD_DIM
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    acc, l_i, m_i = _prefix_lm_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        k_base,
        v_base,
        offs_m,
        offs_n,
        offs_d,
        N_CTX,
        HEAD_DIM,
        PREFIX_LENGTH,
        BLOCK_M,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _select_block_sizes(seq_len: int, head_dim: int):
    if seq_len <= 8:
        block_m = 8
    elif seq_len <= 16:
        block_m = 16
    else:
        block_m = 32

    if seq_len <= 16:
        block_n = 16
    elif seq_len <= 32:
        block_n = 32
    else:
        block_n = 64

    return block_m, block_n


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    repeat = q_heads // kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m, block_n = _select_block_sizes(seq_len, head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _prefix_lm_attn_fwd[grid](
        q,
        k,
        v,
        output,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        PREFIX_LENGTH=prefix_length,
        sm_scale=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        REPEAT=repeat,
        num_warps=4,
        num_stages=3,
    )

    return output
