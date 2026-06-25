import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    q_pos,
    kv_base,
    qk_scale,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        k_pos = start_n + offs_n

        k = tl.load(
            K + kv_base + k_pos[:, None] * HEAD_DIM + offs_d[None, :],
            mask=k_pos[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k))

        causal_mask = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] < N_CTX) & (q_pos[:, None] < N_CTX)
        qk = tl.where(causal_mask, qk, -1.0e20)

        qk = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + k_pos[:, None] * HEAD_DIM + offs_d[None, :],
            mask=k_pos[:, None] < N_CTX,
            other=0.0,
        )

        if P_DTYPE == 0:
            p_dot = p
        elif P_DTYPE == 1:
            p_dot = p.to(tl.float16)
        else:
            p_dot = p.to(tl.bfloat16)

        acc = tl.dot(p_dot, v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _causal_attn_fwd(
    Q,
    K,
    V,
    O,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    qk_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // HQ
    off_qh = off_bh - off_b * HQ

    REPEATS: tl.constexpr = HQ // HKV
    off_kvh = off_qh // REPEATS

    q_base = ((off_b * HQ + off_qh) * N_CTX) * HEAD_DIM
    kv_base = ((off_b * HKV + off_kvh) * N_CTX) * HEAD_DIM

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _causal_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        offs_m,
        kv_base,
        qk_scale,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        P_DTYPE,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    orig_dtype = q.dtype

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    if q.dtype is torch.float32:
        p_dtype = 0
    elif q.dtype is torch.bfloat16:
        p_dtype = 2
    else:
        p_dtype = 1

    block_m = 16
    if seq_len < block_m:
        block_m = triton.next_power_of_2(seq_len)

    if head_dim <= 16:
        block_n = 16
    elif head_dim <= 32:
        block_n = 32
    else:
        block_n = 64

    if seq_len < block_n:
        block_n = triton.next_power_of_2(seq_len)

    sm_scale = 1.0 / math.sqrt(head_dim)
    qk_scale = sm_scale * 1.4426950408889634

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_attn_fwd[grid](
        q,
        k,
        v,
        out,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        qk_scale=qk_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        P_DTYPE=p_dtype,
        num_warps=4,
        num_stages=3,
    )

    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
