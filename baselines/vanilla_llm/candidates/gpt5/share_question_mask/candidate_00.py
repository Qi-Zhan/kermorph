import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_masked(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    kv_base: tl.constexpr,
    qk_scale,
    QUESTION_LENGTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    offs_m,
    offs_d: tl.constexpr,
    N_CTX: tl.constexpr,
):
    for start_n in tl.range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + kv_base + offs_d[:, None] + offs_n[None, :] * HEAD_DIM,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )
        qk = tl.dot(q, k)

        q_idx = offs_m[:, None]
        k_idx = offs_n[None, :]

        question_context = k_idx < QUESTION_LENGTH
        response_history = (q_idx >= QUESTION_LENGTH) & (k_idx <= q_idx)
        share_question_mask = question_context | response_history
        valid_mask = share_question_mask & (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)

        qk = tl.where(valid_mask, qk, -1.0e20)

        qk_scaled_for_max = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk_scaled_for_max, 1))
        p = tl.math.exp2(qk_scaled_for_max - m_ij[:, None])

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_masked(
    Q,
    K,
    V,
    O,
    M,
    Z: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    QUESTION_LENGTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_z = off_hz // H_Q
    off_h = off_hz - off_z * H_Q

    GROUP_SIZE: tl.constexpr = H_Q // H_KV
    off_kv_h = off_h // GROUP_SIZE

    q_base: tl.constexpr = 0
    kv_base: tl.constexpr = 0
    o_base: tl.constexpr = 0

    q_base = ((off_z * H_Q + off_h) * N_CTX) * HEAD_DIM
    kv_base = ((off_z * H_KV + off_kv_h) * N_CTX) * HEAD_DIM
    o_base = q_base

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

    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634

    acc, l_i, m_i = _attn_fwd_inner_masked(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        kv_base,
        qk_scale,
        QUESTION_LENGTH,
        BLOCK_M,
        HEAD_DIM,
        BLOCK_N,
        offs_m,
        offs_d,
        N_CTX,
    )

    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )
    tl.store(
        M + off_hz * N_CTX + offs_m,
        m_i,
        mask=offs_m < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q_in_dtype = q.dtype
    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(dim) for dim in q.shape)
    kv_heads = int(k.shape[1])

    question_length = int(params["mask"]["question_length"])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), dtype=torch.float32, device=q.device)

    block_m = min(16, seq_len)
    block_n = min(16, seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_masked[grid](
        q,
        k,
        v,
        output,
        m_buffer,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        question_length,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output.to(dtype=q_in_dtype)
