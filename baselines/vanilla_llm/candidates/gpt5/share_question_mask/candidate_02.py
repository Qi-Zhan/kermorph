import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_share_attention_fwd(
    Q, K, V, O,
    Q_STRIDE_B: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_N: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr, K_STRIDE_H: tl.constexpr, K_STRIDE_N: tl.constexpr, K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr, V_STRIDE_H: tl.constexpr, V_STRIDE_N: tl.constexpr, V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_N: tl.constexpr, O_STRIDE_D: tl.constexpr,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUESTION_LENGTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)

    batch_id = bh // Q_HEADS
    q_head = bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // GROUP_SIZE

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + batch_id * Q_STRIDE_B
        + q_head * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + batch_id * K_STRIDE_B
            + kv_head * K_STRIDE_H
            + offs_n[None, :] * K_STRIDE_N
            + offs_d[:, None] * K_STRIDE_D
        )
        k = tl.load(k_ptrs, mask=(offs_d[:, None] < HEAD_DIM) & (offs_n[None, :] < N_CTX), other=0.0)

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        q_pos = offs_m[:, None]
        k_pos = offs_n[None, :]

        question_context = k_pos < QUESTION_LENGTH
        response_history = (q_pos >= QUESTION_LENGTH) & (k_pos <= q_pos)
        share_mask = question_context | response_history
        valid_mask = (q_pos < N_CTX) & (k_pos < N_CTX) & share_mask

        qk = tl.where(valid_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + batch_id * V_STRIDE_B
            + kv_head * V_STRIDE_H
            + offs_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = tl.dot(p, v, acc, input_precision="ieee")
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_id * O_STRIDE_B
        + q_head * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    question_length = int(params["mask"]["question_length"])

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _masked_share_attention_fwd[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        QUESTION_LENGTH=question_length,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
