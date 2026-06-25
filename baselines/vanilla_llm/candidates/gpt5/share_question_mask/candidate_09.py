import math
import torch
import triton
import triton.language as tl


@triton.jit
def _share_masked_attn_fwd(
    Q, K, V, O,
    Q_STRIDE_B: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_N: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr, K_STRIDE_H: tl.constexpr, K_STRIDE_N: tl.constexpr, K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr, V_STRIDE_H: tl.constexpr, V_STRIDE_N: tl.constexpr, V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_N: tl.constexpr, O_STRIDE_D: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUESTION_LENGTH: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS
    repeats: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // repeats

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * Q_STRIDE_B
        + off_qh * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < NQ) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in range(0, NK, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + off_b * K_STRIDE_B
            + off_kvh * K_STRIDE_H
            + offs_n[None, :] * K_STRIDE_N
            + offs_d[:, None] * K_STRIDE_D
        )
        k_t = tl.load(k_ptrs, mask=(offs_n[None, :] < NK) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k_t, input_precision="ieee") * qk_scale

        question_context = offs_n[None, :] < QUESTION_LENGTH
        response_history = (offs_m[:, None] >= QUESTION_LENGTH) & (offs_n[None, :] <= offs_m[:, None])
        valid = (offs_m[:, None] < NQ) & (offs_n[None, :] < NK) & (question_context | response_history)
        qk = tl.where(valid, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        v_ptrs = (
            V
            + off_b * V_STRIDE_B
            + off_kvh * V_STRIDE_H
            + offs_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < NK) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * O_STRIDE_B
        + off_qh * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < NQ) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    nq = int(q.shape[2])
    nk = int(k.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")

    question_length = int(params["mask"]["question_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    o = torch.empty_like(q)

    block_m = 16 if nq <= 1024 else 32
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(nq, block_m), batch * q_heads)

    _share_masked_attn_fwd[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        NQ=nq,
        NK=nk,
        HEAD_DIM=head_dim,
        QUESTION_LENGTH=question_length,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return o
