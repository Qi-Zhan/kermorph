import math
import torch
import triton
import triton.language as tl


@triton.jit
def _share_question_attn_fwd(
    Q, K, V, O,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    QUESTION_LENGTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((off_b * Q_HEADS + off_qh) * N_CTX) * HEAD_DIM
    kv_base = ((off_b * KV_HEADS + off_kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        k = tl.load(
            K + kv_base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :],
            mask=((start_n + offs_n)[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, tl.trans(k), input_precision="tf32") * qk_scale

        key_idx = start_n + offs_n
        question_context = key_idx[None, :] < QUESTION_LENGTH
        response_history = (offs_m[:, None] >= QUESTION_LENGTH) & (key_idx[None, :] <= offs_m[:, None])
        attn_mask = (
            (offs_m[:, None] < N_CTX)
            & (key_idx[None, :] < N_CTX)
            & (question_context | response_history)
        )
        qk = tl.where(attn_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            V + kv_base + (start_n + offs_n)[:, None] * HEAD_DIM + offs_d[None, :],
            mask=((start_n + offs_n)[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v, input_precision="tf32")
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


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
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    question_length = int(params["mask"]["question_length"])

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _share_question_attn_fwd[grid](
        q, k, v, output,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        QUESTION_LENGTH=question_length,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
