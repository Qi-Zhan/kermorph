import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_share_attention_fwd(
    Q, K, V, O,
    qk_scale,
    QUESTION_LENGTH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DTYPE_ID: tl.constexpr,  # 0=fp16, 1=bf16, 2=fp32
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((off_b * Q_HEADS + off_qh) * N_CTX) * HEAD_DIM
    kv_base = ((off_b * KV_HEADS + off_kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_t = tl.load(
            K + kv_base + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k_t).to(tl.float32) * qk_scale

        q_idx = offs_m[:, None]
        k_idx = offs_n[None, :]

        question_context = k_idx < QUESTION_LENGTH
        response_history = (q_idx >= QUESTION_LENGTH) & (k_idx <= q_idx)
        attn_mask = (q_idx < N_CTX) & (k_idx < N_CTX) & (question_context | response_history)

        qk = tl.where(attn_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        if DTYPE_ID == 0:
            p_dot = p.to(tl.float16)
        elif DTYPE_ID == 1:
            p_dot = p.to(tl.bfloat16)
        else:
            p_dot = p.to(tl.float32)

        acc = tl.dot(p_dot, v, acc)

    out = acc / l_i[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    question_length = int(params["mask"]["question_length"])
    question_length = max(0, min(question_length, seq_len))

    if q.dtype is torch.float16:
        dtype_id = 0
    elif q.dtype is torch.bfloat16:
        dtype_id = 1
    elif q.dtype is torch.float32:
        dtype_id = 2
    else:
        q = q.to(torch.float16)
        k = k.to(torch.float16)
        v = v.to(torch.float16)
        dtype_id = 0

    output = torch.empty_like(q)

    block_m = 8
    block_n = 8
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _masked_share_attention_fwd[grid](
        q, k, v, output,
        qk_scale,
        QUESTION_LENGTH=question_length,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        DTYPE_ID=dtype_id,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


run_kernmorph_source = generated_kernel
