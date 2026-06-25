import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_share_question_attn_fwd(
    Q, K, V, O,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QUESTION_LENGTH: tl.constexpr,
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_n: tl.constexpr,
    q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_n: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_n: tl.constexpr,
    v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_n: tl.constexpr,
    o_stride_d: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    REPEATS: tl.constexpr = QH // KVH
    kvh = qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + b * q_stride_b + qh * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = K + b * k_stride_b + kvh * k_stride_h + curr_n[None, :] * k_stride_n + offs_d[:, None] * k_stride_d
        k = tl.load(k_ptrs, mask=(curr_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        question_context = curr_n[None, :] < QUESTION_LENGTH
        response_history = (offs_m[:, None] >= QUESTION_LENGTH) & (curr_n[None, :] <= offs_m[:, None])
        share_question_mask = question_context | response_history
        valid_mask = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & share_question_mask

        qk = tl.where(valid_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        acc = acc * alpha[:, None]

        v_ptrs = V + b * v_stride_b + kvh * v_stride_h + curr_n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d
        v = tl.load(v_ptrs, mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc += tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = O + b * o_stride_b + qh * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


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

    question_length = int(params["mask"]["question_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = 16
    block_n = 64
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    num_warps = 4
    if block_d >= 128:
        num_warps = 8

    _masked_share_question_attn_fwd[grid](
        q, k, v, output,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        QUESTION_LENGTH=question_length,
        q_stride_b=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_n=q.stride(2),
        q_stride_d=q.stride(3),
        k_stride_b=k.stride(0),
        k_stride_h=k.stride(1),
        k_stride_n=k.stride(2),
        k_stride_d=k.stride(3),
        v_stride_b=v.stride(0),
        v_stride_h=v.stride(1),
        v_stride_n=v.stride(2),
        v_stride_d=v.stride(3),
        o_stride_b=output.stride(0),
        o_stride_h=output.stride(1),
        o_stride_n=output.stride(2),
        o_stride_d=output.stride(3),
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return output
