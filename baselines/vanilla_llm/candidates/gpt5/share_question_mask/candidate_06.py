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
    qk_scale,
    batch_id,
    q_head_id,
    kv_head_id,
    offs_m,
    offs_d,
    QUESTION_LENGTH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
):
    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + batch_id * k_stride_b
            + kv_head_id * k_stride_h
            + offs_n[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0).to(tl.float32)

        qk = tl.dot(q, k, input_precision="ieee")

        question_context = offs_n[None, :] < QUESTION_LENGTH
        response_history = (offs_m[:, None] >= QUESTION_LENGTH) & (offs_n[None, :] <= offs_m[:, None])
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & (question_context | response_history)
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + batch_id * v_stride_b
            + kv_head_id * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0).to(tl.float32)

        acc = tl.dot(p.to(tl.float32), v, acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _share_question_attn_fwd(
    Q,
    K,
    V,
    O,
    M,
    sm_scale,
    QUESTION_LENGTH: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_id = off_bh // Q_HEADS
    q_head_id = off_bh - batch_id * Q_HEADS
    kv_group: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // kv_group

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + batch_id * q_stride_b
        + q_head_id * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0).to(tl.float32)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1.0e20
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    acc, l_i, m_i = _attn_fwd_inner_masked(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        batch_id,
        q_head_id,
        kv_head_id,
        offs_m,
        offs_d,
        QUESTION_LENGTH,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        q_stride_b,
        q_stride_h,
        q_stride_n,
        q_stride_d,
        k_stride_b,
        k_stride_h,
        k_stride_n,
        k_stride_d,
        v_stride_b,
        v_stride_h,
        v_stride_n,
        v_stride_d,
    )

    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_id * o_stride_b
        + q_head_id * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)

    m_ptrs = M + off_bh * N_CTX + offs_m
    tl.store(m_ptrs, m_i, mask=offs_m < N_CTX)


def _choose_block_m(seq_len: int) -> int:
    if seq_len <= 16:
        return 16
    return 16


def _choose_block_n(seq_len: int) -> int:
    if seq_len <= 16:
        return 16
    return 32


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel expects CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    question_length = int(params["mask"]["question_length"])
    question_length = max(0, min(question_length, seq_len))

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    sm_scale = 1.0 / math.sqrt(head_dim)
    block_m = _choose_block_m(seq_len)
    block_n = _choose_block_n(seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _share_question_attn_fwd[grid](
        q,
        k,
        v,
        output,
        m_buffer,
        sm_scale,
        QUESTION_LENGTH=question_length,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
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
        num_warps=4,
        num_stages=3,
    )

    return output
