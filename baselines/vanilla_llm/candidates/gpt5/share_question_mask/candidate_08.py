import math
import torch
import triton
import triton.language as tl


@triton.jit
def _share_question_attn_fwd(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    question_length: tl.constexpr,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // HQ
    off_hq = off_bh - off_b * HQ

    # GQA/MQA head mapping equivalent to repeat_interleave on K/V heads.
    repeats: tl.constexpr = HQ // HKV
    off_hkv = off_hq // repeats

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + off_b * q_stride_b
        + off_hq * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX), other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        k_idx = start_n + offs_n

        k_ptrs = (
            K
            + off_b * k_stride_b
            + off_hkv * k_stride_h
            + k_idx[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=(k_idx[None, :] < N_CTX), other=0.0)

        qk = tl.dot(q, k) * qk_scale

        # Target mask:
        # - all queries may attend to the shared "question" prefix keys k < question_length
        # - response queries q >= question_length may additionally attend causally to k <= q
        valid_q = offs_m[:, None] < N_CTX
        valid_k = k_idx[None, :] < N_CTX
        question_context = k_idx[None, :] < question_length
        response_history = (offs_m[:, None] >= question_length) & (k_idx[None, :] <= offs_m[:, None])
        attn_mask = valid_q & valid_k & (question_context | response_history)

        qk = tl.where(attn_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + off_b * v_stride_b
            + off_hkv * v_stride_h
            + k_idx[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=(k_idx[:, None] < N_CTX), other=0.0)

        acc += tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * o_stride_b
        + off_hq * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX))


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    question_length = int(params["mask"]["question_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = min(16, triton.next_power_of_2(seq_len))
    block_n = min(32, triton.next_power_of_2(seq_len))

    # Keep blocks reasonable and compatible with small benchmark shapes.
    block_m = max(1, block_m)
    block_n = max(1, block_n)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _share_question_attn_fwd[grid](
        q, k, v, output,
        sm_scale,
        question_length,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
