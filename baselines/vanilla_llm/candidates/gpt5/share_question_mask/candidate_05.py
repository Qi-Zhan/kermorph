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
    q_batch: tl.constexpr,
    kv_batch: tl.constexpr,
    kv_h: tl.constexpr,
    offs_m,
    offs_d: tl.constexpr,
    qk_scale,
    question_length: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
):
    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + q_batch * stride_kb
            + kv_h * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd,
            mask=(offs_n[:, None] < N_CTX),
            other=0.0,
        )
        k_t = tl.trans(k)

        qk = tl.dot(q, k_t, input_precision="ieee") * qk_scale

        # Target semantic difference:
        #   question tokens attend to the whole question prefix;
        #   response tokens attend to the question prefix plus causal response history.
        valid_q = offs_m[:, None] < N_CTX
        valid_k = offs_n[None, :] < N_CTX
        question_context = offs_n[None, :] < question_length
        response_history = (offs_m[:, None] >= question_length) & (offs_n[None, :] <= offs_m[:, None])
        attn_mask = valid_q & valid_k & (question_context | response_history)

        qk = tl.where(attn_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + q_batch * stride_vb
            + kv_h * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=(offs_n[:, None] < N_CTX),
            other=0.0,
        )

        acc = tl.dot(p.to(tl.float32), v.to(tl.float32), acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_share_question_mask(
    Q,
    K,
    V,
    O,
    M,
    qk_scale,
    question_length: tl.constexpr,
    BATCH: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_on: tl.constexpr,
    stride_od: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_b: tl.constexpr = off_hz // H_Q
    off_h: tl.constexpr = off_hz % H_Q
    GROUP_SIZE: tl.constexpr = H_Q // H_KV
    off_kv_h: tl.constexpr = off_h // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_b * stride_qb
        + off_h * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Use exp2 for the online softmax, matching the optimized source structure.
    qk_scale_log2 = qk_scale * 1.4426950408889634

    acc, l_i, m_i = _attn_fwd_inner_masked(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        off_b,
        off_b,
        off_kv_h,
        offs_m,
        offs_d,
        qk_scale_log2,
        question_length,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
    )

    acc = acc / l_i[:, None]
    m_i = m_i + tl.math.log2(l_i)

    tl.store(M + off_hz * N_CTX + offs_m, m_i, mask=offs_m < N_CTX)

    tl.store(
        O
        + off_b * stride_ob
        + off_h * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        acc,
        mask=(offs_m[:, None] < N_CTX),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if k.shape[0] != batch or v.shape[0] != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if k.shape[2] != seq_len or v.shape[2] != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if k.shape[-1] != head_dim or v.shape[-1] != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")

    question_length = int(params["mask"]["question_length"])

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), dtype=torch.float32, device=q.device)

    # Keep the source's small-block benchmark wrapper spirit, while allowing tail masks.
    # BLOCK_N is independent of HEAD_DIM for QK/V tiling; HEAD_DIM remains the dot dimension.
    block_m = 16 if seq_len >= 16 else _next_power_of_2(max(1, seq_len))
    block_n = 32 if seq_len >= 32 else _next_power_of_2(max(1, seq_len))

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_share_question_mask[grid](
        q,
        k,
        v,
        output,
        m_buffer,
        sm_scale,
        question_length,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qn=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_on=output.stride(2),
        stride_od=output.stride(3),
        num_warps=4,
        num_stages=3,
    )

    return output
