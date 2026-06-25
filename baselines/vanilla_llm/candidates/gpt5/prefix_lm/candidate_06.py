import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd(
    Q, K, V, O,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qm: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_om: tl.constexpr, stride_od: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    # GQA/MQA expansion semantics: k/v heads are repeated along the head dimension.
    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + batch_id * stride_qb
        + q_head * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + batch_id * stride_kb
            + kv_head * stride_kh
            + curr_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        v_ptrs = (
            V
            + batch_id * stride_vb
            + kv_head * stride_vh
            + curr_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k_t = tl.load(k_ptrs, mask=curr_n[None, :] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=curr_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, k_t).to(tl.float32)

        # Target semantic change:
        # prefix-LM mask: key is visible if it lies in the prefix, or if it is
        # causal with respect to the query position.
        mask_n = curr_n[None, :] < N_CTX
        mask_m = offs_m[:, None] < N_CTX
        prefix_mask = curr_n[None, :] < PREFIX_LEN
        causal_mask = curr_n[None, :] <= offs_m[:, None]
        attn_mask = mask_m & mask_n & (prefix_mask | causal_mask)

        qk = qk * qk_scale
        qk = tl.where(attn_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_id * stride_ob
        + q_head * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _next_power_of_2_at_least(x: int, minimum: int) -> int:
    return max(minimum, 1 << (int(x) - 1).bit_length())


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len >= 64:
        block_m = 32
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_lm_attn_fwd[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        PREFIX_LEN=prefix_length,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    return output
