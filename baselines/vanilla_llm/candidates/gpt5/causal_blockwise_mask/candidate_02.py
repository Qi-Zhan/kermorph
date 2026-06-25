import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    BLOCK_SIZE_MASK: tl.constexpr,
    BATCH: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SQ_B: tl.constexpr, SQ_H: tl.constexpr, SQ_T: tl.constexpr, SQ_D: tl.constexpr,
    SK_B: tl.constexpr, SK_H: tl.constexpr, SK_T: tl.constexpr, SK_D: tl.constexpr,
    SV_B: tl.constexpr, SV_H: tl.constexpr, SV_T: tl.constexpr, SV_D: tl.constexpr,
    SO_B: tl.constexpr, SO_H: tl.constexpr, SO_T: tl.constexpr, SO_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_b = pid_bh // H_Q
    off_hq = pid_bh - off_b * H_Q
    kv_group = H_Q // H_KV
    off_hkv = off_hq // kv_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + off_b * SQ_B + off_hq * SQ_H + offs_m[:, None] * SQ_T + offs_d[None, :] * SQ_D
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K + off_b * SK_B + off_hkv * SK_H + offs_n[:, None] * SK_T + offs_d[None, :] * SK_D
        v_ptrs = V + off_b * SV_B + off_hkv * SV_H + offs_n[:, None] * SV_T + offs_d[None, :] * SV_D

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

        same_block = (offs_m[:, None] // BLOCK_SIZE_MASK) == (offs_n[None, :] // BLOCK_SIZE_MASK)
        causal = offs_n[None, :] <= offs_m[:, None]
        in_bounds = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        attn_mask = same_block & causal & in_bounds
        qk = tl.where(attn_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = O + off_b * SO_B + off_hq * SO_H + offs_m[:, None] * SO_T + offs_d[None, :] * SO_D
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != q_heads and q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    block_size = int(params["mask"]["block_size"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len < block_m:
        block_m = triton.next_power_of_2(seq_len)
    if seq_len < block_n:
        block_n = triton.next_power_of_2(seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, output,
        sm_scale,
        block_size,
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
