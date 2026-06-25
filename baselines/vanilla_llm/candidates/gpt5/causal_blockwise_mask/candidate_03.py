import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
    N_CTX: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // HQ
    off_hq = off_bh - off_b * HQ
    GROUP: tl.constexpr = HQ // HKV
    off_hkv = off_hq // GROUP

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + off_b * q_stride_b
        + off_hq * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    sm_scale: tl.constexpr = 1.0 / tl.sqrt(HEAD_DIM + 0.0)
    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_block_id = offs_m // BLOCK_SIZE

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + off_b * k_stride_b
            + off_hkv * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

        k_block_id = offs_n // BLOCK_SIZE
        attn_mask = (
            (offs_m[:, None] < N_CTX)
            & (offs_n[None, :] < N_CTX)
            & (q_block_id[:, None] == k_block_id[None, :])
            & (offs_n[None, :] <= offs_m[:, None])
        )

        qk_masked = tl.where(attn_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk_masked, axis=1))
        p = tl.math.exp2(qk_masked - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v_ptrs = (
            V
            + off_b * v_stride_b
            + off_hkv * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * o_stride_b
        + off_hq * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _next_power_of_2_at_least(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")
    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of heads")
    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        raise ValueError("q, k, and v must have the same sequence length")
    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])
    block_size = int(params["mask"]["block_size"])

    output = torch.empty_like(q)

    block_m = min(16, seq_len)
    block_n = min(64, _next_power_of_2_at_least(seq_len))
    if head_dim <= 32:
        block_n = min(block_n, 64)
    else:
        block_n = min(block_n, 128)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)
    num_warps = 4 if head_dim <= 64 else 8

    _blockwise_causal_attn_fwd[grid](
        q, k, v, output,
        B=batch, HQ=q_heads, HKV=kv_heads,
        N_CTX=seq_len, HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        q_stride_b=q.stride(0), q_stride_h=q.stride(1), q_stride_n=q.stride(2), q_stride_d=q.stride(3),
        k_stride_b=k.stride(0), k_stride_h=k.stride(1), k_stride_n=k.stride(2), k_stride_d=k.stride(3),
        v_stride_b=v.stride(0), v_stride_h=v.stride(1), v_stride_n=v.stride(2), v_stride_d=v.stride(3),
        o_stride_b=output.stride(0), o_stride_h=output.stride(1), o_stride_n=output.stride(2), o_stride_d=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=3,
    )
    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
