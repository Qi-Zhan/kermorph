import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_window_attn_fwd(
    Q, K, V, O,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    SM_SCALE: tl.constexpr,
    P_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m_blk = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS
    repeats: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // repeats

    offs_m = start_m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + off_b * q_stride_b
        + off_qh * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_start: tl.constexpr = 0
    lo = start_m_blk * BLOCK_M - WINDOW_SIZE + 1
    lo = tl.maximum(lo, 0)
    lo = (lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum((start_m_blk + 1) * BLOCK_M, N_CTX)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in tl.range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + off_b * k_stride_b
            + off_kvh * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d
        )
        v_ptrs = (
            V
            + off_b * v_stride_b
            + off_kvh * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        in_window = (offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal & in_window
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        if P_DTYPE == 0:
            p_dot = p.to(tl.float32)
        elif P_DTYPE == 1:
            p_dot = p.to(tl.float16)
        else:
            p_dot = p.to(tl.bfloat16)

        acc = tl.dot(p_dot, v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * o_stride_b
        + off_qh * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def _p_dtype_id(dtype):
    if dtype is torch.float32:
        return 0
    if dtype is torch.float16:
        return 1
    if dtype is torch.bfloat16:
        return 2
    return 1


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if int(v.shape[1]) != kv_heads:
        raise ValueError("k and v must have the same number of KV heads")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("this kernel expects q, k, and v to have the same sequence length")
    if int(k.shape[-1]) != head_dim or int(v.shape[-1]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")

    window_size = int(params["mask"]["window_size"])
    window_size = max(1, window_size)

    out = torch.empty_like(q)

    block_m = 16
    if seq_len >= 64:
        block_m = 32
    block_n = 32
    if window_size >= 128 and head_dim >= 32:
        block_n = 64

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    num_warps = 4
    if head_dim >= 128:
        num_warps = 8

    _sliding_window_attn_fwd[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
        SM_SCALE=sm_scale,
        P_DTYPE=_p_dtype_id(q.dtype),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=3,
    )
    return out
