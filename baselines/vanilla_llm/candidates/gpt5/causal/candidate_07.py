import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_kernel(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    B: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REPEATS: tl.constexpr,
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
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    off_b = off_bh // H_Q
    off_hq = off_bh - off_b * H_Q
    off_hkv = off_hq // REPEATS

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_b * q_stride_b
        + off_hq * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    ).to(tl.float32)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K
            + off_b * k_stride_b
            + off_hkv * k_stride_h
            + offs_n[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        bounds_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        qk = tl.where(causal_mask & bounds_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        v = tl.load(
            V
            + off_b * v_stride_b
            + off_hkv * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]

    tl.store(
        O
        + off_b * o_stride_b
        + off_hq * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d,
        out,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]

    if v.shape[1] != kv_heads:
        raise ValueError("k and v must have the same number of KV heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if k.shape[0] != batch or v.shape[0] != batch:
        raise ValueError("q, k, and v must have matching batch sizes")
    if k.shape[2] != seq_len or v.shape[2] != seq_len:
        raise ValueError("q, k, and v must have matching sequence lengths")
    if k.shape[3] != head_dim or v.shape[3] != head_dim:
        raise ValueError("q, k, and v must have matching head dimensions")

    o = torch.empty_like(q)

    repeats = q_heads // kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    if seq_len <= 16:
        block_m = 16
    else:
        block_m = 32
    block_n = 32

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_attn_fwd_kernel[grid](
        q, k, v, o,
        sm_scale,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        repeats,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
