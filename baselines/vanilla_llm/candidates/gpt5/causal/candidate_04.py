import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    b: tl.tensor,
    qh: tl.tensor,
    kvh: tl.tensor,
    start_m: tl.tensor,
    qk_scale: tl.tensor,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    k_base = K + b * stride_kb + kvh * stride_kh
    v_base = V + b * stride_vb + kvh * stride_vh

    # Causal attention only needs keys up to the largest query index in this block.
    hi = tl.minimum(N_CTX, start_m + BLOCK_M)

    for start_n in tl.range(0, hi, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale

        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < N_CTX) & (offs_m[:, None] < N_CTX)
        qk = tl.where(causal_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = acc * alpha[:, None] + tl.dot(p, v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _causal_attn_fwd(
    Q,
    K,
    V,
    O,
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
    N_CTX: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    b = off_bh // H_Q
    qh = off_bh - b * H_Q
    kvh = qh // GROUP_SIZE

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = Q + b * stride_qb + qh * stride_qh
    q = tl.load(
        q_base + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    # reference semantics: scale = 1 / sqrt(head_dim), softmax in fp32.
    # exp2 is used internally, so multiply by log2(e).
    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634

    acc, l_i, m_i = _causal_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        b,
        qh,
        kvh,
        start_m,
        qk_scale,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
    )

    out = acc / l_i[:, None]
    o_base = O + b * stride_ob + qh * stride_oh
    tl.store(
        o_base + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od,
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq_len, head_dim]")

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of KV heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    out = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    block_m = 16 if seq_len <= 128 else 32
    block_n = 32
    if head_dim >= 128:
        block_n = 32
    elif seq_len >= 1024:
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)
    _causal_attn_fwd[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        N_CTX=seq_len,
        H_Q=q_heads,
        H_KV=kv_heads,
        HEAD_DIM=head_dim,
        GROUP_SIZE=q_heads // kv_heads,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out
