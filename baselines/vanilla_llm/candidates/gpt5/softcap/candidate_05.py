import math
import torch
import triton
import triton.language as tl


@triton.jit
def _softcap_tanh(x, cap: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    y = x / cap
    # tanh(y) = 2 / (1 + exp(-2y)) - 1, using exp2 for speed/availability
    return cap * (2.0 / (1.0 + tl.math.exp2(-2.0 * y * LOG2E)) - 1.0)


@triton.jit
def _attn_fwd_inner_causal_softcap(
    acc,
    l_i,
    m_i,
    q,
    Q_HEAD_IDX: tl.constexpr,
    K,
    V,
    batch_idx,
    kv_head_idx,
    offs_m,
    offs_d,
    sm_scale: tl.constexpr,
    softcap: tl.constexpr,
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
    BLOCK_N: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    neg_inf = -3.4028234663852886e38

    offs_n_base = tl.arange(0, BLOCK_N)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + batch_idx * stride_kb
            + kv_head_idx * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            V
            + batch_idx * stride_vb
            + kv_head_idx * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32)
        scores = qk * sm_scale
        scores = _softcap_tanh(scores, softcap)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        bounds_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        scores = tl.where(causal_mask & bounds_mask, scores * LOG2E, neg_inf)

        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float32), v.to(tl.float32), acc, input_precision="ieee")

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_softcap(
    Q,
    K,
    V,
    O,
    sm_scale: tl.constexpr,
    softcap: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_idx = off_bh // Q_HEADS
    q_head_idx = off_bh - batch_idx * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_idx = q_head_idx // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + batch_idx * stride_qb
        + q_head_idx * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_causal_softcap(
        acc,
        l_i,
        m_i,
        q,
        q_head_idx,
        K,
        V,
        batch_idx,
        kv_head_idx,
        offs_m,
        offs_d,
        sm_scale,
        softcap,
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
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_idx * stride_ob
        + q_head_idx * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    softcap = float(params["score"]["softcap"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    block_m = 16 if seq_len <= 256 else 32
    block_n = 32 if seq_len <= 256 else 64
    block_m = min(block_m, _next_power_of_2(seq_len))
    block_n = min(block_n, _next_power_of_2(seq_len))
    block_m = max(1, block_m)
    block_n = max(1, block_n)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_causal_softcap[grid](
        q,
        k,
        v,
        out,
        sm_scale,
        softcap,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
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
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out
