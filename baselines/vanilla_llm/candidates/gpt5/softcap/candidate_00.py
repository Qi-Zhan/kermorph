import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_causal_softcap(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale: tl.constexpr,
    softcap: tl.constexpr,
    batch_id,
    q_head_id,
    kv_head_id,
    start_m: tl.constexpr,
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
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF: tl.constexpr = -3.4028234663852886e38

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    k_base = K + batch_id * stride_kb + kv_head_id * stride_kh
    v_base = V + batch_id * stride_vb + kv_head_id * stride_vh

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            k_base + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )
        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        # Target semantic difference:
        #   1. apply score softcap: cap * tanh(score / cap)
        #   2. apply causal mask before softmax
        x = qk / softcap
        tanh_x = 2.0 / (1.0 + tl.math.exp2(-2.0 * x * LOG2E)) - 1.0
        qk = softcap * tanh_x

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_n[None, :] < N_CTX) & causal
        qk = tl.where(valid, qk * LOG2E, NEG_INF)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_softcap(
    Q,
    K,
    V,
    O,
    qk_scale: tl.constexpr,
    softcap: tl.constexpr,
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
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head_id = pid_bh - batch_id * Q_HEADS
    repeats: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // repeats

    start_m: tl.constexpr = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q + batch_id * stride_qb + q_head_id * stride_qh
    q = tl.load(
        q_base + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_causal_softcap(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        softcap,
        batch_id,
        q_head_id,
        kv_head_id,
        start_m,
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

    o_base = O + batch_id * stride_ob + q_head_id * stride_oh
    tl.store(
        o_base + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _get_softcap(params):
    try:
        return float(params["score"]["softcap"])
    except Exception:
        return 50.0


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq, head_dim]")

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, v batch dimensions must match")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, v sequence dimensions must match")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, v head dimensions must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    o = torch.empty_like(q)

    # Keep the source flash-attention block structure, but use small conservative
    # blocks suitable for the benchmark's short contexts/head dims.
    block_m = 16
    block_n = 32

    scale = 1.0 / math.sqrt(head_dim)
    softcap = _get_softcap(params)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _attn_fwd_causal_softcap[grid](
        q,
        k,
        v,
        o,
        qk_scale=scale,
        softcap=softcap,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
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
        stride_ob=o.stride(0),
        stride_oh=o.stride(1),
        stride_on=o.stride(2),
        stride_od=o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return o
