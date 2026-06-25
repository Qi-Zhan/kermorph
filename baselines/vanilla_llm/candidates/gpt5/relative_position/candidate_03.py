import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    base_kv: tl.constexpr,
    sk_tok: tl.constexpr,
    sk_d: tl.constexpr,
    sv_tok: tl.constexpr,
    sv_d: tl.constexpr,
    offs_m,
    qk_scale,
    rel_slope_log2,
    rel_mode: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_TO_FP32: tl.constexpr,
):
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + base_kv + offs_n[:, None] * sk_tok + offs_d[None, :] * sk_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )
        v = tl.load(
            V + base_kv + offs_n[:, None] * sv_tok + offs_d[None, :] * sv_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k))

        rel = offs_m[:, None] - offs_n[None, :]
        if rel_mode == 1:
            rel = tl.abs(rel)
        rel = rel.to(tl.float32) * rel_slope_log2

        qk = qk * qk_scale + rel

        causal = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < N_CTX) & (offs_m[:, None] < N_CTX)
        qk = tl.where(causal, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        acc = acc * alpha[:, None]
        if P_TO_FP32:
            acc = tl.dot(p.to(tl.float32), v, acc)
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_relpos(
    Q,
    K,
    V,
    O,
    M,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    N_CTX: tl.constexpr,
    sm_scale_log2: tl.constexpr,
    rel_slope_log2: tl.constexpr,
    rel_mode: tl.constexpr,
    sq_b: tl.constexpr,
    sq_h: tl.constexpr,
    sq_tok: tl.constexpr,
    sq_d: tl.constexpr,
    sk_b: tl.constexpr,
    sk_h: tl.constexpr,
    sk_tok: tl.constexpr,
    sk_d: tl.constexpr,
    sv_b: tl.constexpr,
    sv_h: tl.constexpr,
    sv_tok: tl.constexpr,
    sv_d: tl.constexpr,
    so_b: tl.constexpr,
    so_h: tl.constexpr,
    so_tok: tl.constexpr,
    so_d: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    P_TO_FP32: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // q_heads
    off_qh = off_bh - off_b * q_heads

    group = q_heads // kv_heads
    off_kvh = off_qh // group

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    base_q = off_b * sq_b + off_qh * sq_h
    base_kv = off_b * sk_b + off_kvh * sk_h
    base_o = off_b * so_b + off_qh * so_h

    q = tl.load(
        Q + base_q + offs_m[:, None] * sq_tok + offs_d[None, :] * sq_d,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        base_kv,
        sk_tok,
        sk_d,
        sv_tok,
        sv_d,
        offs_m,
        sm_scale_log2,
        rel_slope_log2,
        rel_mode,
        N_CTX,
        HEAD_DIM,
        BLOCK_N,
        P_TO_FP32,
    )

    m_i = m_i + tl.math.log2(l_i)
    acc = acc / l_i[:, None]

    tl.store(
        O + base_o + offs_m[:, None] * so_tok + offs_d[None, :] * so_d,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )
    tl.store(M + off_bh * N_CTX + offs_m, m_i, mask=offs_m < N_CTX)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = q.shape[0]
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    seq_len = q.shape[2]
    head_dim = q.shape[3]

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    slope = float(rel["slope"])
    mode = rel["mode"]
    if mode == "signed_distance":
        rel_mode = 0
    elif mode == "absolute_distance":
        rel_mode = 1
    else:
        raise KeyError(f"unsupported relative position mode {mode!r}")

    out = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = min(16, seq_len)
    block_n = min(16, seq_len)

    sm_scale = 1.0 / math.sqrt(head_dim)
    log2e = 1.4426950408889634

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_causal_relpos[grid](
        q,
        k,
        v,
        out,
        m_buffer,
        q_heads=q_heads,
        kv_heads=kv_heads,
        N_CTX=seq_len,
        sm_scale_log2=sm_scale * log2e,
        rel_slope_log2=slope * log2e,
        rel_mode=rel_mode,
        sq_b=q.stride(0),
        sq_h=q.stride(1),
        sq_tok=q.stride(2),
        sq_d=q.stride(3),
        sk_b=k.stride(0),
        sk_h=k.stride(1),
        sk_tok=k.stride(2),
        sk_d=k.stride(3),
        sv_b=v.stride(0),
        sv_h=v.stride(1),
        sv_tok=v.stride(2),
        sv_d=v.stride(3),
        so_b=out.stride(0),
        so_h=out.stride(1),
        so_tok=out.stride(2),
        so_d=out.stride(3),
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        P_TO_FP32=(q.dtype is torch.float32),
        num_warps=4,
        num_stages=3,
    )
    return out
