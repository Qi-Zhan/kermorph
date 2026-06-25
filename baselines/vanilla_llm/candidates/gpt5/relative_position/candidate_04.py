import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_causal_relpos(
    Q, K, V, O,
    slope: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REL_MODE: tl.constexpr,  # 0 = signed_distance, 1 = absolute_distance
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // Q_HEADS
    qh = pid_bh - b * Q_HEADS

    # repeat_interleave mapping from KV heads to Q heads
    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kvh = qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((b * Q_HEADS + qh) * NQ) * HEAD_DIM
    k_base = ((b * KV_HEADS + kvh) * NK) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < NQ,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634
    bias_scale = 1.4426950408889634

    for start_n in range(0, NK, BLOCK_N):
        curr_n = start_n + offs_n

        k = tl.load(
            K + k_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=curr_n[:, None] < NK,
            other=0.0,
        )
        v = tl.load(
            V + v_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=curr_n[:, None] < NK,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)

        q_pos = offs_m[:, None]
        k_pos = curr_n[None, :]
        rel = q_pos - k_pos
        if REL_MODE == 1:
            rel = tl.abs(rel)

        qk = qk * qk_scale + (rel.to(tl.float32) * slope) * bias_scale

        causal_mask = k_pos <= q_pos
        bounds_mask = (offs_m[:, None] < NQ) & (curr_n[None, :] < NK)
        qk = tl.where(causal_mask & bounds_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(bounds_mask & causal_mask, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < NQ,
    )


def _rel_mode_id(mode: str) -> int:
    if mode == "signed_distance":
        return 0
    if mode == "absolute_distance":
        return 1
    raise KeyError(f"unsupported relative position mode {mode!r}")


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, nq, head_dim = q.shape
    kb, kv_heads, nk, khd = k.shape
    vb, vh, vn, vhd = v.shape

    if kb != batch or vb != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if vh != kv_heads or vn != nk:
        raise ValueError("k and v must have matching head and sequence dimensions")
    if khd != head_dim or vhd != head_dim:
        raise ValueError("q, k, and v must have the same head_dim")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    slope = float(rel["slope"])
    rel_mode = _rel_mode_id(rel["mode"])

    out = torch.empty_like(q)

    if head_dim <= 16:
        block_m = 16
        block_n = 32
    elif head_dim <= 32:
        block_m = 16
        block_n = 32
    else:
        block_m = 16
        block_n = 64

    grid = (triton.cdiv(nq, block_m), batch * q_heads, 1)

    _attn_fwd_causal_relpos[grid](
        q, k, v, out,
        slope=slope,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        NQ=nq,
        NK=nk,
        HEAD_DIM=head_dim,
        REL_MODE=rel_mode,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out
