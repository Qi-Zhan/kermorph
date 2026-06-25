import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_rel_causal(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale_log2,
    rel_slope_log2,
    batch_id: tl.constexpr,
    kv_head_id: tl.constexpr,
    offs_m,
    offs_d: tl.constexpr,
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
    REL_MODE: tl.constexpr,
):
    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + batch_id * stride_kb
            + kv_head_id * stride_kh
            + offs_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k) * qk_scale_log2

        rel = offs_m[:, None] - offs_n[None, :]
        if REL_MODE == 0:
            bias = rel.to(tl.float32) * rel_slope_log2
        else:
            abs_rel = tl.abs(rel)
            bias = abs_rel.to(tl.float32) * rel_slope_log2
        qk = qk + bias

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        bounds_mask = offs_n[None, :] < N_CTX
        qk = tl.where(causal_mask & bounds_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask & bounds_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + batch_id * stride_vb
            + kv_head_id * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_rel_causal(
    Q,
    K,
    V,
    O,
    rel_slope: tl.constexpr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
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
    REL_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_id: tl.constexpr = off_bh // q_heads
    q_head_id: tl.constexpr = off_bh - batch_id * q_heads
    repeats: tl.constexpr = q_heads // kv_heads
    kv_head_id: tl.constexpr = q_head_id // repeats

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + batch_id * stride_qb
        + q_head_id * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale_log2: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)
    rel_slope_log2: tl.constexpr = rel_slope * 1.4426950408889634

    acc, l_i, m_i = _attn_fwd_inner_rel_causal(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale_log2,
        rel_slope_log2,
        batch_id,
        kv_head_id,
        offs_m,
        offs_d,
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
        REL_MODE,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O
        + batch_id * stride_ob
        + q_head_id * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _mode_to_int(mode):
    if mode == "signed_distance":
        return 0
    if mode == "absolute_distance":
        return 1
    raise KeyError(f"unsupported relative position mode {mode!r}")


def _pick_blocks(seq_len: int, head_dim: int):
    if head_dim <= 32:
        block_m = 16
        block_n = 32
    elif head_dim <= 64:
        block_m = 16
        block_n = 32
    else:
        block_m = 16
        block_n = 32
    return min(block_m, triton.next_power_of_2(seq_len)), min(block_n, triton.next_power_of_2(seq_len))


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    rel_slope = float(rel["slope"])
    rel_mode = _mode_to_int(rel["mode"])

    out = torch.empty_like(q)

    block_m, block_n = _pick_blocks(seq_len, head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_rel_causal[grid](
        q,
        k,
        v,
        out,
        rel_slope,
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
        REL_MODE=rel_mode,
        num_warps=4,
        num_stages=3,
    )

    return out
