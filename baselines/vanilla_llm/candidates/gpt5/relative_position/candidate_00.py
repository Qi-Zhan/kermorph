import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_causal_rel(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale: tl.constexpr,
    rel_slope: tl.constexpr,
    rel_mode: tl.constexpr,
    b: tl.constexpr,
    kv_h: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    offs_m,
    offs_d,
    k_stride_z: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_n: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_z: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_n: tl.constexpr,
    v_stride_d: tl.constexpr,
):
    rcp_ln2: tl.constexpr = 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + b * k_stride_z
            + kv_h * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

        rel = offs_m[:, None] - offs_n[None, :]
        if rel_mode == 0:
            bias = rel_slope * rel
        else:
            bias = rel_slope * tl.abs(rel)
        qk += bias.to(tl.float32)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal_mask
        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        qk_log2 = qk * rcp_ln2
        m_ij = tl.maximum(m_i, tl.max(qk_log2, axis=1))
        p = tl.math.exp2(qk_log2 - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc *= alpha[:, None]

        v = tl.load(
            V
            + b * v_stride_z
            + kv_h * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_rel_kernel(
    Q,
    K,
    V,
    O,
    q_stride_z: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_n: tl.constexpr,
    q_stride_d: tl.constexpr,
    k_stride_z: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_n: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_z: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_n: tl.constexpr,
    v_stride_d: tl.constexpr,
    o_stride_z: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_n: tl.constexpr,
    o_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REL_SLOPE: tl.constexpr,
    REL_MODE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    b: tl.constexpr = off_hz // Q_HEADS
    q_h: tl.constexpr = off_hz % Q_HEADS
    kv_h: tl.constexpr = q_h // (Q_HEADS // KV_HEADS)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + b * q_stride_z
        + q_h * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    qk_scale: tl.constexpr = 1.0 / tl.sqrt(HEAD_DIM + 0.0)

    acc, l_i, m_i = _attn_fwd_inner_causal_rel(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        REL_SLOPE,
        REL_MODE,
        b,
        kv_h,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        offs_m,
        offs_d,
        k_stride_z,
        k_stride_h,
        k_stride_n,
        k_stride_d,
        v_stride_z,
        v_stride_h,
        v_stride_n,
        v_stride_d,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O
        + b * o_stride_z
        + q_h * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _get_relative_position_params(params):
    rel = params["score"]["relative_position"]
    slope = float(rel["slope"])
    mode = rel["mode"]
    if mode == "signed_distance":
        mode_id = 0
    elif mode == "absolute_distance":
        mode_id = 1
    else:
        raise KeyError(f"unsupported relative position mode {mode!r}")
    return slope, mode_id


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise ValueError("generated_kernel expects CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel_slope, rel_mode = _get_relative_position_params(params)

    out = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 64 else 64
    num_warps = 4

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _attn_fwd_causal_rel_kernel[grid](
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
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        REL_SLOPE=rel_slope,
        REL_MODE=rel_mode,
        num_warps=num_warps,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
