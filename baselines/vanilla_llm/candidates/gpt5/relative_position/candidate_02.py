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
    batch_id,
    q_head_id,
    kv_head_id,
    start_m,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MODE: tl.constexpr,  # 0: signed_distance, 1: absolute_distance
    stride_k_b: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_n: tl.constexpr,
    stride_k_d: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_n: tl.constexpr,
    stride_v_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_base = tl.arange(0, BLOCK_N)

    k_batch_head_base = K + batch_id * stride_k_b + kv_head_id * stride_k_h
    v_batch_head_base = V + batch_id * stride_v_b + kv_head_id * stride_v_h

    for start_n in tl.range(0, N_K, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            k_batch_head_base + offs_n[None, :] * stride_k_n + offs_d[:, None] * stride_k_d,
            mask=offs_n[None, :] < N_K,
            other=0.0,
        )
        qk = tl.dot(q, k)

        # Convert the full additive score to base-2 log space:
        #   (q @ k) / sqrt(d) + relative_position_bias
        # source kernel already uses exp2, so qk_scale and slope are pre-multiplied by 1/log(2).
        scores = qk * qk_scale_log2

        rel = offs_m[:, None] - offs_n[None, :]
        if MODE == 0:
            bias = rel_slope_log2 * rel
        else:
            bias = rel_slope_log2 * tl.abs(rel)
        scores += bias

        # Target semantics add a causal mask after the relative-position bias.
        valid = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_K) & (offs_n[None, :] <= offs_m[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            v_batch_head_base + offs_n[:, None] * stride_v_n + offs_d[None, :] * stride_v_d,
            mask=offs_n[:, None] < N_K,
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
    qk_scale_log2,
    rel_slope_log2,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MODE: tl.constexpr,
    stride_q_b: tl.constexpr,
    stride_q_h: tl.constexpr,
    stride_q_n: tl.constexpr,
    stride_q_d: tl.constexpr,
    stride_k_b: tl.constexpr,
    stride_k_h: tl.constexpr,
    stride_k_n: tl.constexpr,
    stride_k_d: tl.constexpr,
    stride_v_b: tl.constexpr,
    stride_v_h: tl.constexpr,
    stride_v_n: tl.constexpr,
    stride_v_d: tl.constexpr,
    stride_o_b: tl.constexpr,
    stride_o_h: tl.constexpr,
    stride_o_n: tl.constexpr,
    stride_o_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    batch_id = off_bh // Q_HEADS
    q_head_id = off_bh - batch_id * Q_HEADS

    # Implements reference repeat_interleave of KV heads over Q heads.
    # q_head -> q_head // (Q_HEADS / KV_HEADS), written without runtime division by a non-constexpr.
    kv_head_id = (q_head_id * KV_HEADS) // Q_HEADS

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + batch_id * stride_q_b
        + q_head_id * stride_q_h
        + offs_m[:, None] * stride_q_n
        + offs_d[None, :] * stride_q_d,
        mask=offs_m[:, None] < N_Q,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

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
        q_head_id,
        kv_head_id,
        start_m,
        N_Q,
        N_K,
        HEAD_DIM,
        MODE,
        stride_k_b,
        stride_k_h,
        stride_k_n,
        stride_k_d,
        stride_v_b,
        stride_v_h,
        stride_v_n,
        stride_v_d,
        BLOCK_M,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O
        + batch_id * stride_o_b
        + q_head_id * stride_o_h
        + offs_m[:, None] * stride_o_n
        + offs_d[None, :] * stride_o_d,
        acc,
        mask=offs_m[:, None] < N_Q,
    )


def _select_block_sizes(seq_q: int, seq_k: int, head_dim: int):
    # Keep the source FlashAttention tiled structure while using conservative blocks
    # that work well for the small/medium benchmark shapes and arbitrary sequence tails.
    if head_dim <= 32:
        block_m = 32
        block_n = 32
    elif head_dim <= 64:
        block_m = 32
        block_n = 64
    else:
        block_m = 16
        block_n = 64
    return min(block_m, triton.next_power_of_2(seq_q)), min(block_n, triton.next_power_of_2(seq_k))


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel expects CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, n_q, head_dim = q.shape
    k_batch, kv_heads, n_k, k_head_dim = k.shape
    v_batch, v_heads, v_n, v_head_dim = v.shape

    if batch != k_batch or batch != v_batch:
        raise ValueError("q, k, and v must have the same batch size")
    if kv_heads != v_heads:
        raise ValueError("k and v must have the same number of heads")
    if n_k != v_n:
        raise ValueError("k and v must have the same sequence length")
    if head_dim != k_head_dim or head_dim != v_head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params.get("score", {}).get("relative_position", {})
    slope = float(rel.get("slope", 0.0))
    mode_name = rel.get("mode", "signed_distance")
    if mode_name == "signed_distance":
        mode = 0
    elif mode_name == "absolute_distance":
        mode = 1
    else:
        raise KeyError(f"unsupported relative position mode {mode_name!r}")

    out = torch.empty_like(q)

    scale = 1.0 / math.sqrt(head_dim)
    rcp_ln2 = 1.4426950408889634
    qk_scale_log2 = scale * rcp_ln2
    rel_slope_log2 = slope * rcp_ln2

    block_m, block_n = _select_block_sizes(n_q, n_k, head_dim)
    grid = (triton.cdiv(n_q, block_m), batch * q_heads, 1)

    _attn_fwd_rel_causal[grid](
        q,
        k,
        v,
        out,
        qk_scale_log2,
        rel_slope_log2,
        N_Q=n_q,
        N_K=n_k,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        MODE=mode,
        stride_q_b=q.stride(0),
        stride_q_h=q.stride(1),
        stride_q_n=q.stride(2),
        stride_q_d=q.stride(3),
        stride_k_b=k.stride(0),
        stride_k_h=k.stride(1),
        stride_k_n=k.stride(2),
        stride_k_d=k.stride(3),
        stride_v_b=v.stride(0),
        stride_v_h=v.stride(1),
        stride_v_n=v.stride(2),
        stride_v_d=v.stride(3),
        stride_o_b=out.stride(0),
        stride_o_h=out.stride(1),
        stride_o_n=out.stride(2),
        stride_o_d=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out


# Compatibility alias for harnesses that still look for the original source entry point.
def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
