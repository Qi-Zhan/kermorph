import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_causal_relpos(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    rel_slope: tl.constexpr,
    rel_mode: tl.constexpr,  # 0 = signed_distance, 1 = absolute_distance
    B: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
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
    off_b = tl.program_id(1)
    off_hq = tl.program_id(2)
    off_hkv = off_hq // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * stride_qb
        + off_hq * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634
    bias_scale: tl.constexpr = rel_slope * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * stride_kb
            + off_hkv * stride_kh
            + curr_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        v_ptrs = (
            V
            + off_b * stride_vb
            + off_hkv * stride_vh
            + curr_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(
            k_ptrs,
            mask=(offs_d[:, None] < HEAD_DIM) & (curr_n[None, :] < N_CTX),
            other=0.0,
        )
        v = tl.load(
            v_ptrs,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        rel = offs_m[:, None] - curr_n[None, :]
        if rel_mode == 1:
            rel = tl.abs(rel)
        qk += rel.to(tl.float32) * bias_scale

        causal_mask = curr_n[None, :] <= offs_m[:, None]
        bounds_mask = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX)
        mask = causal_mask & bounds_mask
        qk = tl.where(mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * stride_ob
        + off_hq * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq_len, head_dim]")

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, v batch dimensions must match")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, v sequence dimensions must match")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, v head dimensions must match")
    if int(v.shape[1]) != kv_heads:
        raise ValueError("k and v head counts must match")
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

    o = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    if block_d < 16:
        block_d = 16

    block_m = 16
    block_n = 32
    if seq_len <= 16:
        block_n = 16
    elif seq_len <= 32:
        block_n = 32
    else:
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch, q_heads)

    _attn_fwd_causal_relpos[grid](
        q, k, v, o,
        sm_scale=1.0 / math.sqrt(head_dim),
        rel_slope=slope,
        rel_mode=rel_mode,
        B=batch,
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        GROUP_SIZE=q_heads // kv_heads,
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
