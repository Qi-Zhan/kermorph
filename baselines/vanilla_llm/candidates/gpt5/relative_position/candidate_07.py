import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_causal_rel_gqa(
    Q, K, V, O,
    slope: tl.constexpr,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    IS_ABS: tl.constexpr,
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
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_b = pid_bh // HQ
    off_hq = pid_bh - off_b * HQ
    off_hkv = off_hq // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * stride_qb
        + off_hq * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    scale_log2: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)
    bias_log2_slope: tl.constexpr = slope * 1.4426950408889634

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * stride_kb
            + off_hkv * stride_kh
            + cur_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k = tl.load(k_ptrs, mask=(cur_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * scale_log2

        rel = offs_m[:, None] - cur_n[None, :]
        if IS_ABS:
            rel = tl.abs(rel)
        qk += rel.to(tl.float32) * bias_log2_slope

        causal = cur_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (cur_n[None, :] < N_CTX) & causal
        qk = tl.where(valid, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(m_i == -3.4028234663852886e38, 0.0, alpha)

        v_ptrs = (
            V
            + off_b * stride_vb
            + off_hkv * stride_vh
            + cur_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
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
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq_len, head_dim]")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, v batch dimensions must match")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, v sequence lengths must match")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, v head dimensions must match")
    if int(v.shape[1]) != kv_heads:
        raise ValueError("k and v head counts must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    mode = rel["mode"]
    if mode == "signed_distance":
        is_abs = False
    elif mode == "absolute_distance":
        is_abs = True
    else:
        raise KeyError(f"unsupported relative position mode {mode!r}")
    slope = float(rel["slope"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    # Keep the dot dimensions in Triton's efficient/supported range for the benchmark shapes.
    if block_d < 16:
        block_d = 16

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _attn_fwd_causal_rel_gqa[grid](
        q, k, v, out,
        slope,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        q_heads // kv_heads,
        is_abs,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
