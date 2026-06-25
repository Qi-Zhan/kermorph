import math
import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_approx(x):
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1), evaluated in base-2.
    # Clamp to avoid overflow while preserving saturation.
    x = tl.maximum(tl.minimum(x, 10.0), -10.0)
    e = tl.exp2((2.0 * 1.4426950408889634) * x)
    return (e - 1.0) / (e + 1.0)


@triton.jit
def _softcap_causal_attn_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale: tl.constexpr,
    log2e: tl.constexpr,
    softcap: tl.constexpr,
    b: tl.constexpr,
    hkv: tl.constexpr,
    q_start,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
):
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    for start_n in tl.range(0, N_K, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + b * stride_kb
            + hkv * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd,
            mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * qk_scale
        qk = softcap * _tanh_approx(qk / softcap)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        bounds_mask = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_K)
        qk = tl.where(causal_mask & bounds_mask, qk * log2e, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + b * stride_vb
            + hkv * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _softcap_causal_attn_fwd(
    Q,
    K,
    V,
    O,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    qk_scale: tl.constexpr,
    softcap: tl.constexpr,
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

    b = pid_bh // H_Q
    hq = pid_bh - b * H_Q
    group_size: tl.constexpr = H_Q // H_KV
    hkv = hq // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q
        + b * stride_qb
        + hq * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    acc, l_i, m_i = _softcap_causal_attn_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        1.4426950408889634,
        softcap,
        b,
        hkv,
        pid_m * BLOCK_M,
        N_Q,
        N_K,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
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

    tl.store(
        O
        + b * stride_ob
        + hq * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        acc,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")
    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of KV heads")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        raise ValueError("q, k, and v must have the same head dimension")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    n_q = int(q.shape[2])
    n_k = int(k.shape[2])
    head_dim = int(q.shape[3])

    out = torch.empty_like(q)

    softcap = float(params["score"]["softcap"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if block_d < 16:
        block_d = 16

    num_warps = 4
    if head_dim >= 128:
        num_warps = 8

    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _softcap_causal_attn_fwd[grid](
        q,
        k,
        v,
        out,
        N_Q=n_q,
        N_K=n_k,
        H_Q=q_heads,
        H_KV=kv_heads,
        HEAD_DIM=head_dim,
        qk_scale=sm_scale,
        softcap=softcap,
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
        stride_ob=out.stride(0),
        stride_oh=out.stride(1),
        stride_on=out.stride(2),
        stride_od=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return out
