import math
import torch
import triton
import triton.language as tl


@triton.jit
def _softcap_tanh(x, cap: tl.constexpr):
    # tanh(x / cap) implemented with exp2 for broad Triton compatibility:
    # tanh(y) = 2 / (1 + exp(-2y)) - 1
    y = x / cap
    e = tl.exp2((-2.0 * 1.4426950408889634) * y)
    return cap * (2.0 / (1.0 + e) - 1.0)


@triton.jit
def _causal_softcap_attn_fwd(
    Q,
    K,
    V,
    O,
    sm_scale: tl.constexpr,
    softcap: tl.constexpr,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qm: tl.constexpr,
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
    stride_om: tl.constexpr,
    stride_od: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // HQ
    hq = pid_bh - b * HQ
    repeat = HQ // HKV
    hkv = hq // repeat

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + b * stride_qb
        + hq * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < NQ), other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale_log2: tl.constexpr = sm_scale * 1.4426950408889634

    for start_n in range(0, NK, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + b * stride_kb
            + hkv * stride_kh
            + offs_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k = tl.load(k_ptrs, mask=(offs_n[None, :] < NK), other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * sm_scale
        qk = _softcap_tanh(qk, softcap)
        qk = qk * 1.4426950408889634

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        bounds_mask = (offs_m[:, None] < NQ) & (offs_n[None, :] < NK)
        mask = causal_mask & bounds_mask
        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + b * stride_vb
            + hkv * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < NK), other=0.0)

        acc = tl.dot(p.to(V.dtype.element_ty), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + b * stride_ob
        + hq * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < NQ))


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_q = int(q.shape[2])
    seq_k = int(k.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    if head_dim <= 16:
        block_m = 16
        block_n = 32
    elif head_dim <= 64:
        block_m = 16
        block_n = 64
    else:
        block_m = 16
        block_n = 64

    grid = (triton.cdiv(seq_q, block_m), batch * q_heads)

    _causal_softcap_attn_fwd[grid](
        q,
        k,
        v,
        out,
        sm_scale=sm_scale,
        softcap=softcap,
        B=batch,
        HQ=q_heads,
        HKV=kv_heads,
        NQ=seq_q,
        NK=seq_k,
        HEAD_DIM=head_dim,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qm=q.stride(2),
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
        stride_om=out.stride(2),
        stride_od=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out
