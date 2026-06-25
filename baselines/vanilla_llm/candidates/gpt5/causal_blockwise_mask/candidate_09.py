import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_block_causal(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    base_k,
    base_v,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vd: tl.constexpr,
    start_m: tl.constexpr,
    N_CTX: tl.constexpr,
    MASK_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + base_k + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        same_block = (offs_m[:, None] // MASK_BLOCK) == (offs_n[None, :] // MASK_BLOCK)
        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & same_block & causal
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + base_v + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(tl.float32), v.to(tl.float32), acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _block_causal_attn_fwd(
    Q,
    K,
    V,
    O,
    H_Q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    N_CTX: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qt: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vt: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_ot: tl.constexpr,
    stride_od: tl.constexpr,
    MASK_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    off_b = off_bh // H_Q
    off_hq = off_bh - off_b * H_Q
    off_hkv = off_hq // GROUP_SIZE

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    base_q = off_b * stride_qb + off_hq * stride_qh
    base_k = off_b * stride_kb + off_hkv * stride_kh
    base_v = off_b * stride_vb + off_hkv * stride_vh
    base_o = off_b * stride_ob + off_hq * stride_oh

    q = tl.load(
        Q + base_q + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634

    m_i = tl.where(offs_m < N_CTX, -1.0e20, 0.0)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_block_causal(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        base_k,
        base_v,
        stride_kt,
        stride_kd,
        stride_vt,
        stride_vd,
        start_m,
        N_CTX,
        MASK_BLOCK,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        BLOCK_D,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + base_o + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    mask_block = int(params["mask"]["block_size"])
    group_size = q_heads // kv_heads

    output = torch.empty_like(q)

    block_m = min(16, seq_len)
    block_n = min(64, _next_power_of_2(seq_len))
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _block_causal_attn_fwd[grid](
        q,
        k,
        v,
        output,
        H_Q=q_heads,
        GROUP_SIZE=group_size,
        N_CTX=seq_len,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qt=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kt=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vt=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_ot=output.stride(2),
        stride_od=output.stride(3),
        MASK_BLOCK=mask_block,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
