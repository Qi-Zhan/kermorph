import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_kernel(
    Q, K, V, O,
    B: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    qk_scale: tl.constexpr,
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
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // H_Q
    off_hq = off_bh - off_b * H_Q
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
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    qk_scale_log2 = qk_scale * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * stride_kb
            + off_hkv * stride_kh
            + cur_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k = tl.load(k_ptrs, mask=(cur_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale_log2

        causal_mask = cur_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (cur_n[None, :] < N_CTX) & causal_mask
        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + off_b * stride_vb
            + off_hkv * stride_vh
            + cur_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
        l_i = l_i * alpha + l_ij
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
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if kv_heads != q_heads:
        if q_heads % kv_heads != 0:
            raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
        group_size = q_heads // kv_heads
    else:
        group_size = 1

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if block_d < 16:
        block_d = 16

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_attn_fwd_kernel[grid](
        q, k, v, output,
        B=batch,
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        qk_scale=sm_scale,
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
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_on=output.stride(2),
        stride_od=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
