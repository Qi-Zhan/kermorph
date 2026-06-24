import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    QH: tl.constexpr, KVH: tl.constexpr,
    N_CTX: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    repeats: tl.constexpr = QH // KVH
    kvh = qh // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + b * q_stride_b + qh * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = K + b * k_stride_b + kvh * k_stride_h + cur_n[None, :] * k_stride_n + offs_d[:, None] * k_stride_d
        v_ptrs = V + b * v_stride_b + kvh * v_stride_h + cur_n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d

        k = tl.load(k_ptrs, mask=cur_n[None, :] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=cur_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        same_block = (offs_m[:, None] // BLOCK_SIZE) == (cur_n[None, :] // BLOCK_SIZE)
        causal = cur_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (cur_n[None, :] < N_CTX) & same_block & causal

        qk_masked = tl.where(valid, qk, -3.4028234663852886e38)
        row_max = tl.max(qk_masked, axis=1)
        has_valid = row_max > -1.0e30

        m_ij = tl.maximum(m_i, row_max)
        alpha = tl.where(has_valid, tl.math.exp2(m_i - m_ij), 1.0)

        p = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v, input_precision="ieee")
        l_i = l_i * alpha + l_ij
        m_i = tl.where(has_valid, m_ij, m_i)

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / denom[:, None]

    o_ptrs = O + b * o_stride_b + qh * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    block_size = int(params["mask"]["block_size"])

    o = torch.empty_like(q)

    block_m = 16
    block_n = max(16, min(64, _next_power_of_2(seq_len)))
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, o,
        QH=q_heads, KVH=kv_heads,
        N_CTX=seq_len, HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        q_stride_b=q.stride(0), q_stride_h=q.stride(1), q_stride_n=q.stride(2), q_stride_d=q.stride(3),
        k_stride_b=k.stride(0), k_stride_h=k.stride(1), k_stride_n=k.stride(2), k_stride_d=k.stride(3),
        v_stride_b=v.stride(0), v_stride_h=v.stride(1), v_stride_n=v.stride(2), v_stride_d=v.stride(3),
        o_stride_b=o.stride(0), o_stride_h=o.stride(1), o_stride_n=o.stride(2), o_stride_d=o.stride(3),
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return o
