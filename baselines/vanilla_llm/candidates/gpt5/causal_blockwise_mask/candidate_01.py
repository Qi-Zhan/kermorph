import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    BLOCK_SIZE_MASK: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_STRIDE_B: tl.constexpr,
    Q_STRIDE_H: tl.constexpr,
    Q_STRIDE_N: tl.constexpr,
    Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr,
    K_STRIDE_H: tl.constexpr,
    K_STRIDE_N: tl.constexpr,
    K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr,
    V_STRIDE_H: tl.constexpr,
    V_STRIDE_N: tl.constexpr,
    V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr,
    O_STRIDE_H: tl.constexpr,
    O_STRIDE_N: tl.constexpr,
    O_STRIDE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // Q_HEADS
    qh = pid_bh - b * Q_HEADS

    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kvh = qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + b * Q_STRIDE_B
        + qh * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    q_block = offs_m // BLOCK_SIZE_MASK

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + b * K_STRIDE_B
            + kvh * K_STRIDE_H
            + offs_n[None, :] * K_STRIDE_N
            + offs_d[:, None] * K_STRIDE_D
        )
        k = tl.load(k_ptrs, mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        same_block = q_block[:, None] == (offs_n[None, :] // BLOCK_SIZE_MASK)
        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & same_block & causal

        qk = tl.where(valid, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + b * V_STRIDE_B
            + kvh * V_STRIDE_H
            + offs_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + b * O_STRIDE_B
        + qh * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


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

    block_size = int(params["mask"]["block_size"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    block_m = 16
    block_n = 64

    if head_dim >= 128:
        block_m = 16
        block_n = 32
    if seq_len <= 16:
        block_m = 8
        block_n = 16
    elif seq_len <= 32:
        block_m = 16
        block_n = 32

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, output,
        sm_scale=sm_scale,
        BLOCK_SIZE_MASK=block_size,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        Q_STRIDE_B=q.stride(0),
        Q_STRIDE_H=q.stride(1),
        Q_STRIDE_N=q.stride(2),
        Q_STRIDE_D=q.stride(3),
        K_STRIDE_B=k.stride(0),
        K_STRIDE_H=k.stride(1),
        K_STRIDE_N=k.stride(2),
        K_STRIDE_D=k.stride(3),
        V_STRIDE_B=v.stride(0),
        V_STRIDE_H=v.stride(1),
        V_STRIDE_N=v.stride(2),
        V_STRIDE_D=v.stride(3),
        O_STRIDE_B=output.stride(0),
        O_STRIDE_H=output.stride(1),
        O_STRIDE_N=output.stride(2),
        O_STRIDE_D=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
