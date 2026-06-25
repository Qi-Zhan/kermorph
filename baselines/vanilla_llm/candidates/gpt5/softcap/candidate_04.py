import math
import torch
import triton
import triton.language as tl


@triton.jit
def _softcapped_causal_attn_fwd(
    Q, K, V, O,
    SOFTCAP: tl.constexpr,
    SCALE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_t: tl.constexpr,
    q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_t: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_t: tl.constexpr,
    v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_t: tl.constexpr,
    o_stride_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP32_INPUT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // Q_HEADS
    qh = pid_bh - b * Q_HEADS
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + b * q_stride_b
        + qh * q_stride_h
        + offs_m[:, None] * q_stride_t
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    log2e: tl.constexpr = 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + b * k_stride_b
            + kvh * k_stride_h
            + offs_n[None, :] * k_stride_t
            + offs_d[:, None] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * SCALE

        # Target semantic change vs. source: apply score softcap before masking/softmax.
        # tanh(x) = 2 * sigmoid(2x) - 1
        qk = SOFTCAP * (2.0 * tl.sigmoid((2.0 / SOFTCAP) * qk) - 1.0)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal_mask
        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2((qk - m_ij[:, None]) * log2e)
        alpha = tl.exp2((m_i - m_ij) * log2e)

        v_ptrs = (
            V
            + b * v_stride_b
            + kvh * v_stride_h
            + offs_n[:, None] * v_stride_t
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        acc = acc * alpha[:, None]
        if FP32_INPUT:
            acc = tl.dot(p, v, acc)
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        O
        + b * o_stride_b
        + qh * o_stride_h
        + offs_m[:, None] * o_stride_t
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise ValueError("generated_kernel expects CUDA tensors")

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    group_size = q_heads // kv_heads
    softcap = float(params["score"]["softcap"])
    scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = min(16, _next_power_of_2(seq_len))
    block_n = min(32, _next_power_of_2(seq_len))

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _softcapped_causal_attn_fwd[grid](
        q, k, v, output,
        SOFTCAP=softcap,
        SCALE=scale,
        GROUP_SIZE=group_size,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        q_stride_b=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_t=q.stride(2),
        q_stride_d=q.stride(3),
        k_stride_b=k.stride(0),
        k_stride_h=k.stride(1),
        k_stride_t=k.stride(2),
        k_stride_d=k.stride(3),
        v_stride_b=v.stride(0),
        v_stride_h=v.stride(1),
        v_stride_t=v.stride(2),
        v_stride_d=v.stride(3),
        o_stride_b=output.stride(0),
        o_stride_h=output.stride(1),
        o_stride_t=output.stride(2),
        o_stride_d=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FP32_INPUT=(q.dtype is torch.float32),
        num_warps=4,
        num_stages=3,
    )

    return output
