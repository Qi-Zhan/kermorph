import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP32_INPUT: tl.constexpr,
    BF16_INPUT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    if Q_HEADS == KV_HEADS:
        kv_head = q_head
    else:
        repeats: tl.constexpr = Q_HEADS // KV_HEADS
        kv_head = q_head // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((batch_id * Q_HEADS + q_head) * N_CTX) * HEAD_DIM
    kv_base = ((batch_id * KV_HEADS + kv_head) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX),
        other=0.0,
    )

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_block = offs_m // BLOCK_SIZE

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + kv_base + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=(offs_n[None, :] < N_CTX),
            other=0.0,
        )

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        k_block = offs_n // BLOCK_SIZE
        mask = (
            (offs_m[:, None] < N_CTX)
            & (offs_n[None, :] < N_CTX)
            & (q_block[:, None] == k_block[None, :])
            & (offs_n[None, :] <= offs_m[:, None])
        )

        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX),
            other=0.0,
        )

        if FP32_INPUT:
            p_dot = p
        elif BF16_INPUT:
            p_dot = p.to(tl.bfloat16)
        else:
            p_dot = p.to(tl.float16)

        acc = tl.dot(p_dot, v, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX),
    )


def _pick_block_n(seq_len: int, head_dim: int) -> int:
    if head_dim >= 128:
        return 64
    if seq_len <= 32:
        return 32
    return 64


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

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

    block_size = int(params["mask"]["block_size"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = _pick_block_n(seq_len, head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _blockwise_causal_attn_fwd[grid](
        q,
        k,
        v,
        out,
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FP32_INPUT=q.dtype is torch.float32,
        BF16_INPUT=q.dtype is torch.bfloat16,
        num_warps=4,
        num_stages=3,
    )

    return out
