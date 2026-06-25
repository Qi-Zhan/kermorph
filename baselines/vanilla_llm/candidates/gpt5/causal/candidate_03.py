import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_kernel(
    Q, K, V, O,
    sm_scale: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((batch_id * Q_HEADS + q_head) * N_CTX) * HEAD_DIM
    k_base = ((batch_id * KV_HEADS + kv_head) * N_CTX) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    ).to(tl.float32)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + k_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale

        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < N_CTX) & (offs_m[:, None] < N_CTX)
        qk = tl.where(causal_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        v = tl.load(
            V + v_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=offs_m[:, None] < N_CTX,
    )


def _choose_block_n(seq_len: int) -> int:
    if seq_len <= 16:
        return 16
    if seq_len <= 32:
        return 32
    return 64


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    o = torch.empty_like(q)

    block_m = 16
    block_n = _choose_block_n(seq_len)
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_attn_fwd_kernel[grid](
        q, k, v, o,
        sm_scale=sm_scale,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4 if head_dim <= 64 else 8,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
