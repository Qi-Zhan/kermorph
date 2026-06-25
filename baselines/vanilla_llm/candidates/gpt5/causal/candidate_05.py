import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd(
    Q, K, V, O,
    sm_scale,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((off_b * Q_HEADS + off_qh) * N_CTX) * HEAD_DIM
    k_base = ((off_b * KV_HEADS + off_kvh) * N_CTX) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    qk_scale = sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k = tl.load(
            K + k_base + curr_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=curr_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k)

        causal = curr_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & causal
        qk = tl.where(valid, qk, -3.4028234663852886e38)

        qk = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v = tl.load(
            V + v_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=curr_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(tl.float32), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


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

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if head_dim >= 64:
        block_m = 16
        block_n = 64
    if head_dim >= 128:
        block_m = 16
        block_n = 64

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_attn_fwd[grid](
        q, k, v, output,
        sm_scale,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
