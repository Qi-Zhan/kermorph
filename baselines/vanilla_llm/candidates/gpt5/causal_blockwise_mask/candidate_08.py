import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // HQ
    hq = pid_bh - b * HQ
    repeats: tl.constexpr = HQ // HKV
    hkv = hq // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((b * HQ + hq) * N_CTX) * HEAD_DIM
    kv_base = ((b * HKV + hkv) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    ).to(tl.float32)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + kv_base + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k) * qk_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        same_block = (offs_n[None, :] // BLOCK_SIZE) == (offs_m[:, None] // BLOCK_SIZE)
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal & same_block
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p, v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]
    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = q.shape[0]
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    seq_len = q.shape[2]
    head_dim = q.shape[3]

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    block_size = int(params["mask"]["block_size"])
    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len < block_m:
        block_m = triton.next_power_of_2(seq_len)
    if seq_len < block_n:
        block_n = triton.next_power_of_2(seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, output,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
