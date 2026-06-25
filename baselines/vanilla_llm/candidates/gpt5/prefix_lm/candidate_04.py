import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    base_kv,
    offs_m,
    offs_d,
    qk_scale,
    prefix_length,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + base_kv + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )
        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        mask = ((offs_n[None, :] < prefix_length) | (offs_n[None, :] <= offs_m[:, None])) & (
            offs_n[None, :] < N_CTX
        ) & (offs_m[:, None] < N_CTX)
        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + base_kv + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )
        acc = tl.dot(p, v, acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _prefix_lm_attn_fwd(
    Q,
    K,
    V,
    O,
    sm_scale,
    prefix_length,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // H_Q
    off_qh = off_bh - off_b * H_Q
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    base_q = ((off_b * H_Q + off_qh) * N_CTX * HEAD_DIM).to(tl.int64)
    base_kv = ((off_b * H_KV + off_kvh) * N_CTX * HEAD_DIM).to(tl.int64)

    q = tl.load(
        Q + base_q + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634

    acc, l_i, m_i = _prefix_lm_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        base_kv,
        offs_m,
        offs_d,
        qk_scale,
        prefix_length,
        N_CTX,
        HEAD_DIM,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + base_q + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = min(16, seq_len)
    block_n = min(32, seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_lm_attn_fwd[grid](
        q,
        k,
        v,
        output,
        sm_scale,
        prefix_length,
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        GROUP_SIZE=q_heads // kv_heads,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
