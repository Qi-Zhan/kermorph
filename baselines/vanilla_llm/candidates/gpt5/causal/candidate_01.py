import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    base_kv: tl.constexpr,
    stride_tok: tl.constexpr,
    stride_d: tl.constexpr,
    offs_m,
    offs_d,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k = tl.load(
            K + base_kv + curr_n[:, None] * stride_tok + offs_d[None, :] * stride_d,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k))

        causal_mask = curr_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & causal_mask
        qk = tl.where(valid_mask, qk, -1.0e20)

        qk_scaled = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk_scaled, axis=1))
        p = tl.math.exp2(qk_scaled - m_ij[:, None])

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + base_kv + curr_n[:, None] * stride_tok + offs_d[None, :] * stride_d,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _causal_attn_fwd(
    Q,
    K,
    V,
    O,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // H_Q
    off_hq = off_bh - off_b * H_Q

    REPEATS: tl.constexpr = H_Q // H_KV
    off_hkv = off_hq // REPEATS

    stride_d: tl.constexpr = 1
    stride_tok: tl.constexpr = HEAD_DIM
    stride_head: tl.constexpr = N_CTX * HEAD_DIM
    stride_batch_q: tl.constexpr = H_Q * N_CTX * HEAD_DIM
    stride_batch_kv: tl.constexpr = H_KV * N_CTX * HEAD_DIM

    base_q: tl.constexpr = 0
    base_o: tl.constexpr = 0
    base_kv: tl.constexpr = 0

    base_q = off_b * stride_batch_q + off_hq * stride_head
    base_o = base_q
    base_kv = off_b * stride_batch_kv + off_hkv * stride_head

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q + base_q + offs_m[:, None] * stride_tok + offs_d[None, :] * stride_d,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    acc, l_i, m_i = _causal_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        base_kv,
        stride_tok,
        stride_d,
        offs_m,
        offs_d,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + base_o + offs_m[:, None] * stride_tok + offs_d[None, :] * stride_d,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    output = torch.empty_like(q)

    block_m = min(8, seq_len)
    block_n = min(8, seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_attn_fwd[grid](
        q,
        k,
        v,
        output,
        H_Q=q_heads,
        H_KV=kv_heads,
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
