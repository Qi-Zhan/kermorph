import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_attn_fwd(
    Q, K, V, O, M,
    sm_scale,
    B: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_z = off_hz // H_Q
    off_h = off_hz - off_z * H_Q

    GROUP: tl.constexpr = H_Q // H_KV
    off_kvh = off_h // GROUP

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((off_z * H_Q + off_h) * N_CTX) * HEAD_DIM
    kv_base = ((off_z * H_KV + off_kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    qk_scale = sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    # Causal attention only needs keys up to the last query token in this block.
    hi = tl.minimum(N_CTX, (start_m + 1) * BLOCK_M)

    for start_n in tl.range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        causal_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] < N_CTX)
        qk = tl.where(causal_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(causal_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    m_i = m_i + tl.math.log2(l_i)

    o_base = q_base
    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )
    tl.store(M + off_hz * N_CTX + offs_m, m_i, mask=offs_m < N_CTX)


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_attn_fwd[grid](
        q,
        k,
        v,
        output,
        m_buffer,
        sm_scale,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        block_d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
