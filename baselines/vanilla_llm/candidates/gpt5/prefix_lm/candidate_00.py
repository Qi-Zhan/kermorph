import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_prefix_lm(
    Q, K, V, O, M,
    Z: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_z = off_hz // QH
    off_qh = off_hz - off_z * QH
    GROUP_SIZE: tl.constexpr = QH // KVH
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((off_z * QH + off_qh) * N_CTX) * HEAD_DIM
    kv_base = ((off_z * KVH + off_kvh) * N_CTX) * HEAD_DIM
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k = tl.load(
            K + kv_base + cur_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=cur_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k), input_precision="ieee")

        prefix_mask = cur_n[None, :] < PREFIX_LEN
        causal_mask = cur_n[None, :] <= offs_m[:, None]
        valid_mask = (cur_n[None, :] < N_CTX) & (prefix_mask | causal_mask)
        qk = tl.where(valid_mask, qk, -1.0e20)

        qk_scaled = qk * qk_scale
        m_ij = tl.maximum(m_i, tl.max(qk_scaled, axis=1))
        p = tl.math.exp2(qk_scaled - m_ij[:, None])

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + cur_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=cur_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(DOT_DTYPE), v, acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    m_i = m_i + tl.math.log2(l_i)

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )
    tl.store(
        M + off_hz * N_CTX + offs_m,
        m_i,
        mask=offs_m < N_CTX,
    )


def _dot_dtype_for(x: torch.Tensor):
    if x.dtype is torch.float32:
        return tl.float32
    if x.dtype is torch.bfloat16:
        return tl.bfloat16
    return tl.float16


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = 16
    block_n = 32
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_prefix_lm[grid](
        q, k, v, output, m_buffer,
        Z=batch,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        PREFIX_LEN=prefix_length,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        DOT_DTYPE=_dot_dtype_for(q),
        num_warps=4,
        num_stages=3,
    )

    return output
