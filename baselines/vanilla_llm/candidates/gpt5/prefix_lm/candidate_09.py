import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd(
    Q, K, V, O,
    BATCH: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    hq = pid_bh - b * QH
    GROUP: tl.constexpr = QH // KVH
    hkv = hq // GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((b * QH + hq) * N_CTX) * HEAD_DIM
    k_base = ((b * KVH + hkv) * N_CTX) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.full([BLOCK_M], 0.0, tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k = tl.load(
            K + k_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale

        prefix_mask = curr_n[None, :] < PREFIX_LEN
        causal_mask = curr_n[None, :] <= offs_m[:, None]
        mask = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & (prefix_mask | causal_mask)
        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            V + v_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len >= 128:
        block_m = 32
        block_n = 64

    block_m = min(block_m, triton.next_power_of_2(seq_len))
    block_n = min(block_n, triton.next_power_of_2(seq_len))
    block_d = max(16, _next_power_of_2(head_dim))

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_lm_attn_fwd[grid](
        q, k, v, out,
        BATCH=batch,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        PREFIX_LEN=prefix_length,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
