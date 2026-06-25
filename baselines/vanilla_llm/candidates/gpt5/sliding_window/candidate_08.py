import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_window_attn_fwd(
    Q, K, V, O,
    N_CTX: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SQ_B: tl.constexpr, SQ_H: tl.constexpr, SQ_N: tl.constexpr, SQ_D: tl.constexpr,
    SK_B: tl.constexpr, SK_H: tl.constexpr, SK_N: tl.constexpr, SK_D: tl.constexpr,
    SV_B: tl.constexpr, SV_H: tl.constexpr, SV_N: tl.constexpr, SV_D: tl.constexpr,
    SO_B: tl.constexpr, SO_H: tl.constexpr, SO_N: tl.constexpr, SO_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head_id = pid_bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q + batch_id * SQ_B + q_head_id * SQ_H
    k_base = K + batch_id * SK_B + kv_head_id * SK_H
    v_base = V + batch_id * SV_B + kv_head_id * SV_H
    o_base = O + batch_id * SO_B + q_head_id * SO_H

    q = tl.load(
        q_base + offs_m[:, None] * SQ_N + offs_d[None, :] * SQ_D,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    lo = pid_m * BLOCK_M - WINDOW_SIZE + 1
    lo = tl.maximum(lo, 0)
    lo = (lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum(N_CTX, (pid_m + 1) * BLOCK_M)

    for start_n in tl.range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            k_base + offs_n[:, None] * SK_N + offs_d[None, :] * SK_D,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        in_window = (offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE
        valid = causal & in_window & (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)

        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            v_base + offs_n[:, None] * SV_N + offs_d[None, :] * SV_D,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    tl.store(
        o_base + offs_m[:, None] * SO_N + offs_d[None, :] * SO_D,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = int(params["mask"]["window_size"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _sliding_window_attn_fwd[grid](
        q, k, v, out,
        N_CTX=seq_len,
        WINDOW_SIZE=window_size,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        SQ_B=q.stride(0), SQ_H=q.stride(1), SQ_N=q.stride(2), SQ_D=q.stride(3),
        SK_B=k.stride(0), SK_H=k.stride(1), SK_N=k.stride(2), SK_D=k.stride(3),
        SV_B=v.stride(0), SV_H=v.stride(1), SV_N=v.stride(2), SV_D=v.stride(3),
        SO_B=out.stride(0), SO_H=out.stride(1), SO_N=out.stride(2), SO_D=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
