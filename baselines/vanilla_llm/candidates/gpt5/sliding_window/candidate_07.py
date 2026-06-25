import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_window_attn_fwd(
    Q, K, V, O, M,
    sq_b: tl.constexpr, sq_h: tl.constexpr, sq_t: tl.constexpr, sq_d: tl.constexpr,
    sk_b: tl.constexpr, sk_h: tl.constexpr, sk_t: tl.constexpr, sk_d: tl.constexpr,
    sv_b: tl.constexpr, sv_h: tl.constexpr, sv_t: tl.constexpr, sv_d: tl.constexpr,
    so_b: tl.constexpr, so_h: tl.constexpr, so_t: tl.constexpr, so_d: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    SM_SCALE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_b = pid_bh // H_Q
    off_hq = pid_bh - off_b * H_Q
    repeats: tl.constexpr = H_Q // H_KV
    off_hkv = off_hq // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_b * sq_b
        + off_hq * sq_h
        + offs_m[:, None] * sq_t
        + offs_d[None, :] * sq_d,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    ).to(tl.float32)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    qk_scale = SM_SCALE * 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_t = tl.load(
            K
            + off_b * sk_b
            + off_hkv * sk_h
            + offs_n[None, :] * sk_t
            + offs_d[:, None] * sk_d,
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, k_t, input_precision="ieee") * qk_scale

        valid = (
            (offs_m[:, None] < N_CTX)
            & (offs_n[None, :] < N_CTX)
            & (offs_n[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        )

        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + off_b * sv_b
            + off_hkv * sv_h
            + offs_n[:, None] * sv_t
            + offs_d[None, :] * sv_d,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        acc = tl.dot(p, v, acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    m_out = m_i + tl.math.log2(l_safe)

    tl.store(
        O
        + off_b * so_b
        + off_hq * so_h
        + offs_m[:, None] * so_t
        + offs_d[None, :] * so_d,
        out,
        mask=offs_m[:, None] < N_CTX,
    )

    tl.store(
        M + pid_bh * N_CTX + offs_m,
        m_out,
        mask=offs_m < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")
    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of heads")
    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        raise ValueError("q, k, and v must have the same sequence length")
    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = int(params["mask"]["window_size"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = 16
    block_n = 32
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _sliding_window_attn_fwd[grid](
        q, k, v, out, m_buffer,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        WINDOW_SIZE=window_size,
        SM_SCALE=sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out


run_kernmorph_source = generated_kernel
