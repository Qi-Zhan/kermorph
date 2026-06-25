import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd(
    Q, K, V, O, M,
    PREFIX_LEN: tl.constexpr,
    SM_SCALE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    sq_b: tl.constexpr, sq_h: tl.constexpr, sq_n: tl.constexpr, sq_d: tl.constexpr,
    sk_b: tl.constexpr, sk_h: tl.constexpr, sk_n: tl.constexpr, sk_d: tl.constexpr,
    sv_b: tl.constexpr, sv_h: tl.constexpr, sv_n: tl.constexpr, sv_d: tl.constexpr,
    so_b: tl.constexpr, so_h: tl.constexpr, so_n: tl.constexpr, so_d: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + batch_id * sq_b
        + q_head * sq_h
        + offs_m[:, None] * sq_n
        + offs_d[None, :] * sq_d
    )
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + batch_id * sk_b
            + kv_head * sk_h
            + curr_n[None, :] * sk_n
            + offs_d[:, None] * sk_d
        )
        v_ptrs = (
            V
            + batch_id * sv_b
            + kv_head * sv_h
            + curr_n[:, None] * sv_n
            + offs_d[None, :] * sv_d
        )

        k = tl.load(
            k_ptrs,
            mask=(curr_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            v_ptrs,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        mask_prefix = curr_n[None, :] < PREFIX_LEN
        mask_causal = curr_n[None, :] <= offs_m[:, None]
        mask_bounds = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX)
        mask = mask_bounds & (mask_prefix | mask_causal)

        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v.to(tl.float32))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_id * so_b
        + q_head * so_h
        + offs_m[:, None] * so_n
        + offs_d[None, :] * so_d
    )
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )

    m_ptrs = M + pid_bh * N_CTX + offs_m
    tl.store(
        m_ptrs,
        m_i + tl.math.log2(l_i),
        mask=offs_m < N_CTX,
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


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

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    prefix_length = max(0, min(prefix_length, seq_len))

    out = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = min(16, _next_power_of_2(seq_len))
    block_n = min(64, _next_power_of_2(seq_len))
    block_d = _next_power_of_2(head_dim)

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _prefix_lm_attn_fwd[grid](
        q, k, v, out, m_buffer,
        PREFIX_LEN=prefix_length,
        SM_SCALE=sm_scale,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        sq_b=q.stride(0), sq_h=q.stride(1), sq_n=q.stride(2), sq_d=q.stride(3),
        sk_b=k.stride(0), sk_h=k.stride(1), sk_n=k.stride(2), sk_d=k.stride(3),
        sv_b=v.stride(0), sv_h=v.stride(1), sv_n=v.stride(2), sv_d=v.stride(3),
        so_b=out.stride(0), so_h=out.stride(1), so_n=out.stride(2), so_d=out.stride(3),
        num_warps=4,
        num_stages=3,
    )

    return out
