import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_flash_attn_fwd(
    Q, K, V, O,
    SCALE: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    sq_b: tl.constexpr, sq_h: tl.constexpr, sq_t: tl.constexpr, sq_d: tl.constexpr,
    sk_b: tl.constexpr, sk_h: tl.constexpr, sk_t: tl.constexpr, sk_d: tl.constexpr,
    sv_b: tl.constexpr, sv_h: tl.constexpr, sv_t: tl.constexpr, sv_d: tl.constexpr,
    so_b: tl.constexpr, so_h: tl.constexpr, so_t: tl.constexpr, so_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // Q_HEADS
    qh = pid_bh - b * Q_HEADS
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + b * sq_b + qh * sq_h + offs_m[:, None] * sq_t + offs_d[None, :] * sq_d
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    qk_scale: tl.constexpr = SCALE * 1.4426950408889634

    for start_n in range(0, N_K, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = K + b * sk_b + kvh * sk_h + offs_n[None, :] * sk_t + offs_d[:, None] * sk_d
        k_t = tl.load(k_ptrs, mask=(offs_n[None, :] < N_K) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k_t).to(tl.float32) * qk_scale

        prefix_ok = offs_n[None, :] < PREFIX_LEN
        causal_ok = offs_n[None, :] <= offs_m[:, None]
        bounds_ok = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_K)
        attn_ok = bounds_ok & (prefix_ok | causal_ok)

        qk = tl.where(attn_ok, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(attn_ok, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v_ptrs = V + b * sv_b + kvh * sv_h + offs_n[:, None] * sv_t + offs_d[None, :] * sv_d
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = O + b * so_b + qh * so_h + offs_m[:, None] * so_t + offs_d[None, :] * so_d
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    n_q = int(q.shape[2])
    n_k = int(k.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    scale = 1.0 / math.sqrt(head_dim)
    group_size = q_heads // kv_heads

    o = torch.empty_like(q)

    block_m = min(16, _next_power_of_2(max(1, n_q)))
    block_n = min(32, _next_power_of_2(max(1, n_k)))
    block_d = _next_power_of_2(head_dim)

    num_warps = 4
    if block_d >= 128:
        num_warps = 8

    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _prefix_flash_attn_fwd[grid](
        q, k, v, o,
        SCALE=scale,
        PREFIX_LEN=prefix_length,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_Q=n_q,
        N_K=n_k,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        sq_b=q.stride(0), sq_h=q.stride(1), sq_t=q.stride(2), sq_d=q.stride(3),
        sk_b=k.stride(0), sk_h=k.stride(1), sk_t=k.stride(2), sk_d=k.stride(3),
        sv_b=v.stride(0), sv_h=v.stride(1), sv_t=v.stride(2), sv_d=v.stride(3),
        so_b=o.stride(0), so_h=o.stride(1), so_t=o.stride(2), so_d=o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
