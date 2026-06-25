import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd(
    Q, K, V, O,
    N_Q: tl.constexpr, N_K: tl.constexpr,
    QH: tl.constexpr, KVH: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    Q_STRIDE_B: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_N: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr, K_STRIDE_H: tl.constexpr, K_STRIDE_N: tl.constexpr, K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr, V_STRIDE_H: tl.constexpr, V_STRIDE_N: tl.constexpr, V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_N: tl.constexpr, O_STRIDE_D: tl.constexpr,
    SM_SCALE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bqh = tl.program_id(1)

    off_b = off_bqh // QH
    off_qh = off_bqh - off_b * QH
    REPEATS: tl.constexpr = QH // KVH
    off_kvh = off_qh // REPEATS

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * Q_STRIDE_B
        + off_qh * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in tl.range(0, N_K, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * K_STRIDE_B
            + off_kvh * K_STRIDE_H
            + cur_n[None, :] * K_STRIDE_N
            + offs_d[:, None] * K_STRIDE_D
        )
        k = tl.load(k_ptrs, mask=(cur_n[None, :] < N_K) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k) * qk_scale

        prefix_mask = (cur_n[None, :] < PREFIX_LEN) | (cur_n[None, :] <= offs_m[:, None])
        valid_mask = (offs_m[:, None] < N_Q) & (cur_n[None, :] < N_K) & prefix_mask
        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        v_ptrs = (
            V
            + off_b * V_STRIDE_B
            + off_kvh * V_STRIDE_H
            + cur_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )
        v = tl.load(v_ptrs, mask=(cur_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * O_STRIDE_B
        + off_qh * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM))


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
    n_q = int(q.shape[2])
    n_k = int(k.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    block_m = 16 if n_q <= 16 else 32
    block_n = 16 if n_k <= 16 else 32
    if n_k > 256:
        block_n = 64

    grid = (triton.cdiv(n_q, block_m), batch * q_heads, 1)

    _prefix_lm_attn_fwd[grid](
        q, k, v, out,
        N_Q=n_q,
        N_K=n_k,
        QH=q_heads,
        KVH=kv_heads,
        PREFIX_LEN=prefix_length,
        Q_STRIDE_B=q.stride(0),
        Q_STRIDE_H=q.stride(1),
        Q_STRIDE_N=q.stride(2),
        Q_STRIDE_D=q.stride(3),
        K_STRIDE_B=k.stride(0),
        K_STRIDE_H=k.stride(1),
        K_STRIDE_N=k.stride(2),
        K_STRIDE_D=k.stride(3),
        V_STRIDE_B=v.stride(0),
        V_STRIDE_H=v.stride(1),
        V_STRIDE_N=v.stride(2),
        V_STRIDE_D=v.stride(3),
        O_STRIDE_B=out.stride(0),
        O_STRIDE_H=out.stride(1),
        O_STRIDE_N=out.stride(2),
        O_STRIDE_D=out.stride(3),
        SM_SCALE=sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
