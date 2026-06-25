import math
import torch
import triton
import triton.language as tl


@triton.jit
def _softcap_tanh(x, cap):
    LOG2E: tl.constexpr = 1.4426950408889634
    z = x / cap
    e = tl.math.exp2((-2.0 * LOG2E) * z)
    return cap * (2.0 / (1.0 + e) - 1.0)


@triton.jit
def _attn_fwd_causal_softcap(
    Q, K, V, O,
    softcap,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch = pid_bh // Q_HEADS
    q_head = pid_bh - batch * Q_HEADS
    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + batch * q_stride_b + q_head * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    scale: tl.constexpr = 1.0
    sm_scale = scale / tl.sqrt(HEAD_DIM + 0.0)
    LOG2E: tl.constexpr = 1.4426950408889634

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for start_n in range(0, N_K, BLOCK_N):
        n = start_n + offs_n

        k_ptrs = K + batch * k_stride_b + kv_head * k_stride_h + n[None, :] * k_stride_n + offs_d[:, None] * k_stride_d
        k = tl.load(k_ptrs, mask=(n[None, :] < N_K) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        qk = tl.dot(q, k, input_precision="ieee").to(tl.float32)
        scores = qk * sm_scale
        scores = _softcap_tanh(scores, softcap)
        scores = scores * LOG2E

        causal_mask = n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_Q) & (n[None, :] < N_K) & causal_mask
        scores = tl.where(valid_mask, scores, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        v_ptrs = V + batch * v_stride_b + kv_head * v_stride_h + n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d
        v = tl.load(v_ptrs, mask=(n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = O + batch * o_stride_b + q_head * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    n_q = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])
    n_k = int(k.shape[2])

    softcap = float(params["score"]["softcap"])
    out = torch.empty_like(q)

    block_m = 16 if n_q <= 64 else 32
    block_n = 32 if n_k <= 128 else 64
    block_d = max(16, _next_power_of_2(head_dim))

    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _attn_fwd_causal_softcap[grid](
        q, k, v, out,
        softcap,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N_Q=n_q,
        N_K=n_k,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out
