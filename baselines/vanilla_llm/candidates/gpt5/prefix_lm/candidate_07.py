import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    base_kv: tl.constexpr,
    qk_scale,
    prefix_length: tl.constexpr,
    q_pos,
    offs_d: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        n_pos = start_n + offs_n

        k = tl.load(
            K + base_kv + n_pos[None, :] * HEAD_DIM + offs_d[:, None],
            mask=(n_pos[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k) * qk_scale

        # Prefix-LM mask:
        #   key is visible if it is in the prefix OR it is causal-visible.
        #   mask[nq, nk] = (k_idx < prefix_length) | (k_idx <= q_idx)
        visible = (n_pos[None, :] < prefix_length) | (n_pos[None, :] <= q_pos[:, None])
        visible = visible & (n_pos[None, :] < N_CTX) & (q_pos[:, None] < N_CTX)
        qk = tl.where(visible, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        q_valid = q_pos < N_CTX
        m_ij = tl.where(q_valid, m_ij, 0.0)

        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(visible, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(q_valid, alpha, 0.0)

        acc = acc * alpha[:, None]

        v = tl.load(
            V + base_kv + n_pos[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(n_pos[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = tl.where(q_valid, m_ij, m_i)

    return acc, l_i, m_i


@triton.jit
def _prefix_attn_fwd(
    Q,
    K,
    V,
    O,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    prefix_length: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // q_heads
    q_head = pid_bh - batch_id * q_heads

    repeats: tl.constexpr = q_heads // kv_heads
    kv_head = q_head // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((batch_id * q_heads + q_head) * N_CTX) * HEAD_DIM
    kv_base: tl.constexpr = 0
    kv_base = ((batch_id * kv_heads + kv_head) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    sm_scale: tl.constexpr = 1.0
    qk_scale = (1.0 / tl.sqrt(HEAD_DIM + 0.0)) * 1.4426950408889634

    acc, l_i, m_i = _prefix_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        kv_base,
        qk_scale,
        prefix_length,
        offs_m,
        offs_d,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
    )

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    acc = acc / l_safe[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")

    prefix_length = int(params["mask"]["prefix_length"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _prefix_attn_fwd[grid](
        q,
        k,
        v,
        out,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        prefix_length,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out


# Backwards-compatible alias for harnesses that look for the source entry point.
def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
