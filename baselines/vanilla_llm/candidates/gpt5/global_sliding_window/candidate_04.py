import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_global_sliding_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    Q_STRIDE_B: tl.constexpr,
    Q_STRIDE_H: tl.constexpr,
    Q_STRIDE_N: tl.constexpr,
    Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr,
    K_STRIDE_H: tl.constexpr,
    K_STRIDE_N: tl.constexpr,
    K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr,
    V_STRIDE_H: tl.constexpr,
    V_STRIDE_N: tl.constexpr,
    V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr,
    O_STRIDE_H: tl.constexpr,
    O_STRIDE_N: tl.constexpr,
    O_STRIDE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // HQ
    qh = pid_bh - b * HQ

    # Grouped-query / multi-query expansion semantics:
    # k/v heads are repeat_interleave'd along the head dimension to match q heads.
    repeats: tl.constexpr = HQ // HKV
    kvh = qh // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + b * Q_STRIDE_B
        + qh * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + b * K_STRIDE_B
            + kvh * K_STRIDE_H
            + offs_n[:, None] * K_STRIDE_N
            + offs_d[None, :] * K_STRIDE_D
        )
        v_ptrs = (
            V
            + b * V_STRIDE_B
            + kvh * V_STRIDE_H
            + offs_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0).to(tl.float32)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

        q_idx = offs_m[:, None]
        k_idx = offs_n[None, :]

        local_visible = (k_idx <= q_idx) & ((q_idx - k_idx) < WINDOW_SIZE)
        global_visible = k_idx < GLOBAL_TOKENS
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & (local_visible | global_visible)

        qk = tl.where(valid, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij = tl.where(offs_m < N_CTX, m_ij, 0.0)

        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(offs_m < N_CTX, alpha, 0.0)

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]
    out = tl.where(offs_m[:, None] < N_CTX, out, 0.0)

    o_ptrs = (
        O
        + b * O_STRIDE_B
        + qh * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _as_int_param(x):
    return int(x)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    mask_cfg = params["mask"]
    window_size = _as_int_param(mask_cfg["window_size"])
    global_tokens = _as_int_param(mask_cfg["global_tokens"])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    output = torch.empty_like(q)

    block_m = 16
    if seq_len <= 16:
        block_m = 16
    elif seq_len <= 32:
        block_m = 32
    else:
        block_m = 32

    block_n = 32
    if seq_len > 1024:
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _masked_global_sliding_attn_fwd[grid](
        q, k, v, output,
        B=batch,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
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
        O_STRIDE_B=output.stride(0),
        O_STRIDE_H=output.stride(1),
        O_STRIDE_N=output.stride(2),
        O_STRIDE_D=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
