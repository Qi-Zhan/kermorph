import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_masked(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    q_abs,
    batch_id: tl.constexpr,
    kv_head_id,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    qk_scale,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW_SIZE,
    GLOBAL_TOKENS,
):
    offs_d = tl.arange(0, HEAD_DIM)
    offs_bn = tl.arange(0, BLOCK_N)

    local_lo = q_abs[0] - WINDOW_SIZE + 1
    local_hi = q_abs[BLOCK_M - 1] + 1

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        block_has_global = start_n < GLOBAL_TOKENS
        block_has_local = (start_n < local_hi) & ((start_n + BLOCK_N) > local_lo)

        if block_has_global | block_has_local:
            k_abs = start_n + offs_bn

            k = tl.load(
                K
                + batch_id * stride_kb
                + kv_head_id * stride_kh
                + k_abs[:, None] * stride_kn
                + offs_d[None, :] * stride_kd,
                mask=(k_abs[:, None] < N_CTX),
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k))

            local_mask = (k_abs[None, :] <= q_abs[:, None]) & ((q_abs[:, None] - k_abs[None, :]) < WINDOW_SIZE)
            global_mask = k_abs[None, :] < GLOBAL_TOKENS
            valid = (k_abs[None, :] < N_CTX) & (local_mask | global_mask)

            qk = qk * qk_scale
            qk = tl.where(valid, qk, -3.4028234663852886e38)

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(valid, p, 0.0)

            alpha = tl.math.exp2(m_i - m_ij)
            l_ij = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]

            v = tl.load(
                V
                + batch_id * stride_vb
                + kv_head_id * stride_vh
                + k_abs[:, None] * stride_vn
                + offs_d[None, :] * stride_vd,
                mask=(k_abs[:, None] < N_CTX),
                other=0.0,
            )

            acc = tl.dot(p.to(v.dtype), v, acc)

            l_i = l_i * alpha + l_ij
            m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_global_sliding_window(
    Q,
    K,
    V,
    O,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_on: tl.constexpr,
    stride_od: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW_SIZE,
    GLOBAL_TOKENS,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head_id = pid_bh - batch_id * Q_HEADS

    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + batch_id * stride_qb
        + q_head_id * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX),
        other=0.0,
    )

    sm_scale = 1.0 / tl.sqrt(HEAD_DIM + 0.0)
    qk_scale = sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_masked(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        offs_m,
        batch_id,
        kv_head_id,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        qk_scale,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        WINDOW_SIZE,
        GLOBAL_TOKENS,
    )

    out = acc / l_i[:, None]

    tl.store(
        O
        + batch_id * stride_ob
        + q_head_id * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        out,
        mask=(offs_m[:, None] < N_CTX),
    )


def _pick_blocks(seq_len: int, head_dim: int):
    if head_dim <= 32:
        block_m = 16
    else:
        block_m = 16
    block_n = 32
    if seq_len >= 1024 and head_dim <= 64:
        block_n = 64
    return min(block_m, triton.next_power_of_2(seq_len)), block_n


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"q_heads={q.shape[1]} must be a multiple of kv_heads={k.shape[1]}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    mask_cfg = params["mask"]
    window_size = int(mask_cfg["window_size"])
    global_tokens = int(mask_cfg["global_tokens"])

    o = torch.empty_like(q)

    block_m, block_n = _pick_blocks(seq_len, head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_global_sliding_window[grid](
        q,
        k,
        v,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        num_warps=4,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
