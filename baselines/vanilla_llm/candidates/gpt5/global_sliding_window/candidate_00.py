import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_global_sliding_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    off_b: tl.constexpr,
    off_kh: tl.constexpr,
    offs_m,
    offs_d,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    N_CTX: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)

    for start_n in range(0, N_CTX, BLOCK_N):
        k_pos = start_n + offs_n

        k = tl.load(
            K
            + off_b * stride_kb
            + off_kh * stride_kh
            + k_pos[None, :] * stride_kn
            + offs_d[:, None] * stride_kd,
            mask=(k_pos[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k)

        q_pos = offs_m[:, None]
        kk = k_pos[None, :]

        local_visible = (kk <= q_pos) & ((q_pos - kk) < WINDOW_SIZE)
        global_visible = kk < GLOBAL_TOKENS
        visible = (offs_m[:, None] < N_CTX) & (kk < N_CTX) & (local_visible | global_visible)

        qk = qk * qk_scale
        qk = tl.where(visible, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(visible, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + off_b * stride_vb
            + off_kh * stride_vh
            + k_pos[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=(k_pos[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(tl.float32), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_global_sliding(
    Q,
    K,
    V,
    O,
    M,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_b = pid_bh // H_Q
    off_qh = pid_bh - off_b * H_Q
    repeats: tl.constexpr = H_Q // H_KV
    off_kh: tl.constexpr = off_qh // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_b * stride_qb
        + off_qh * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_global_sliding_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale,
        off_b,
        off_kh,
        offs_m,
        offs_d,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        N_CTX,
        WINDOW_SIZE,
        GLOBAL_TOKENS,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
    )

    acc = acc / l_i[:, None]
    m_i = m_i + tl.math.log2(l_i)

    tl.store(
        O
        + off_b * stride_ob
        + off_qh * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )

    tl.store(
        M + (off_b * H_Q + off_qh) * N_CTX + offs_m,
        m_i,
        mask=offs_m < N_CTX,
    )


def _resolve_mask_params(params, seq_len: int):
    mask = params.get("mask", {}) if isinstance(params, dict) else {}
    window_size = int(mask.get("window_size", seq_len))
    global_tokens = int(mask.get("global_tokens", 0))
    window_size = max(1, window_size)
    global_tokens = max(0, min(global_tokens, seq_len))
    return window_size, global_tokens


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size, global_tokens = _resolve_mask_params(params, seq_len)

    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, q_heads, seq_len), device=q.device, dtype=torch.float32)

    block_m = min(16, seq_len)
    block_n = min(64, triton.next_power_of_2(seq_len))
    if head_dim <= 32:
        block_n = min(block_n, 32)
    else:
        block_n = min(block_n, 64)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_global_sliding[grid](
        q,
        k,
        v,
        output,
        m_buffer,
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qn=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_on=output.stride(2),
        stride_od=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
