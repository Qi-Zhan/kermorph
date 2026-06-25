import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    batch_id,
    kv_head_id,
    start_m: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    # Sliding causal window:
    # valid iff key_index <= query_index and query_index - key_index < WINDOW_SIZE.
    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + batch_id * stride_kb
            + kv_head_id * stride_kh
            + offs_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        v_ptrs = (
            V
            + batch_id * stride_vb
            + kv_head_id * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, k)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        window_mask = (offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE
        bounds_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        mask = causal_mask & window_mask & bounds_mask

        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1) * qk_scale)
        p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _sliding_attn_fwd(
    Q,
    K,
    V,
    O,
    qk_scale,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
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
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    batch_id = off_bh // Q_HEADS
    q_head_id = off_bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + batch_id * stride_qb
        + q_head_id * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale_log2 = qk_scale * 1.4426950408889634

    acc, l_i, m_i = _sliding_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        qk_scale_log2,
        batch_id,
        kv_head_id,
        start_m,
        N_CTX,
        HEAD_DIM,
        WINDOW_SIZE,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        BLOCK_M,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch_id * stride_ob
        + q_head_id * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def _select_block_m(seq_len: int) -> int:
    if seq_len <= 16:
        return 16
    if seq_len <= 64:
        return 32
    return 64


def _select_block_n(seq_len: int, window_size: int) -> int:
    active = min(seq_len, max(1, window_size))
    if active <= 16:
        return 16
    if active <= 32:
        return 32
    return 64


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = int(params["mask"]["window_size"])
    window_size = max(1, window_size)

    output = torch.empty_like(q)

    block_m = _select_block_m(seq_len)
    block_n = _select_block_n(seq_len, window_size)

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _sliding_attn_fwd[grid](
        q,
        k,
        v,
        output,
        sm_scale,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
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
