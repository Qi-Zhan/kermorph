import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_sliding_global_attn_fwd(
    Q, K, V, O,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    QK_SCALE: tl.constexpr,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qn: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_on: tl.constexpr, stride_od: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // QH
    off_qh = off_bh - off_b * QH

    GROUP_SIZE: tl.constexpr = QH // KVH
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + off_b * stride_qb
        + off_qh * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + off_b * stride_kb
            + off_kvh * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            V
            + off_b * stride_vb
            + off_kvh * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0).to(tl.float32)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * QK_SCALE * 1.4426950408889634

        q_idx = offs_m[:, None]
        k_idx = offs_n[None, :]

        local_visible = (k_idx <= q_idx) & ((q_idx - k_idx) < WINDOW_SIZE)
        global_visible = k_idx < GLOBAL_TOKENS
        visible = (q_idx < N_CTX) & (k_idx < N_CTX) & (local_visible | global_visible)

        qk = tl.where(visible, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(visible, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * stride_ob
        + off_qh * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]

    mask_cfg = params["mask"]
    window_size = int(mask_cfg["window_size"])
    global_tokens = int(mask_cfg["global_tokens"])

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if head_dim >= 64:
        block_m = 16
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _masked_sliding_global_attn_fwd[grid](
        q, k, v, output,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        QK_SCALE=1.0 / math.sqrt(head_dim),
        stride_qb=q.stride(0), stride_qh=q.stride(1), stride_qn=q.stride(2), stride_qd=q.stride(3),
        stride_kb=k.stride(0), stride_kh=k.stride(1), stride_kn=k.stride(2), stride_kd=k.stride(3),
        stride_vb=v.stride(0), stride_vh=v.stride(1), stride_vn=v.stride(2), stride_vd=v.stride(3),
        stride_ob=output.stride(0), stride_oh=output.stride(1), stride_on=output.stride(2), stride_od=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
