import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    n_ctx,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    Q_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    batch_idx = pid_hz // Q_HEADS
    q_head_idx = pid_hz % Q_HEADS
    kv_head_idx = q_head_idx // GROUP_SIZE

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    row_mask = offs_m < n_ctx

    q_base = q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh
    k_base = k_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh
    v_base = v_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh
    o_base = out_ptr + batch_idx * stride_ob + q_head_idx * stride_oh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    scale = (1.0 / (HEAD_DIM ** 0.5)) * 1.4426950408889634
    neg_large = -1.0e20

    m_i = tl.full((BLOCK_M,), neg_large, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    end_n = tl.minimum(
        n_ctx,
        tl.maximum(PREFIX_LENGTH, start_m + BLOCK_M),
    )

    for start_n in tl.range(0, end_n, BLOCK_N, num_stages=2):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        key_mask = offs_n < n_ctx

        k_ptrs = (
            k_base
            + offs_n[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_base
            + offs_n[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=key_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=key_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale

        prefix_mask = offs_n[None, :] < PREFIX_LENGTH
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        mask = (
            row_mask[:, None]
            & key_mask[None, :]
            & (prefix_mask | causal_mask)
        )

        qk = tl.where(mask, qk, neg_large)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)

        l_ij = tl.sum(p, axis=1)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v_ptr.dtype.element_ty), v, acc)

        m_i = m_ij

    out = acc / l_i[:, None]

    out_ptrs = (
        o_base
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        out.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


def kernel_function(q, k, v):
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    assert q.shape[0] == k.shape[0] == v.shape[0]
    assert q.shape[2] == k.shape[2] == v.shape[2]
    assert q.shape[3] == k.shape[3] == v.shape[3]
    assert k.shape[1] == v.shape[1]
    assert q.shape[1] % k.shape[1] == 0

    batch, q_heads, n_ctx, head_dim = q.shape
    kv_heads = k.shape[1]

    output = torch.empty_like(q)

    _prefix_lm_attention_kernel[
        (triton.cdiv(n_ctx, 128), batch * q_heads)
    ](
        q,
        k,
        v,
        output,
        n_ctx,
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
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        Q_HEADS=q_heads,
        GROUP_SIZE=q_heads // kv_heads,
        PREFIX_LENGTH=max(1, n_ctx // 4),
        HEAD_DIM=head_dim,
        BLOCK_M=128,
        BLOCK_N=64,
        num_warps=8,
        num_stages=2,
    )

    return output