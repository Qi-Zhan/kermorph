import torch
import triton
import triton.language as tl


@triton.jit
def _causal_blockwise_attention_kernel(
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
    BATCH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_OFFSET: tl.constexpr,
    NUM_KEY_TILES: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)

    programs_per_tile = BATCH * Q_HEADS
    tile_id = pid // programs_per_tile
    bh = pid % programs_per_tile

    batch_id = bh // Q_HEADS
    q_head = bh % Q_HEADS
    kv_head = q_head // GROUP_SIZE

    q_start = tile_id * BLOCK_SIZE + Q_OFFSET
    block_start = (q_start // BLOCK_SIZE) * BLOCK_SIZE

    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_valid = offs_m < n_ctx

    q_base = batch_id * stride_qb + q_head * stride_qh
    k_base = batch_id * stride_kb + kv_head * stride_kh
    v_base = batch_id * stride_vb + kv_head * stride_vh
    o_base = batch_id * stride_ob + q_head * stride_oh

    q_ptrs = (
        q_ptr
        + q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - 1.0e20
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for key_tile in range(NUM_KEY_TILES):
        k_start = block_start + key_tile * BLOCK_N
        offs_n = k_start + tl.arange(0, BLOCK_N)
        k_valid = offs_n < n_ctx

        k_ptrs = (
            k_ptr
            + k_base
            + offs_n[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_ptr
            + v_base
            + offs_n[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=k_valid[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_valid[:, None], other=0.0)

        qk_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        qk = tl.dot(q, tl.trans(k), qk_acc)
        qk = qk * SCALE

        score_mask = (
            q_valid[:, None]
            & k_valid[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
        )
        qk = tl.where(score_mask, qk, -1.0e9)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])

        acc = acc * alpha[:, None]

        if q_ptr.dtype.element_ty == tl.float16:
            p_dot = p.to(tl.float16)
        elif q_ptr.dtype.element_ty == tl.bfloat16:
            p_dot = p.to(tl.bfloat16)
        else:
            p_dot = p

        acc = tl.dot(p_dot, v, acc)

        l_ij = tl.sum(p, axis=1)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]

    out_ptrs = (
        out_ptr
        + o_base
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        out.to(out_ptr.dtype.element_ty),
        mask=q_valid[:, None],
    )


def kernel_function(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must all be rank-4 tensors")

    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("q, k, and v must be CUDA tensors")

    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")

    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        raise ValueError("q, k, and v must have the same sequence length")

    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("q_heads must be divisible by kv_heads")

    if q.shape[3] != 128:
        raise ValueError("this kernel requires head_dim=128")

    batch = q.shape[0]
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    n_ctx = q.shape[2]
    group_size = q_heads // kv_heads

    out = torch.empty_like(q)

    first_blocks = triton.cdiv(n_ctx, 128)

    if n_ctx > 0:
        _causal_blockwise_attention_kernel[
            (batch * q_heads * first_blocks,)
        ](
            q,
            k,
            v,
            out,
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
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            Q_HEADS=q_heads,
            GROUP_SIZE=group_size,
            BATCH=batch,
            BLOCK_SIZE=128,
            BLOCK_M=64,
            BLOCK_N=64,
            HEAD_DIM=128,
            Q_OFFSET=0,
            NUM_KEY_TILES=1,
            SCALE=0.08838834764831843,
            num_warps=4,
            num_stages=2,
        )

    if n_ctx > 64:
        second_blocks = triton.cdiv(n_ctx - 64, 128)

        _causal_blockwise_attention_kernel[
            (batch * q_heads * second_blocks,)
        ](
            q,
            k,
            v,
            out,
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
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            Q_HEADS=q_heads,
            GROUP_SIZE=group_size,
            BATCH=batch,
            BLOCK_SIZE=128,
            BLOCK_M=64,
            BLOCK_N=64,
            HEAD_DIM=128,
            Q_OFFSET=64,
            NUM_KEY_TILES=2,
            SCALE=0.08838834764831843,
            num_warps=4,
            num_stages=2,
        )

    return out