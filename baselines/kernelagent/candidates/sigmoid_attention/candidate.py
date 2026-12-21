import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_causal_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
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
    q_heads,
    n_ctx,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_BF16: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_hz = tl.program_id(axis=1)

    batch_id = pid_hz // q_heads
    q_head = pid_hz % q_heads
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = q_ptr + batch_id * stride_qb + q_head * stride_qh
    k_base = k_ptr + batch_id * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch_id * stride_vb + kv_head * stride_vh
    out_base = out_ptr + batch_id * stride_qb + q_head * stride_qh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(
        q_ptrs,
        mask=offs_m[:, None] < n_ctx,
        other=0.0,
    )

    end_n = tl.minimum(n_ctx, (pid_m + 1) * BLOCK_M)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    scale = 1.0 / (HEAD_DIM ** 0.5)
    inv_n = 1.0 / n_ctx

    for start_n in tl.range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)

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

        kv_mask = offs_n[:, None] < n_ctx
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        scores = tl.dot(q, tl.trans(k)) * scale

        causal_mask = (
            (offs_m[:, None] < n_ctx)
            & (offs_n[None, :] < n_ctx)
            & (offs_n[None, :] <= offs_m[:, None])
        )

        weights = tl.sigmoid(scores)
        weights = tl.where(causal_mask, weights, 0.0) * inv_n

        if IS_FP32:
            weights_for_dot = weights
        elif IS_BF16:
            weights_for_dot = weights.to(tl.bfloat16)
        else:
            weights_for_dot = weights.to(tl.float16)

        accumulator = tl.dot(weights_for_dot, v, accumulator)

    out_ptrs = (
        out_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )

    if IS_FP32:
        output = accumulator
    elif IS_BF16:
        output = accumulator.to(tl.bfloat16)
    else:
        output = accumulator.to(tl.float16)

    tl.store(
        out_ptrs,
        output,
        mask=offs_m[:, None] < n_ctx,
    )


def kernel_function(q, k, v):
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    assert q.device == k.device == v.device
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype in (torch.float16, torch.bfloat16, torch.float32)

    batch, q_heads, seq_len, head_dim = q.shape
    k_batch, kv_heads, k_seq_len, k_head_dim = k.shape
    v_batch, v_kv_heads, v_seq_len, v_head_dim = v.shape

    assert batch == k_batch == v_batch
    assert seq_len == k_seq_len == v_seq_len
    assert head_dim == k_head_dim == v_head_dim
    assert kv_heads == v_kv_heads
    assert q_heads % kv_heads == 0

    group_size = q_heads // kv_heads
    out = torch.empty_like(q)

    block_m = 32
    block_n = 64

    grid = (
        triton.cdiv(seq_len, block_m),
        batch * q_heads,
    )

    _sigmoid_causal_attention_kernel[grid](
        q,
        k,
        v,
        out,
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
        q_heads,
        seq_len,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_BF16=(q.dtype == torch.bfloat16),
        IS_FP32=(q.dtype == torch.float32),
        num_warps=4,
        num_stages=2,
    )

    return out