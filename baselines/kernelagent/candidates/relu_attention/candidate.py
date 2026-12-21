import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128},
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        ),
    ],
    key=["N_CTX", "HEAD_DIM"],
)
@triton.jit
def _relu_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)

    num_m = (N_CTX + BLOCK_M - 1) // BLOCK_M
    pid_bh = pid // num_m
    pid_m = pid - pid_bh * num_m

    batch = pid_bh // Q_HEADS
    q_head = pid_bh - batch * Q_HEADS

    if Q_HEADS == KV_HEADS:
        kv_head = q_head
    else:
        kv_head = (q_head * KV_HEADS) // Q_HEADS

    row_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)

    row_mask = row_offsets < N_CTX
    key_limit = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX)

    q_base = batch * stride_qb + q_head * stride_qh
    k_base = batch * stride_kb + kv_head * stride_kh
    v_base = batch * stride_vb + kv_head * stride_vh
    out_base = batch * stride_ob + q_head * stride_oh

    q_ptrs = (
        q_ptr
        + q_base
        + row_offsets[:, None] * stride_qs
        + dim_offsets[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in tl.range(0, key_limit, BLOCK_N):
        key_offsets = start_n + tl.arange(0, BLOCK_N)
        key_mask = key_offsets < key_limit

        k_ptrs = (
            k_ptr
            + k_base
            + key_offsets[:, None] * stride_ks
            + dim_offsets[None, :] * stride_kd
        )
        k = tl.load(k_ptrs, mask=key_mask[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k))
        weights = tl.maximum(scores, 0.0)

        causal_mask = key_offsets[None, :] <= row_offsets[:, None]
        valid_mask = key_mask[None, :] & causal_mask
        weights = tl.where(valid_mask, weights, 0.0)
        weights = weights.to(q_ptr.dtype.element_ty)

        v_ptrs = (
            v_ptr
            + v_base
            + key_offsets[:, None] * stride_vs
            + dim_offsets[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=key_mask[:, None], other=0.0)

        acc = tl.dot(weights, v, acc)

    output_scale = 1.0 / ((HEAD_DIM ** 0.5) * N_CTX)

    out_ptrs = (
        out_ptr
        + out_base
        + row_offsets[:, None] * stride_os
        + dim_offsets[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        (acc * output_scale).to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


def kernel_function(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors")

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")

    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        raise ValueError("q, k, and v must have the same sequence length")

    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")

    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of KV heads")

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("Q heads must be a multiple of KV heads")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")

    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("q, k, and v must be CUDA tensors")

    batch = q.shape[0]
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    seq_len = q.shape[2]
    head_dim = q.shape[3]

    out = torch.empty_like(q)

    grid = lambda meta: (
        batch
        * q_heads
        * triton.cdiv(seq_len, meta["BLOCK_M"]),
    )

    _relu_attention_kernel[grid](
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
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
    )

    return out