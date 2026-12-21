import torch
import triton
import triton.language as tl


# Fused stages:
#   1. MHA/GQA KV-head selection
#   2. Scaled QK^T
#   3. Softcap: softcap * tanh(score / softcap)
#   4. PrefixLM masking
#   5. Sigmoid weighting and sequence-length scaling
#   6. Weighted V accumulation
#
# The tanh softcap is implemented as:
#   tanh(x) = 2 * sigmoid(2 * x) - 1
# because tl.math.tanh is unavailable in the target Triton version.
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 32},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64},
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {"BLOCK_M": 16, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        ),
    ],
    key=["n_query", "n_key", "HEAD_DIM"],
)
@triton.jit
def _combo_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    n_query,
    n_key,
    q_heads,
    GROUP_SIZE: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SOFTCAP: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_h = tl.program_id(axis=1)

    batch_id = pid_h // q_heads
    q_head = pid_h % q_heads
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_mask = offs_m < n_query

    q_base = q_ptr + batch_id * stride_qb + q_head * stride_qh
    k_base = k_ptr + batch_id * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch_id * stride_vb + kv_head * stride_vh
    out_base = out_ptr + batch_id * stride_ob + q_head * stride_oh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q_tile = tl.load(
        q_ptrs,
        mask=q_mask[:, None],
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    scale = 1.0 / tl.sqrt(
        tl.full((), HEAD_DIM, dtype=tl.float32)
    )
    inv_n_key = 1.0 / n_key

    # For this query tile, keys beyond max(PREFIX_LENGTH, end_query)
    # cannot satisfy either:
    #   key < PREFIX_LENGTH
    #   key <= query_position
    end_query = tl.minimum(n_query, (pid_m + 1) * BLOCK_M)
    end_key = tl.minimum(
        n_key,
        tl.maximum(PREFIX_LENGTH, end_query),
    )

    for start_n in tl.range(0, end_key, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        key_mask = offs_n < n_key

        k_ptrs = (
            k_base
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        k_tile = tl.load(
            k_ptrs,
            mask=key_mask[:, None],
            other=0.0,
        )

        # Explicit FP32 accumulation for QK^T.
        scores = tl.dot(
            q_tile,
            tl.trans(k_tile),
            tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32),
        )
        scores = scores * scale

        # Softcap:
        #   SOFTCAP * tanh(scores / SOFTCAP)
        # using tanh(x) = 2 * sigmoid(2x) - 1.
        normalized_scores = scores / SOFTCAP
        scores = SOFTCAP * (
            2.0 * tl.sigmoid(2.0 * normalized_scores) - 1.0
        )

        weights = tl.sigmoid(scores)

        # PrefixLM mask:
        #   key < prefix_length OR key <= query_position
        attention_mask = (
            q_mask[:, None]
            & key_mask[None, :]
            & (
                (offs_n[None, :] < PREFIX_LENGTH)
                | (offs_n[None, :] <= offs_m[:, None])
            )
        )

        weights = tl.where(attention_mask, weights, 0.0)
        weights = weights * inv_n_key

        v_ptrs = (
            v_base
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v_tile = tl.load(
            v_ptrs,
            mask=key_mask[:, None],
            other=0.0,
        )

        # Keep operands in the input dtype for broad backend compatibility;
        # accumulation remains FP32 through acc.
        weights_for_dot = weights.to(q_ptr.dtype.element_ty)
        acc = tl.dot(weights_for_dot, v_tile, acc)

    out_ptrs = (
        out_base
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )

    tl.store(
        out_ptrs,
        acc.to(out_ptr.dtype.element_ty),
        mask=q_mask[:, None],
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

    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of KV heads")

    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("q_heads must be divisible by kv_heads")

    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")

    head_dim = q.shape[3]
    if head_dim not in (16, 32, 64, 128, 256):
        raise ValueError("unsupported head dimension")

    out = torch.empty_like(q)

    batch = q.shape[0]
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    n_query = q.shape[2]
    n_key = k.shape[2]

    group_size = q_heads // kv_heads

    # The test specification uses auto_quarter for PrefixLM.
    prefix_length = max(1, n_key // 4)

    grid = lambda meta: (
        triton.cdiv(n_query, meta["BLOCK_M"]),
        batch * q_heads,
    )

    _combo_attention_kernel[grid](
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
        n_query,
        n_key,
        q_heads,
        GROUP_SIZE=group_size,
        PREFIX_LENGTH=prefix_length,
        HEAD_DIM=head_dim,
        SOFTCAP=50.0,
    )

    return out