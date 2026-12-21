import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=2,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=3,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=2,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 0,
            },
            num_stages=3,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 16,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 32,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=4,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 16,
                "CACHE_A": 1,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 16,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 32,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 32,
                "CACHE_A": 1,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 16,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 16,
                "CACHE_A": 1,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 32,
                "CACHE_A": 1,
            },
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 1,
            },
            num_stages=2,
            num_warps=8,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "CACHE_A": 1,
            },
            num_stages=3,
            num_warps=8,
        ),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _matmul_bias_gelu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_outm,
    stride_outn,
    SCALE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    CACHE_A: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    accumulator = tl.zeros(
        (BLOCK_SIZE_M, BLOCK_SIZE_N),
        dtype=tl.float32,
    )

    num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)

    for k_tile in range(num_k_tiles):
        current_k = k_tile * BLOCK_SIZE_K + offs_k

        a_ptrs = (
            a_ptr
            + offs_m[:, None] * stride_am
            + current_k[None, :] * stride_ak
        )
        b_ptrs = (
            b_ptr
            + current_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )

        if EVEN:
            if CACHE_A:
                a = tl.load(a_ptrs, cache_modifier=".cg")
            else:
                a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, cache_modifier=".ca")
        else:
            if CACHE_A:
                a = tl.load(
                    a_ptrs,
                    mask=m_mask[:, None] & (current_k[None, :] < K),
                    other=0.0,
                    cache_modifier=".cg",
                )
            else:
                a = tl.load(
                    a_ptrs,
                    mask=m_mask[:, None] & (current_k[None, :] < K),
                    other=0.0,
                )
            b = tl.load(
                b_ptrs,
                mask=(current_k[:, None] < K) & n_mask[None, :],
                other=0.0,
                cache_modifier=".ca",
            )

        accumulator = tl.dot(a, b, accumulator)

    if EVEN:
        bias = tl.load(
            bias_ptr + offs_n * stride_bias,
        ).to(tl.float32)
    else:
        bias = tl.load(
            bias_ptr + offs_n * stride_bias,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)

    accumulator = accumulator * SCALE + bias[None, :]
    accumulator = 0.5 * accumulator * (
        1.0
        + tl.math.erf(accumulator * 0.7071067811865475)
    )

    out_ptrs = (
        out_ptr
        + offs_m[:, None] * stride_outm
        + offs_n[None, :] * stride_outn
    )

    if EVEN:
        tl.store(
            out_ptrs,
            accumulator.to(out_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            out_ptrs,
            accumulator.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def kernel_function(a, b, bias):
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be rank-2 tensors")
    if bias.ndim != 1:
        raise ValueError("bias must be a rank-1 tensor")
    if a.shape[1] != b.shape[0]:
        raise ValueError("Incompatible matrix dimensions")
    if bias.shape[0] != b.shape[1]:
        raise ValueError("Bias size must match the output columns")
    if a.device != b.device or a.device != bias.device:
        raise ValueError("All tensors must be on the same device")
    if a.dtype != b.dtype or a.dtype != bias.dtype:
        raise ValueError("a, b, and bias must have the same dtype")
    if not a.is_cuda:
        raise ValueError("Triton execution requires CUDA tensors")

    M, K = a.shape
    N = b.shape[1]

    output = torch.empty(
        (M, N),
        device=a.device,
        dtype=a.dtype,
    )

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"])
        * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    even = (
        M % 256 == 0
        and N % 256 == 0
        and K % 64 == 0
    )

    _matmul_bias_gelu_kernel[grid](
        a,
        b,
        bias,
        output,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        bias.stride(0),
        output.stride(0),
        output.stride(1),
        SCALE=0.125,
        EVEN=even,
    )

    return output