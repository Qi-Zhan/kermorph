import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64}, num_warps=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4),
        triton.Config({"BLOCK_N": 256}, num_warps=4),
        triton.Config({"BLOCK_N": 512}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _stencil_boundary_relu_kernel(
    x_ptr,
    coeffs_ptr,
    out_ptr,
    n,
    DILATION: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch_id = tl.program_id(axis=0)
    block_id = tl.program_id(axis=1)

    offsets = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offsets < n
    row_base = batch_id * n

    # Use safe offsets even for masked lanes.
    center_offsets = tl.where(valid, offsets, 0)
    left_valid = valid & (offsets >= DILATION)
    right_valid = valid & ((offsets + DILATION) < n)

    left_offsets = tl.where(left_valid, offsets - DILATION, 0)
    right_offsets = tl.where(right_valid, offsets + DILATION, 0)

    center = tl.load(
        x_ptr + row_base + center_offsets,
        mask=valid,
        other=0.0,
    ).to(tl.float32)

    left = tl.load(
        x_ptr + row_base + left_offsets,
        mask=left_valid,
        other=0.0,
    ).to(tl.float32)

    right = tl.load(
        x_ptr + row_base + right_offsets,
        mask=right_valid,
        other=0.0,
    ).to(tl.float32)

    c0 = tl.load(coeffs_ptr + 0).to(tl.float32)
    c1 = tl.load(coeffs_ptr + 1).to(tl.float32)
    c2 = tl.load(coeffs_ptr + 2).to(tl.float32)

    # Fused stages:
    #   1. dilated three-point stencil with zero boundary
    #   2. ReLU activation
    out_f32 = c0 * left + c1 * center + c2 * right
    out_f32 = tl.maximum(out_f32, 0.0)

    out_offsets = tl.where(valid, offsets, 0)
    tl.store(
        out_ptr + row_base + out_offsets,
        out_f32,
        mask=valid,
    )


def kernel_function(x, coeffs):
    if x.ndim != 2:
        raise ValueError("x must be a two-dimensional tensor")
    if coeffs.ndim != 1 or coeffs.shape[0] != 3:
        raise ValueError("coeffs must have shape [3]")
    if x.device != coeffs.device:
        raise ValueError("x and coeffs must be on the same device")
    if not x.is_cuda:
        raise ValueError("This Triton kernel requires CUDA tensors")

    x_contiguous = x.contiguous()
    coeffs_contiguous = coeffs.contiguous()
    out = torch.empty_like(x_contiguous)

    batch, n = x_contiguous.shape

    grid = lambda META: (
        batch,
        triton.cdiv(n, META["BLOCK_N"]),
    )

    _stencil_boundary_relu_kernel[grid](
        x_contiguous,
        coeffs_contiguous,
        out,
        n,
        DILATION=2,
    )

    return out