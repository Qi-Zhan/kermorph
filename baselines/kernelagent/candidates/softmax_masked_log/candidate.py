import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=16, num_stages=1),
        triton.Config({}, num_warps=16, num_stages=2),
    ],
    key=["n_rows"],
)
@triton.jit
def _masked_log_softmax_contiguous_kernel(
    x_ptr,
    mask_ptr,
    out_ptr,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    MASKED_OUTPUT: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_offset = row * BLOCK_SIZE

    x_values = tl.load(x_ptr + row_offset + cols)
    active = tl.load(mask_ptr + row_offset + cols)

    logits = x_values.to(tl.float32) * SCALE
    logits = tl.where(active, logits, -float("inf"))

    row_max = tl.max(logits, axis=0)
    denominator = tl.sum(
        tl.exp2((logits - row_max) * 1.4426950408889634),
        axis=0,
    )
    log_denominator = tl.log2(denominator) * 0.6931471805599453

    output = tl.where(
        active,
        logits - row_max - log_denominator,
        MASKED_OUTPUT,
    )
    tl.store(out_ptr + row_offset + cols, output)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=16, num_stages=1),
        triton.Config({}, num_warps=16, num_stages=2),
    ],
    key=["n_cols", "n_rows"],
)
@triton.jit
def _masked_log_softmax_kernel(
    x_ptr,
    mask_ptr,
    out_ptr,
    x_stride_r,
    x_stride_c,
    mask_stride_r,
    mask_stride_c,
    out_stride_r,
    out_stride_c,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    MASKED_OUTPUT: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    in_bounds = cols < n_cols

    x_row = x_ptr + row * x_stride_r
    mask_row = mask_ptr + row * mask_stride_r
    out_row = out_ptr + row * out_stride_r

    x_offsets = cols * x_stride_c
    mask_offsets = cols * mask_stride_c
    out_offsets = cols * out_stride_c

    active = in_bounds & tl.load(
        mask_row + mask_offsets,
        mask=in_bounds,
        other=0,
    )

    x_values = tl.load(
        x_row + x_offsets,
        mask=in_bounds,
        other=0.0,
    )

    logits = x_values.to(tl.float32) * SCALE
    logits = tl.where(active, logits, -float("inf"))

    row_max = tl.max(logits, axis=0)
    denominator = tl.sum(
        tl.exp2((logits - row_max) * 1.4426950408889634),
        axis=0,
    )
    log_denominator = tl.log2(denominator) * 0.6931471805599453

    output = tl.where(
        active,
        logits - row_max - log_denominator,
        MASKED_OUTPUT,
    )

    tl.store(
        out_row + out_offsets,
        output,
        mask=in_bounds,
    )


def kernel_function(x, mask):
    assert x.is_cuda, "x must be a CUDA tensor"
    assert mask.is_cuda, "mask must be a CUDA tensor"
    assert x.ndim == 2, "x must be 2D"
    assert mask.shape == x.shape, "mask must have the same shape as x"
    assert mask.dtype is torch.bool, "mask must be bool"

    rows, cols = x.shape
    out = torch.empty_like(x)
    block_size = triton.next_power_of_2(cols)

    if (
        x.is_contiguous()
        and mask.is_contiguous()
        and cols == block_size
    ):
        _masked_log_softmax_contiguous_kernel[(rows,)](
            x,
            mask,
            out,
            rows,
            BLOCK_SIZE=block_size,
            SCALE=0.7071067811865476,
            MASKED_OUTPUT=0.0,
        )
    else:
        _masked_log_softmax_kernel[(rows,)](
            x,
            mask,
            out,
            x.stride(0),
            x.stride(1),
            mask.stride(0),
            mask.stride(1),
            out.stride(0),
            out.stride(1),
            rows,
            cols,
            BLOCK_SIZE=block_size,
            SCALE=0.7071067811865476,
            MASKED_OUTPUT=0.0,
        )

    return out