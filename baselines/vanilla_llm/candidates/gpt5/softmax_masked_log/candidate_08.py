import torch

import triton
import triton.language as tl


@triton.jit
def _masked_scaled_log_softmax_kernel(
    output_ptr,
    input_ptr,
    mask_ptr,
    input_row_stride,
    mask_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    scale: tl.constexpr,
    masked_output: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        col_offsets = tl.arange(0, BLOCK_SIZE)
        cols_mask = col_offsets < n_cols

        input_row_start_ptr = input_ptr + row_idx * input_row_stride
        mask_row_start_ptr = mask_ptr + row_idx * mask_row_stride

        input_ptrs = input_row_start_ptr + col_offsets
        mask_ptrs = mask_row_start_ptr + col_offsets

        valid_mask = tl.load(mask_ptrs, mask=cols_mask, other=0).to(tl.int1)

        row = tl.load(input_ptrs, mask=cols_mask, other=0.0).to(tl.float32)
        scaled = row * scale

        masked_scaled = tl.where(cols_mask & valid_mask, scaled, -float("inf"))

        row_max = tl.max(masked_scaled, axis=0)
        row_minus_max = masked_scaled - row_max
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        log_denominator = tl.log(denominator)

        log_probs = row_minus_max - log_denominator
        output_vals = tl.where(valid_mask, log_probs, masked_output)

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, output_vals, mask=cols_mask)


def generated_kernel(*task_inputs):
    x, mask, params = task_inputs

    x = x.detach().contiguous()
    mask = mask.detach().contiguous()

    n_rows, n_cols = (int(dim) for dim in x.shape)
    y = torch.empty_like(x)

    block_size = triton.next_power_of_2(n_cols)

    operation = params["operation"]
    scale = float(operation["scale"])
    masked_output = float(operation["masked_output"])

    _masked_scaled_log_softmax_kernel[(n_rows, 1, 1)](
        y,
        x,
        mask,
        x.stride(0),
        mask.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        scale=scale,
        masked_output=masked_output,
        BLOCK_SIZE=block_size,
        num_stages=1,
    )

    return y
