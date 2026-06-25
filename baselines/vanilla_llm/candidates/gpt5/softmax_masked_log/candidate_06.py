import torch
import triton
import triton.language as tl


@triton.jit
def masked_log_softmax_kernel(
    output_ptr,
    input_ptr,
    mask_ptr,
    input_row_stride,
    output_row_stride,
    mask_row_stride,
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

        row = tl.load(input_ptrs, mask=cols_mask, other=0.0).to(tl.float32)
        mask_vals = tl.load(mask_ptrs, mask=cols_mask, other=0).to(tl.int1)

        active = cols_mask & mask_vals
        masked_row = tl.where(active, row * scale, -float("inf"))

        row_max = tl.max(masked_row, axis=0)
        shifted = masked_row - row_max
        numerator = tl.exp(shifted)
        denominator = tl.sum(numerator, axis=0)
        log_denom = tl.log(denominator)
        log_probs = shifted - log_denom

        output = tl.where(mask_vals, log_probs, masked_output)

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, output, mask=cols_mask)


def generated_kernel(*task_inputs):
    x, mask, params = task_inputs

    x = x.detach().contiguous()
    mask = mask.detach().contiguous()

    n_rows, n_cols = (int(dim) for dim in x.shape)
    y = torch.empty_like(x)

    block_size = triton.next_power_of_2(n_cols)
    scale = float(params["operation"]["scale"])
    masked_output = float(params["operation"]["masked_output"])

    masked_log_softmax_kernel[(n_rows, 1, 1)](
        y,
        x,
        mask,
        x.stride(0),
        y.stride(0),
        mask.stride(0),
        n_rows,
        n_cols,
        scale,
        masked_output,
        BLOCK_SIZE=block_size,
        num_stages=1,
    )
    return y
