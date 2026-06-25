import torch
import triton
import triton.language as tl


@triton.jit
def _masked_log_softmax_kernel(
    output_ptr,
    input_ptr,
    mask_ptr,
    input_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    mask_row_stride: tl.constexpr,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    scale: tl.constexpr,
    masked_output: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        col_offsets = tl.arange(0, BLOCK_SIZE)
        col_mask = col_offsets < n_cols

        input_ptrs = input_ptr + row_idx * input_row_stride + col_offsets
        mask_ptrs = mask_ptr + row_idx * mask_row_stride + col_offsets

        x = tl.load(input_ptrs, mask=col_mask, other=0.0).to(tl.float32)
        m = tl.load(mask_ptrs, mask=col_mask, other=0).to(tl.int1)

        active = col_mask & m
        scaled = x * scale
        masked_scaled = tl.where(active, scaled, -float("inf"))

        row_max = tl.max(masked_scaled, axis=0)
        shifted = masked_scaled - row_max
        numerator = tl.exp(shifted)
        denominator = tl.sum(numerator, axis=0)
        log_denominator = tl.log(denominator)

        log_probs = shifted - log_denominator
        out = tl.where(active, log_probs, masked_output)

        output_ptrs = output_ptr + row_idx * output_row_stride + col_offsets
        tl.store(output_ptrs, out, mask=col_mask)


def generated_kernel(*task_inputs):
    x, mask, params = task_inputs

    x = x.detach().contiguous()
    mask = mask.detach().contiguous()

    n_rows, n_cols = (int(dim) for dim in x.shape)
    y = torch.empty_like(x)

    scale = float(params["operation"]["scale"])
    masked_output = float(params["operation"]["masked_output"])

    block_size = triton.next_power_of_2(n_cols)

    if block_size <= 64:
        num_warps = 4
    elif block_size <= 256:
        num_warps = 8
    else:
        num_warps = 16

    _masked_log_softmax_kernel[(n_rows, 1, 1)](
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
        num_warps=num_warps,
    )
    return y


def run_kernmorph_source(x, mask, params):
    return generated_kernel(x, mask, params)
