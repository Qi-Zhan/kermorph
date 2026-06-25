import torch

import triton
import triton.language as tl
from triton.runtime import driver

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cdna():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx90a",
        "gfx908",
    )


@triton.jit
def masked_log_softmax_kernel(
    output_ptr,
    input_ptr,
    mask_ptr,
    input_row_stride,
    mask_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    scale,
    masked_output,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)

    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        col_offsets = tl.arange(0, BLOCK_SIZE)
        valid_cols = col_offsets < n_cols

        input_row_start_ptr = input_ptr + row_idx * input_row_stride
        mask_row_start_ptr = mask_ptr + row_idx * mask_row_stride

        input_ptrs = input_row_start_ptr + col_offsets
        mask_ptrs = mask_row_start_ptr + col_offsets

        row = tl.load(input_ptrs, mask=valid_cols, other=0.0).to(tl.float32)
        row_mask = tl.load(mask_ptrs, mask=valid_cols, other=0).to(tl.int1)

        effective_mask = valid_cols & row_mask
        masked_row = tl.where(effective_mask, row * scale, -float("inf"))

        row_max = tl.max(masked_row, axis=0)
        row_minus_max = masked_row - row_max
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        log_denominator = tl.log(denominator)

        log_probs = row_minus_max - log_denominator
        output = tl.where(row_mask, log_probs, masked_output)

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, output, mask=valid_cols)


properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"]
SIZE_SMEM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]


def _launch_masked_log_softmax(x, mask, scale: float, masked_output: float):
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)

    y = torch.empty_like(x)

    masked_log_softmax_kernel[(n_rows, 1, 1)](
        y,
        x,
        mask,
        x.stride(0),
        mask.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        float(scale),
        float(masked_output),
        BLOCK_SIZE=block_size,
        num_stages=1,
    )
    return y


def generated_kernel(*task_inputs):
    x, mask, params = task_inputs

    x = x.detach().contiguous()
    mask = mask.detach().contiguous()

    operation = params["operation"]
    scale = float(operation["scale"])
    masked_output = float(operation["masked_output"])

    return _launch_masked_log_softmax(x, mask, scale, masked_output)


def run_kernmorph_source(x, mask, params):
    return generated_kernel(x, mask, params)
