"""
Fused Softmax
=============

In this tutorial, you will write a fused softmax operation that is significantly faster
than PyTorch's native op for a particular class of matrices: those whose rows can fit in
the GPU's SRAM.

In doing so, you will learn about:

* The benefits of kernel fusion for bandwidth-bound operations.

* Reduction operators in Triton.

"""
import torch
import triton
import triton.language as tl
from triton.runtime import driver
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == 'hip'

def is_cdna():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in ('gfx940', 'gfx941', 'gfx942', 'gfx90a', 'gfx908')

def naive_softmax(x):
    """Compute row-wise softmax of X using native pytorch

    We subtract the maximum element in order to avoid overflows. Softmax is invariant to
    this shift.
    """
    x_max = x.max(dim=1)[0]
    z = x - x_max[:, None]
    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1)
    ret = numerator / denominator[:, None]
    return ret

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, mask_1, BLOCK_SIZE: tl.constexpr, num_stages: tl.constexpr):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols
        __km_in_arg0_1 = tl.load(input_ptr + (row_idx * input_row_stride + col_offsets), mask=mask, other=0.0).to(tl.float32)
        __km_in_arg1_1 = tl.load(mask_1 + (row_idx * input_row_stride + col_offsets), mask=mask, other=False)
        __km_acc_buf0 = tl.max(tl.where(~__km_in_arg1_1, -float('inf'), __km_in_arg0_1 * 0.7071067811865476), axis=0)
        __km_acc_buf1 = tl.sum(tl.exp(tl.where(~__km_in_arg1_1, -float('inf'), __km_in_arg0_1 * 0.7071067811865476) - __km_acc_buf0), axis=0)
        __km_result = tl.where(__km_in_arg1_1, tl.where(~__km_in_arg1_1, -float('inf'), __km_in_arg0_1 * 0.7071067811865476) - __km_acc_buf0 - tl.log(__km_acc_buf1), 0.0)
        tl.store(output_ptr + row_idx * output_row_stride + tl.arange(0, BLOCK_SIZE), __km_result, mask=mask)
properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties['multiprocessor_count']
NUM_REGS = properties['max_num_regs']
SIZE_SMEM = properties['max_shared_mem']
WARP_SIZE = properties['warpSize']
target = triton.runtime.driver.active.get_current_target()
kernels = {}

def softmax(x):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 8
    num_stages = 4 if SIZE_SMEM > 200000 else 2
    y = torch.empty_like(x)
    kernel = softmax_kernel.warmup(y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE, num_stages=num_stages, num_warps=num_warps, grid=(1,))
    kernel._init_handles()
    n_regs = kernel.n_regs
    size_smem = kernel.metadata.shared
    if is_hip():
        NUM_GPRS = NUM_REGS
        if is_cdna():
            NUM_GPRS = NUM_REGS * 2
        MAX_NUM_THREADS = properties['max_threads_per_sm']
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // WARP_SIZE // n_regs, max_num_waves) // num_warps
    else:
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    num_programs = NUM_SM * occupancy
    num_programs = min(num_programs, n_rows)
    kernel[num_programs, 1, 1](y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE, num_stages)
    return y

def generated_kernel(x, mask, params):
    x = x.detach().contiguous()
    n_rows, n_cols = (int(dim) for dim in x.shape)
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    softmax_kernel[n_rows, 1, 1](y, x, x.stride(0), y.stride(0), n_rows, n_cols, mask, BLOCK_SIZE=block_size, num_stages=1)
    return y

@triton.testing.perf_report(triton.testing.Benchmark(x_names=['N'], x_vals=[128 * i for i in range(2, 100)], line_arg='provider', line_vals=['triton', 'torch', 'naive_softmax'], line_names=['Triton', 'Torch', 'Naive Softmax'], styles=[('blue', '-'), ('green', '-'), ('red', '-')], ylabel='GB/s', plot_name='softmax-performance', args={'M': 4096}))
def benchmark(M, N, provider):
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    stream = getattr(torch, DEVICE.type).Stream()
    getattr(torch, DEVICE.type).set_stream(stream)
    if provider == 'torch':
        ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1))
    if provider == 'triton':
        ms = triton.testing.do_bench(lambda: softmax(x))
    if provider == 'naive_softmax':
        ms = triton.testing.do_bench(lambda: naive_softmax(x))
    gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-09 / (ms * 0.001)
    return gbps(ms)
