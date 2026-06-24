"""
Block Scaled Matrix Multiplication
==================================
This tutorial demonstrates a Triton implementation of block scaled matrix multiplication
which is generic over FP4 and FP8 formats on NVIDIA and AMD GPUs.
The tutorial supports OCP microscaling formats such as mxfp4 and mxfp8, and NVIDIA's nvfp4
(on NVIDIA GPUs) and mxfp4 (on AMD GPUs). These matrix multiplications are hardware-accelerated
using fifth-generation Tensor Cores on NVIDIA GPUs with compute capability 10, and by the CDNA4
matrix cores on AMD GPUs.
Users can run the tutorial with each of the supported formats by passing the `--format`
argument and can benchmark the performance of each by specifying matrix dimensions
and iteration steps.

.. code-block:: bash

    # FP4
    python 10-block-scaled-matmul.py --format nvfp4
    python 10-block-scaled-matmul.py --format mxfp4 --K_range 512 8192 --bench

    # FP8
    python 10-block-scaled-matmul.py --format mxfp8 --K_range 8192 16384 --K_step 2048 --bench

Future updates to this tutorial which support mixed precision block scaled matmul are planned.
"""
import argparse
import torch
import triton
import triton.language as tl
import triton.profiler as proton
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor

@triton.jit
def _kernmorph_delta_1_pre(__load_arg0_1, __load_arg1_1, __load_arg2_1):
    return (__load_arg1_1 - __load_arg0_1.to(tl.float32)) * __load_arg2_1

@triton.jit
def _kernmorph_delta_1_post(__load_arg4_1, __load_buf1):
    return tl.maximum(__load_buf1 + __load_arg4_1, 0.0)

def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == 'cuda'

def is_hip_cdna4():
    target = triton.runtime.driver.active.get_current_target()
    return target is not None and target.backend == 'hip' and (target.arch == 'gfx950')

def supports_block_scaling():
    return is_cuda() and torch.cuda.get_device_capability()[0] in [10, 11] or is_hip_cdna4()
if __name__ == '__main__' and is_cuda() and (torch.cuda.get_device_capability()[0] in [10, 11]):
    from triton._C.libtriton import nvidia
    cublas_workspace = torch.empty(32 * 1024 * 1024, device='cuda', dtype=torch.uint8)
    cublas = nvidia.cublas.CublasLt(cublas_workspace)
else:
    cublas = None

def _matmul_launch_metadata(grid, kernel, args):
    ret = {}
    M, N, K = (args['M'], args['N'], args['K'])
    kernel_name = kernel.name
    if 'ELEM_PER_BYTE_A' and 'ELEM_PER_BYTE_B' and ('VEC_SIZE' in args):
        if args['ELEM_PER_BYTE_A'] == 1 and args['ELEM_PER_BYTE_B'] == 1:
            kernel_name += '_mxfp8'
        elif args['ELEM_PER_BYTE_A'] == 1 and args['ELEM_PER_BYTE_B'] == 2:
            kernel_name += '_mixed'
        elif args['ELEM_PER_BYTE_A'] == 2 and args['ELEM_PER_BYTE_B'] == 2:
            if args['VEC_SIZE'] == 16:
                kernel_name += '_nvfp4'
            elif args['VEC_SIZE'] == 32:
                kernel_name += '_mxfp4'
    ret['name'] = f'{kernel_name} [M={M}, N={N}, K={K}]'
    ret['flops'] = 2.0 * M * N * K
    return ret

@triton.jit(launch_metadata=_matmul_launch_metadata)
def block_scaled_matmul_kernel(a_desc, a_scale_desc, b_desc, b_scale_desc, c_desc, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, output_type: tl.constexpr, ELEM_PER_BYTE_A: tl.constexpr, ELEM_PER_BYTE_B: tl.constexpr, VEC_SIZE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, rep_m: tl.constexpr, rep_n: tl.constexpr, rep_k: tl.constexpr, NUM_STAGES: tl.constexpr):
    if output_type == 0:
        output_dtype = tl.float32
    elif output_type == 1:
        output_dtype = tl.float16
    elif output_type == 2:
        output_dtype = tl.float8e4nv
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = pid_m * BLOCK_M
    offs_bn = pid_n * BLOCK_N
    offs_k_a = 0
    offs_k_b = 0
    offs_scale_m = pid_m * rep_m
    offs_scale_n = pid_n * rep_n
    offs_scale_k = 0
    MIXED_PREC: tl.constexpr = ELEM_PER_BYTE_A == 1 and ELEM_PER_BYTE_B == 2
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        a = a_desc.load([offs_am, offs_k_a])
        b = b_desc.load([offs_bn, offs_k_b])
        scale_a = a_scale_desc.load([0, offs_scale_m, offs_scale_k, 0, 0])
        scale_b = b_scale_desc.load([0, offs_scale_n, offs_scale_k, 0, 0])
        scale_a = scale_a.reshape(rep_m, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // VEC_SIZE)
        scale_b = scale_b.reshape(rep_n, rep_k, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BLOCK_N, BLOCK_K // VEC_SIZE)
        if MIXED_PREC:
            accumulator = tl.dot_scaled(a, scale_a, 'e4m3', b.T, scale_b, 'e2m1', accumulator)
        elif ELEM_PER_BYTE_A == 2 and ELEM_PER_BYTE_B == 2:
            accumulator = tl.dot_scaled(a, scale_a, 'e2m1', b.T, scale_b, 'e2m1', accumulator)
        else:
            accumulator = tl.dot_scaled(a, scale_a, 'e4m3', b.T, scale_b, 'e4m3', accumulator)
        offs_k_a += BLOCK_K // ELEM_PER_BYTE_A
        offs_k_b += BLOCK_K // ELEM_PER_BYTE_B
        offs_scale_k += rep_k
    c_desc.store([offs_am, offs_bn], accumulator.to(output_dtype))

def block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, dtype_dst, M, N, K, rep_m, rep_n, rep_k, configs):
    output = torch.empty((M, N), dtype=dtype_dst, device='cuda')
    if dtype_dst == torch.float32:
        dtype_dst = 0
    elif dtype_dst == torch.float16:
        dtype_dst = 1
    elif dtype_dst == torch.float8_e4m3fn:
        dtype_dst = 2
    else:
        raise ValueError(f'Unsupported dtype: {dtype_dst}')
    BLOCK_M = configs['BLOCK_SIZE_M']
    BLOCK_N = configs['BLOCK_SIZE_N']
    c_desc = TensorDescriptor.from_tensor(output, [BLOCK_M, BLOCK_N])
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    block_scaled_matmul_kernel[grid](a_desc, a_scale_desc, b_desc, b_scale_desc, c_desc, M, N, K, dtype_dst, configs['ELEM_PER_BYTE_A'], configs['ELEM_PER_BYTE_B'], configs['VEC_SIZE'], configs['BLOCK_SIZE_M'], configs['BLOCK_SIZE_N'], configs['BLOCK_SIZE_K'], rep_m, rep_n, rep_k, configs['num_stages'])
    return output

@triton.jit
def _kernmorph_quant_source_kernel(a, qweight, scales, output, zero_points, bias, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start_k in range(0, K, BLOCK_K):
        k_idx = start_k + offs_k
        a_vals = tl.load(a + offs_m[:, None] * K + k_idx[None, :], mask=(offs_m[:, None] < M) & (k_idx[None, :] < K), other=0.0).to(tl.float32)
        q_vals = tl.load(qweight + k_idx[:, None] * N + offs_n[None, :], mask=(k_idx[:, None] < K) & (offs_n[None, :] < N), other=0).to(tl.float32)
        scale_vals = tl.load(scales + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += tl.dot(a_vals, _kernmorph_delta_1_pre(tl.load(zero_points + offs_n[None, :]), q_vals, scale_vals[None, :]), input_precision='ieee')
    acc = _kernmorph_delta_1_post(tl.load(bias + offs_n[None, :]), acc)
    tl.store(output + offs_m[:, None] * N + offs_n[None, :], acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

def generated_kernel(a, qweight, scales, zero_points, bias, params):
    a = a.detach().contiguous()
    qweight = qweight.detach().contiguous()
    scales = scales.detach().contiguous()
    M, K = (int(dim) for dim in a.shape)
    N = int(qweight.shape[1])
    output = torch.empty((M, N), device=a.device, dtype=a.dtype)
    block_m = min(16, triton.next_power_of_2(M))
    block_n = min(16, triton.next_power_of_2(N))
    block_k = min(32, triton.next_power_of_2(K))
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _kernmorph_quant_source_kernel[grid](a, qweight, scales, output, zero_points, bias, M, K, N, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k)
    return output

def cublas_block_scaled_matmul(a, a_scale, b, b_scale, block_scale_type='mxfp8'):
    """
    cuBLAS block-scaled matmul baseline.

    Args:
        a: Input matrix A
            - For mxfp8: (M, K) in FP8 E4M3
            - For nvfp4: (M, K//2) in uint8 packed FP4 (2 elements per byte)
        a_scale: Scale factors for A
            - For mxfp8: E8M0 scales (flattened)
            - For nvfp4: FP8 E4M3 scales in cublas layout (M, K//16)
        b: Input matrix B
            - For mxfp8: (N, K) in FP8 E4M3
            - For nvfp4: (N, K//2) in uint8 packed FP4 (2 elements per byte)
        b_scale: Scale factors for B
            - For mxfp8: E8M0 scales (flattened)
            - For nvfp4: FP8 E4M3 scales in cublas layout (N, K//16)
        block_scale_type: Format type ("mxfp8" or "nvfp4")

    Returns:
        output: Result matrix (M, N) in FP16
    """
    M, K_a = a.shape
    N, K_b = b.shape
    if block_scale_type == 'mxfp8':
        assert K_a == K_b, 'K dimensions must match'
        assert a.dtype == torch.float8_e4m3fn, 'Only FP8 E4M3 inputs supported for mxfp8'
        assert b.dtype == torch.float8_e4m3fn, 'Only FP8 E4M3 inputs supported for mxfp8'
        output = torch.empty((M, N), dtype=torch.float16, device='cuda')
        cublas.block_scaled_matmul_mxfp8(a, b, output, a_scale, b_scale)
    elif block_scale_type == 'nvfp4':
        assert K_a == K_b, 'K dimensions must match'
        assert a.dtype == torch.uint8, 'Only uint8 packed FP4 inputs supported for nvfp4'
        assert b.dtype == torch.uint8, 'Only uint8 packed FP4 inputs supported for nvfp4'
        output = torch.empty((M, N), dtype=torch.float16, device='cuda')
        cublas.block_scaled_matmul_nvfp4(a, b, output, a_scale, b_scale)
    else:
        raise ValueError(f'Unsupported block_scale_type: {block_scale_type}')
    return output

def initialize_block_scaled(M, N, K, block_scale_type='nvfp4', compute_reference=False):
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 256 if 'fp4' in block_scale_type else 128
    VEC_SIZE = 16 if block_scale_type == 'nvfp4' else 32
    assert block_scale_type in ['nvfp4', 'mxfp4', 'mxfp8', 'mixed'], f'Invalid block scale type: {block_scale_type}'
    ELEM_PER_BYTE_A = 2 if 'fp4' in block_scale_type else 1
    ELEM_PER_BYTE_B = 1 if block_scale_type == 'mxfp8' else 2
    device = 'cuda'
    a_ref = MXFP4Tensor(size=(M, K), device=device).random()
    b_ref = MXFP4Tensor(size=(N, K), device=device).random()
    if block_scale_type in ['mxfp8', 'mixed']:
        a_ref = a_ref.to(torch.float32)
        a = a_ref.to(torch.float8_e4m3fn)
    else:
        a = a_ref.to_packed_tensor(dim=1)
    if block_scale_type == 'mxfp8':
        b_ref = b_ref.to(torch.float32)
        b = b_ref.to(torch.float8_e4m3fn)
    else:
        b = b_ref.to_packed_tensor(dim=1)
    b_ref = b_ref.to(torch.float32).T
    a_desc = TensorDescriptor.from_tensor(a, [BLOCK_M, BLOCK_K // ELEM_PER_BYTE_A])
    b_desc = TensorDescriptor.from_tensor(b, [BLOCK_N, BLOCK_K // ELEM_PER_BYTE_B])
    a_scale_shape = [M // 128, K // VEC_SIZE // 4, 32, 16]
    b_scale_shape = [N // 128, K // VEC_SIZE // 4, 32, 16]
    epsilon = 1e-08
    a_scale = torch.rand(a_scale_shape, device=device) + epsilon
    b_scale = torch.rand(b_scale_shape, device=device) + epsilon
    a_scale_orig = a_scale.clone()
    b_scale_orig = b_scale.clone()
    if block_scale_type == 'nvfp4':
        a_scale = a_scale.to(torch.float8_e4m3fn)
        b_scale = b_scale.to(torch.float8_e4m3fn)
        a_scale_ref = a_scale
        b_scale_ref = b_scale
    elif block_scale_type in ['mxfp4', 'mxfp8', 'mixed']:
        a_scale_ref = MXScaleTensor(a_scale)
        b_scale_ref = MXScaleTensor(b_scale)
        a_scale = a_scale_ref.data
        b_scale = b_scale_ref.data
    rep_m = BLOCK_M // 128
    rep_n = BLOCK_N // 128
    rep_k = BLOCK_K // VEC_SIZE // 4
    a_scale_block_shape = [1, rep_m, rep_k, 2, 256]
    b_scale_block_shape = [1, rep_n, rep_k, 2, 256]
    a_scale = a_scale.reshape(1, a_scale_shape[0], a_scale.shape[1], 2, 256)
    b_scale = b_scale.reshape(1, b_scale_shape[0], b_scale.shape[1], 2, 256)
    a_scale_desc = TensorDescriptor.from_tensor(a_scale, block_shape=a_scale_block_shape)
    b_scale_desc = TensorDescriptor.from_tensor(b_scale, block_shape=b_scale_block_shape)
    reference = None
    if compute_reference:
        a_scale_ref = a_scale_ref.to(torch.float32)
        b_scale_ref = b_scale_ref.to(torch.float32)

        def unpack_scale(packed):
            packed = packed.reshape(*packed.shape[:-2], 32, 4, 4)
            num_chunk_m, num_chunk_k, _, _, _ = packed.shape
            return packed.permute(0, 3, 2, 1, 4).reshape(num_chunk_m * 128, num_chunk_k * 4).contiguous()
        a_scale_ref = unpack_scale(a_scale_ref).repeat_interleave(VEC_SIZE, dim=1)[:M, :K]
        b_scale_ref = unpack_scale(b_scale_ref).repeat_interleave(VEC_SIZE, dim=1).T.contiguous()[:K, :N]
        reference = torch.matmul(a_ref.to(torch.float32) * a_scale_ref, b_ref * b_scale_ref)
    configs = {'BLOCK_SIZE_M': BLOCK_M, 'BLOCK_SIZE_N': BLOCK_N, 'BLOCK_SIZE_K': BLOCK_K, 'num_stages': 4, 'ELEM_PER_BYTE_A': ELEM_PER_BYTE_A, 'ELEM_PER_BYTE_B': ELEM_PER_BYTE_B, 'VEC_SIZE': VEC_SIZE}
    if block_scale_type == 'mxfp8':
        a_scale_cublas = a_scale.contiguous().flatten()
        b_scale_cublas = b_scale.contiguous().flatten()
    elif block_scale_type == 'nvfp4':
        a_scale_orig = a_scale_orig.to(torch.float8_e4m3fn)
        b_scale_orig = b_scale_orig.to(torch.float8_e4m3fn)
        a_scale_cublas = a_scale_orig.contiguous().flatten()
        b_scale_cublas = b_scale_orig.contiguous().flatten()
    else:
        a_scale_cublas = None
        b_scale_cublas = None
    return (a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, reference, a, b, a_scale_cublas, b_scale_cublas)

def validate_block_scaled(M, N, K, block_scale_type='nvfp4'):
    results = initialize_block_scaled(M, N, K, block_scale_type, compute_reference=True)
    a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, reference = results[:9]
    a, b, a_scale_cublas, b_scale_cublas = results[9:]
    output = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n, rep_k, configs)
    torch.testing.assert_close(reference, output.to(torch.float32), atol=0.001, rtol=0.001)
    if cublas and block_scale_type in ['mxfp8', 'nvfp4']:
        cublas_output = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas, block_scale_type=block_scale_type)
        torch.testing.assert_close(reference, cublas_output.to(torch.float32), atol=0.001, rtol=0.001)
        print(f'✅ (pass {block_scale_type} - Triton and cuBLAS)')
    else:
        print(f'✅ (pass {block_scale_type} - Triton only)')

def bench_block_scaled(K, block_scale_type='nvfp4', reps=10, warmup_reps=10):
    assert K % 128 == 0
    M = 8192
    N = 8192
    print(f'Problem Shape = {M}x{N}x{K}')
    results = initialize_block_scaled(M, N, K, block_scale_type, compute_reference=False)
    a_desc, a_scale_desc, b_desc, b_scale_desc, rep_m, rep_n, rep_k, configs, _ = results[:9]
    a, b, a_scale_cublas, b_scale_cublas = results[9:]
    for _ in range(warmup_reps):
        _ = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n, rep_k, configs)
        if cublas is not None and supports_block_scaling() and (block_scale_type in ['mxfp8', 'nvfp4']):
            _ = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas, block_scale_type=block_scale_type)
    proton.activate()
    for _ in range(reps):
        _ = block_scaled_matmul(a_desc, a_scale_desc, b_desc, b_scale_desc, torch.float16, M, N, K, rep_m, rep_n, rep_k, configs)
        if cublas is not None and supports_block_scaling() and (block_scale_type in ['mxfp8', 'nvfp4']):
            bytes_per_elem = a.element_size()
            K_bytes = K if block_scale_type == 'mxfp8' else K // 2
            with proton.scope(f'cublas [M={M}, N={N}, K={K}]', {'bytes': bytes_per_elem * (M * K_bytes + N * K_bytes + M * N), 'flops': 2.0 * M * N * K}):
                _ = cublas_block_scaled_matmul(a, a_scale_cublas, b, b_scale_cublas, block_scale_type=block_scale_type)
    proton.deactivate()
    print('Done benchmarking')

def show_profile(profile_name):
    import triton.profiler.viewer as proton_viewer
    metric_names = ['time/ms']
    metric_names = ['tflop/s'] + metric_names
    file_name = f'{profile_name}.hatchet'
    tree, metrics = proton_viewer.parse(metric_names, file_name)
    proton_viewer.print_tree(tree, metrics)

@triton.jit
def block_scaled_matmul_kernel_cdna4(a_ptr, b_ptr, c_ptr, a_scales_ptr, b_scales_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_ck, stride_cm, stride_cn, stride_asm, stride_ask, stride_bsn, stride_bsk, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, mfma_nonkdim: tl.constexpr):
    """Kernel for computing the matmul C = A x B.
    A and B inputs are in the microscale fp4 (mxfp4) format.
    A_scales and B_scales are in e8m0 format.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    SCALE_GROUP_SIZE: tl.constexpr = 32
    num_k_iter = tl.cdiv(K, BLOCK_K // 2)
    offs_k = tl.arange(0, BLOCK_K // 2)
    offs_k_split = offs_k
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    offs_asn = (pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)) % N
    offs_ks = tl.arange(0, BLOCK_K // SCALE_GROUP_SIZE * 32)
    b_scale_ptrs = b_scales_ptr + offs_asn[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk
    offs_asm = (pid_m * (BLOCK_M // 32) + tl.arange(0, BLOCK_M // 32)) % M
    a_scale_ptrs = a_scales_ptr + offs_asm[:, None] * stride_asm + offs_ks[None, :] * stride_ask
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, num_k_iter):
        if mfma_nonkdim == 32:
            a_scales = tl.load(a_scale_ptrs).reshape(BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4, 1).permute(0, 3, 1, 4, 2, 5).reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            b_scales = tl.load(b_scale_ptrs).reshape(BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 2, 32, 4, 1).permute(0, 3, 1, 4, 2, 5).reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)
        elif mfma_nonkdim == 16:
            a_scales = tl.load(a_scale_ptrs).reshape(BLOCK_M // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2, 1).permute(0, 5, 3, 1, 4, 2, 6).reshape(BLOCK_M, BLOCK_K // SCALE_GROUP_SIZE)
            b_scales = tl.load(b_scale_ptrs).reshape(BLOCK_N // 32, BLOCK_K // SCALE_GROUP_SIZE // 8, 4, 16, 2, 2, 1).permute(0, 5, 3, 1, 4, 2, 6).reshape(BLOCK_N, BLOCK_K // SCALE_GROUP_SIZE)
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, cache_modifier=None)
        accumulator += tl.dot_scaled(a, a_scales, 'e2m1', b, b_scales, 'e2m1')
        a_ptrs += BLOCK_K // 2 * stride_ak
        b_ptrs += BLOCK_K // 2 * stride_bk
        a_scale_ptrs += BLOCK_K * stride_ask
        b_scale_ptrs += BLOCK_K * stride_bsk
    c = accumulator.to(c_ptr.type.element_ty)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask, cache_modifier='.wt')

def shuffle_scales_cdna4(scales: torch.Tensor, mfma_nonkdim: int):
    scales_shuffled = scales.clone()
    sm, sn = scales_shuffled.shape
    if mfma_nonkdim == 32:
        scales_shuffled = scales_shuffled.view(sm // 32, 32, sn // 8, 4, 2, 1)
        scales_shuffled = scales_shuffled.permute(0, 2, 4, 1, 3, 5).contiguous()
    elif mfma_nonkdim == 16:
        scales_shuffled = scales_shuffled.view(sm // 32, 2, 16, sn // 8, 2, 4, 1)
        scales_shuffled = scales_shuffled.permute(0, 3, 5, 2, 4, 1, 6).contiguous()
    scales_shuffled = scales_shuffled.view(sm // 32, sn * 32)
    return scales_shuffled

def initialize_block_scaled_amd(M, N, K, mfma_nonkdim):
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 256
    configs = {'BLOCK_M': BLOCK_M, 'BLOCK_N': BLOCK_N, 'BLOCK_K': BLOCK_K, 'num_stages': 2, 'num_warps': 8, 'mfma_nonkdim': mfma_nonkdim}
    torch.manual_seed(5)
    x = MXFP4Tensor(size=(M, K), device='cuda').random()
    w = MXFP4Tensor(size=(N, K), device='cuda').random()
    x_scales = torch.randint(124, 128, (K // 32, M), dtype=torch.uint8, device='cuda')
    w_scales = torch.randint(124, 128, (K // 32, N), dtype=torch.uint8, device='cuda')
    x_scales = x_scales.T
    w_scales = w_scales.T
    x_scales_shuffled = shuffle_scales_cdna4(x_scales, configs['mfma_nonkdim'])
    w_scales_shuffled = shuffle_scales_cdna4(w_scales, configs['mfma_nonkdim'])
    return (x, w, x_scales, w_scales, x_scales_shuffled, w_scales_shuffled, configs)

def validate_block_scaled_amd(M, N, K, block_scale_type='mxfp4', mfma_nonkdim=16):

    def e8m0_to_f32(x):
        x_f32 = 2 ** (x - 127).to(torch.float32)
        x_f32[x_f32 == 128] = float('nan')
        return x_f32

    def run_torch(x, w, x_scales, w_scales, dtype):
        x_f32 = x.to(torch.float32)
        w_f32 = w.to(torch.float32)
        x_scales = x_scales.repeat_interleave(32, dim=1).to(torch.float32)
        x_scales_f32 = e8m0_to_f32(x_scales)
        x_f32 = x_f32 * x_scales_f32
        w_scales = w_scales.repeat_interleave(32, dim=1).to(torch.float32)
        w_scales_f32 = e8m0_to_f32(w_scales)
        w_f32 = w_f32 * w_scales_f32
        return torch.mm(x_f32, w_f32.T).to(dtype)
    x_mxfp4, w_mxfp4, x_scales, w_scales, x_scales_triton, w_scales_triton, configs = initialize_block_scaled_amd(M, N, K, mfma_nonkdim)
    x = x_mxfp4.to_packed_tensor(dim=1)
    w = w_mxfp4.to_packed_tensor(dim=1)
    triton_out = torch.empty((M, N), device=x.device)
    triton_out = block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs)
    triton_out = triton_out.to(torch.float32)
    torch_out = run_torch(x_mxfp4, w_mxfp4, x_scales, w_scales, torch.float32)
    torch.testing.assert_close(torch_out, triton_out)
    print(f'✅ (pass {block_scale_type}, mfma_nonk_dim {mfma_nonkdim})')

def block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs):
    M, K = x.shape
    N, K = w.shape
    w = w.T
    triton_out = torch.empty((M, N), device=x.device)
    kernel_kwargs = {}
    kernel_kwargs['matrix_instr_nonkdim'] = configs['mfma_nonkdim']
    BLOCK_M = configs['BLOCK_M']
    BLOCK_N = configs['BLOCK_N']
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    triton_out = torch.empty((M, N), device='cuda')
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    block_scaled_matmul_kernel_cdna4[grid](x, w, triton_out, x_scales_triton, w_scales_triton, M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1), 0, triton_out.stride(0), triton_out.stride(1), x_scales_triton.stride(0), x_scales_triton.stride(1), w_scales_triton.stride(0), w_scales_triton.stride(1), BLOCK_M, BLOCK_N, configs['BLOCK_K'], configs['mfma_nonkdim'], num_warps=configs['num_warps'], num_stages=configs['num_stages'], **kernel_kwargs)
    triton_out = triton_out.to(torch.float32)
    return triton_out

def bench_block_scaled_amd(K, block_scale_type='mxfp4', reps=10, mfma_nonkdim=16):
    assert K % 128 == 0
    M = 8192
    N = 8192
    print(f'Problem Shape = {M}x{N}x{K}')
    x_mxfp4, w_mxfp4, x_scales, w_scales, x_scales_triton, w_scales_triton, configs = initialize_block_scaled_amd(M, N, K, mfma_nonkdim)
    x = x_mxfp4.to_packed_tensor(dim=1)
    w = w_mxfp4.to_packed_tensor(dim=1)
    proton.activate()
    for _ in range(reps):
        _ = block_scaled_matmul_amd(x, w, x_scales_triton, w_scales_triton, configs)
    proton.deactivate()
    print('Done benchmarking')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-K', type=int, required=False, default=512)
    parser.add_argument('--K_range', type=int, nargs=2)
    parser.add_argument('--K_step', type=int, default=512)
    parser.add_argument('--bench', action='store_true', default=True)
    parser.add_argument('--format', type=str, choices=['mxfp4', 'nvfp4', 'mxfp8', 'mixed'], default='nvfp4')
    args = parser.parse_args()
    if not supports_block_scaling():
        print('⛔ This example requires GPU support for block scaled matmul')
    else:
        if args.K and args.K_range is None:
            args.K_range = [args.K, args.K]
            args.K_step = 1
        torch.manual_seed(42)
        if is_cuda():
            validate_block_scaled(8192, 8192, 8192, block_scale_type=args.format)
        elif is_hip_cdna4():
            assert args.format == 'mxfp4', 'AMD tutorial only supports mxpf4 format currently'
            validate_block_scaled_amd(8192, 8192, 8192, block_scale_type=args.format, mfma_nonkdim=16)
            validate_block_scaled_amd(8192, 8192, 8192, block_scale_type=args.format, mfma_nonkdim=32)
        if args.bench:
            proton.start('block_scaled_matmul', hook='triton')
            proton.deactivate()
            for K in range(args.K_range[0], args.K_range[1] + 1, args.K_step):
                if is_cuda():
                    bench_block_scaled(K, reps=10000, block_scale_type=args.format)
                elif is_hip_cdna4():
                    bench_block_scaled_amd(K, reps=10000, block_scale_type=args.format, mfma_nonkdim=16)
                    bench_block_scaled_amd(K, reps=10000, block_scale_type=args.format, mfma_nonkdim=32)
            proton.finalize()
            show_profile('block_scaled_matmul')
