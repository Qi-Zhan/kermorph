import torch
import triton
import triton.language as tl

@triton.jit
def _rms_norm_fwd_kernel(X, Y, W, stride, N, eps, residual, bias, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    __km_in_arg0_1 = tl.load(X + (row * stride + cols), mask=mask, other=0.0).to(tl.float32)
    __km_in_arg1_1 = tl.load(residual + (row * stride + cols), mask=mask, other=0.0).to(tl.float32)
    __km_in_arg2_1 = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    __km_in_arg3_1 = tl.load(bias + cols, mask=mask, other=0.0).to(tl.float32)
    __km_acc_buf0 = tl.sum((__km_in_arg1_1 + __km_in_arg0_1 * 1.0) * (__km_in_arg1_1 + __km_in_arg0_1 * 1.0), axis=0)
    __km_result = (__km_in_arg1_1 + __km_in_arg0_1 * 1.0) * tl.rsqrt(__km_acc_buf0 / N + eps) * __km_in_arg2_1 + __km_in_arg3_1
    tl.store(Y + tl.program_id(0) * stride + tl.arange(0, BLOCK_SIZE), __km_result, mask=mask)

def generated_kernel(x, residual, weight, bias, params):
    x = x.detach().contiguous()
    weight = weight.detach().contiguous()
    eps = float(params['operation']['eps'])
    y = torch.empty_like(x)
    x_arg = x.reshape(-1, x.shape[-1])
    M, N = (int(dim) for dim in x_arg.shape)
    block_size = triton.next_power_of_2(N)
    num_warps = min(max(block_size // 256, 1), 8)
    _rms_norm_fwd_kernel[M,](x_arg, y, weight, x_arg.stride(0), N, eps, residual, bias, BLOCK_SIZE=block_size, num_warps=num_warps, num_ctas=1)
    return y
