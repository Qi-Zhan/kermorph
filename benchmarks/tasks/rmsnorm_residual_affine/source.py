import torch

import triton
import triton.language as tl


@triton.jit
def _rms_norm_fwd_kernel(
    X,
    Y,
    W,
    stride,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, x, 0.0)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    y = x * rms * w
    tl.store(Y + row * stride + cols, y, mask=mask)


def run_kernmorph_source(x, residual, weight, bias, params):
    x = x.detach().contiguous()
    weight = weight.detach().contiguous()
    eps = float(params["operation"]["eps"])
    y = torch.empty_like(x)
    x_arg = x.reshape(-1, x.shape[-1])
    M, N = (int(dim) for dim in x_arg.shape)
    block_size = triton.next_power_of_2(N)
    num_warps = min(max(block_size // 256, 1), 8)
    _rms_norm_fwd_kernel[(M,)](
        x_arg,
        y,
        weight,
        x_arg.stride(0),
        N,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_ctas=1,
    )
    return y
