import torch

import triton
import triton.language as tl


@triton.jit
def _rms_norm_fwd_kernel(
    X,
    R,
    Y,
    W,
    B,
    stride,
    N,
    eps,
    residual_scale,
    BLOCK_SIZE: tl.constexpr,
    AFFINE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * stride + cols, mask=mask, other=0.0).to(tl.float32)

    y = x + r * residual_scale
    y = tl.where(mask, y, 0.0)

    rms = tl.rsqrt(tl.sum(y * y, axis=0) / N + eps)
    y = y * rms

    if AFFINE:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w + b

    tl.store(Y + row * stride + cols, y, mask=mask)


def generated_kernel(*task_inputs):
    x, residual, weight, bias, params = task_inputs

    x = x.detach().contiguous()
    residual = residual.detach().contiguous()
    weight = weight.detach().contiguous()
    bias = bias.detach().contiguous()

    op = params["operation"]
    eps = float(op["eps"])
    residual_scale = float(op["residual_scale"])
    affine = bool(op["affine"])

    y = torch.empty_like(x)

    x_arg = x.reshape(-1, x.shape[-1])
    residual_arg = residual.reshape(-1, residual.shape[-1])
    M, N = (int(dim) for dim in x_arg.shape)

    block_size = triton.next_power_of_2(N)
    num_warps = min(max(block_size // 256, 1), 8)

    _rms_norm_fwd_kernel[(M,)](
        x_arg,
        residual_arg,
        y,
        weight,
        bias,
        x_arg.stride(0),
        N,
        eps,
        residual_scale,
        BLOCK_SIZE=block_size,
        AFFINE=affine,
        num_warps=num_warps,
        num_ctas=1,
    )

    return y


def run_kernmorph_source(x, residual, weight, bias, params):
    return generated_kernel(x, residual, weight, bias, params)
