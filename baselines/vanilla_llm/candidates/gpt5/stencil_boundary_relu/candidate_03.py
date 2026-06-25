import torch

import triton
import triton.language as tl


@triton.jit
def _stencil_target_kernel(
    x,
    coeffs,
    out,
    n,
    BLOCK_N: tl.constexpr,
    DILATION: tl.constexpr,
    DO_RELU: tl.constexpr,
):
    batch_id = tl.program_id(0)
    block_id = tl.program_id(1)
    offsets = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offsets < n

    base = batch_id * n

    center = tl.load(x + base + offsets, mask=valid, other=0.0).to(tl.float32)

    left_offsets = offsets - DILATION
    right_offsets = offsets + DILATION

    use_neighbors: tl.constexpr = DILATION > 0
    left_valid = valid & (offsets >= DILATION)
    right_valid = valid & (right_offsets < n)

    left = tl.load(x + base + left_offsets, mask=left_valid & use_neighbors, other=0.0).to(tl.float32)
    right = tl.load(x + base + right_offsets, mask=right_valid & use_neighbors, other=0.0).to(tl.float32)

    c0 = tl.load(coeffs + 0).to(tl.float32)
    c1 = tl.load(coeffs + 1).to(tl.float32)
    c2 = tl.load(coeffs + 2).to(tl.float32)

    y = c0 * left + c1 * center + c2 * right

    if DO_RELU:
        y = tl.maximum(y, 0.0)

    tl.store(out + base + offsets, y, mask=valid)


def _stencil_target(x, coeffs, dilation: int, activation: str, block_n: int = 256):
    batch, n = x.shape
    out = torch.empty_like(x)

    # Reference semantics zero out both shifted neighbors when dilation >= n.
    # Passing an effective dilation larger than n naturally makes all masks false.
    effective_dilation = int(dilation)
    do_relu = activation == "relu"

    grid = (batch, triton.cdiv(n, block_n))
    _stencil_target_kernel[grid](
        x,
        coeffs,
        out,
        n=n,
        BLOCK_N=block_n,
        DILATION=effective_dilation,
        DO_RELU=do_relu,
    )
    return out


def generated_kernel(*task_inputs):
    x, coeffs, params = task_inputs
    dilation = int(params["operation"]["dilation"])
    activation = params["operation"]["activation"]
    block_n = min(256, triton.next_power_of_2(int(x.shape[1])))
    return _stencil_target(x.contiguous(), coeffs.contiguous(), dilation, activation, block_n=block_n)
