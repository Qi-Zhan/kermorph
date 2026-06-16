import torch

import triton
import triton.language as tl


@triton.jit
def _stencil_source_kernel(
    x,
    coeffs,
    out,
    n: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch_id = tl.program_id(0)
    block_id = tl.program_id(1)
    offsets = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offsets < n

    center = tl.load(x + batch_id * n + offsets, mask=valid, other=0.0).to(tl.float32)
    left_offsets = offsets - 1
    right_offsets = offsets + 1
    left_valid = valid & (offsets >= 1)
    right_valid = right_offsets < n
    left = tl.load(x + batch_id * n + left_offsets, mask=left_valid, other=0.0).to(tl.float32)
    right = tl.load(x + batch_id * n + right_offsets, mask=right_valid, other=0.0).to(tl.float32)

    c0 = tl.load(coeffs + 0).to(tl.float32)
    c1 = tl.load(coeffs + 1).to(tl.float32)
    c2 = tl.load(coeffs + 2).to(tl.float32)
    y = c0 * left + c1 * center + c2 * right
    tl.store(out + batch_id * n + offsets, y, mask=valid)


def stencil_source(x, coeffs, block_n: int = 256):
    batch, n = x.shape
    out = torch.empty_like(x)
    grid = (batch, triton.cdiv(n, block_n))
    _stencil_source_kernel[grid](x, coeffs, out, n=n, BLOCK_N=block_n)
    return out


def run_kernmorph_source(x, coeffs, params):
    block_n = min(256, triton.next_power_of_2(int(x.shape[1])))
    return stencil_source(x.contiguous(), coeffs.contiguous(), block_n=block_n)
