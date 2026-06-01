import torch
import triton
import triton.language as tl

from kernmorph.triton import interpret_kernel, unwrap_python_kernel


@triton.jit
def _double(x):
    return x + x


@triton.jit
def _vector_add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x_vals = tl.load(x + offsets, mask=mask, other=0.0)
    y_vals = tl.load(y + offsets, mask=mask, other=0.0)
    tl.store(out + offsets, _double(x_vals) + y_vals, mask=mask)


def test_unwrap_python_kernel_returns_raw_function():
    raw_fn = unwrap_python_kernel(_vector_add_kernel)

    assert raw_fn.__name__ == "_vector_add_kernel"


def test_interpret_kernel_runs_with_numpy_handles_and_jit_helper():
    n = 17
    block = 8
    x = torch.arange(n, dtype=torch.float32)
    y = torch.arange(n, dtype=torch.float32) + 0.5
    out = torch.empty_like(x)

    interpret_kernel(_vector_add_kernel, (triton.cdiv(n, block),), x, y, out, n, BLOCK=block)

    torch.testing.assert_close(out, x * 2 + y)
