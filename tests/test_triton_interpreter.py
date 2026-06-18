import torch
import triton
import triton.language as tl

from kernmorph.triton import interpret_callable, interpret_kernel, unwrap_python_kernel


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


@triton.jit
def _mask_helper(x, row_idx, col_idx):
    return tl.where(~(col_idx > row_idx), x, -float("inf"))


@triton.jit
def _where_helper_kernel(out, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    row_idx = offsets[:, None]
    col_idx = offsets[None, :]
    values = tl.zeros([BLOCK, BLOCK], dtype=tl.float32) + 1.0
    masked = _mask_helper(values, row_idx, col_idx)
    tl.store(out + row_idx * BLOCK + col_idx, masked)


@triton.autotune(configs=[triton.Config({"BLOCK": 8}, num_warps=1)], key=["n"])
@triton.jit
def _autotuned_copy_kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=0.0)
    tl.store(out + offsets, values, mask=mask)


def _run_autotuned_copy(x, out, n):
    _autotuned_copy_kernel[(triton.cdiv(n, 8),)](x, out, n)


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


def test_interpret_kernel_runs_jit_helper_with_bool_where_mask():
    block = 4
    out = torch.empty((block, block), dtype=torch.float32)

    interpret_kernel(_where_helper_kernel, (1,), out, BLOCK=block)

    expected = torch.full((block, block), float("-inf"))
    expected = torch.tril(torch.ones_like(expected))
    expected[expected == 0] = float("-inf")
    torch.testing.assert_close(out, expected)


def test_interpret_callable_runs_autotuned_kernel_with_config_meta():
    n = 17
    x = torch.arange(n, dtype=torch.float32)
    out = torch.empty_like(x)

    interpret_callable(_run_autotuned_copy, x, out, n)

    torch.testing.assert_close(out, x)
