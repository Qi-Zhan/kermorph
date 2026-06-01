import numpy as np
import torch
import triton
import triton.language as tl

from kernmorph.triton import interpret_kernel_with_values
from kernmorph.triton.values import capture_value, start_capture, stop_capture


@triton.jit
def _capture_vector_kernel(x, y, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x_vals = tl.load(x + offsets, mask=mask, other=0.0)
    y_vals = tl.load(y + offsets, mask=mask, other=0.0)
    z_vals = x_vals + y_vals
    tl.store(out + offsets, z_vals, mask=mask)


@triton.jit
def _capture_loop_kernel(out, n, BLOCK: tl.constexpr, STEPS: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start_n in tl.range(0, STEPS):
        inc = offsets + start_n
        acc = acc + inc
    tl.store(out + offsets, acc, mask=mask)


def test_interpret_kernel_with_values_captures_multiple_program_instances():
    n = 10
    block = 4
    x = torch.arange(n, dtype=torch.float32)
    y = torch.arange(n, dtype=torch.float32) + 10.0
    out = torch.empty_like(x)

    capture = interpret_kernel_with_values(
        _capture_vector_kernel,
        (triton.cdiv(n, block),),
        x,
        y,
        out,
        n,
        BLOCK=block,
    )

    torch.testing.assert_close(out, x + y)
    offsets = capture.by_name("offsets")
    assert {snapshot.program_id for snapshot in offsets} == {(0, 0, 0), (1, 0, 0), (2, 0, 0)}
    assert offsets[0].grid == (3, 1, 1)
    np.testing.assert_array_equal(offsets[0].value, np.array([0, 1, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(offsets[1].value, np.array([4, 5, 6, 7], dtype=np.int32))
    np.testing.assert_array_equal(offsets[2].value, np.array([8, 9, 10, 11], dtype=np.int32))


def test_interpret_kernel_with_values_records_loop_snapshots():
    n = 4
    block = 4
    steps = 3
    out = torch.empty(n, dtype=torch.float32)

    capture = interpret_kernel_with_values(_capture_loop_kernel, (1,), out, n, BLOCK=block, STEPS=steps)

    torch.testing.assert_close(out, torch.tensor([3.0, 6.0, 9.0, 12.0]))
    acc_snapshots = capture.by_name("acc")
    loop_acc = [snapshot for snapshot in acc_snapshots if "start_n" in snapshot.loop_vars]
    assert [snapshot.loop_vars["start_n"] for snapshot in loop_acc] == [0, 1, 2]
    np.testing.assert_array_equal(loop_acc[0].value, np.array([0, 1, 2, 3], dtype=np.float32))
    np.testing.assert_array_equal(loop_acc[1].value, np.array([1, 3, 5, 7], dtype=np.float32))
    np.testing.assert_array_equal(loop_acc[2].value, np.array([3, 6, 9, 12], dtype=np.float32))


def test_capture_value_copies_runtime_arrays():
    array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    holder = type("Holder", (), {})()
    holder.handle = type("Handle", (), {"data": array})()

    capture = start_capture()
    try:
        capture_value("x", holder, line=123, fn_name="fn", filename="file.py")
        array[:] = 0.0
    finally:
        stop_capture(capture)

    assert len(capture.snapshots) == 1
    np.testing.assert_array_equal(capture.snapshots[0].value, np.array([1.0, 2.0, 3.0], dtype=np.float32))
