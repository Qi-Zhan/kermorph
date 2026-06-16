import torch
import pytest

from kernmorph.source_runtime import SourceRuntimeCaptureError, capture_source_triton_values_for_task


def test_source_runtime_uses_task_local_entrypoint(tmp_path):
    (tmp_path / "source.py").write_text(
        '''
import torch
import triton
import triton.language as tl


@triton.jit
def _entry_kernel(x, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x_vals = tl.load(x + offsets, mask=mask, other=0.0)
    z_vals = x_vals + 1.0
    tl.store(out + offsets, z_vals, mask=mask)


def run_kernmorph_source(x, params):
    out = torch.empty_like(x)
    block = 4
    _entry_kernel[(triton.cdiv(x.numel(), block),)](x, out, x.numel(), BLOCK=block)
    return out
''',
        encoding="utf-8",
    )

    result = capture_source_triton_values_for_task(
        tmp_path,
        (torch.arange(6, dtype=torch.float32), {}),
    )

    assert result.capture.by_name("z_vals")
    z_vals = result.capture.by_name("z_vals")[0]
    assert z_vals.source_node_id is not None
    assert z_vals.source_expr_id is not None
    assert z_vals.source_node_id in result.source_program.source_map


def test_source_runtime_raises_for_missing_entrypoint(tmp_path):
    (tmp_path / "source.py").write_text("def helper(): pass\n", encoding="utf-8")

    with pytest.raises(SourceRuntimeCaptureError, match="run_kernmorph_source"):
        capture_source_triton_values_for_task(tmp_path, ())
