from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]

SOURCE_BOUNDARY_TASKS = (
    "embedding_position_pool",
    "stencil_boundary_relu",
)

BENCHMARK_SOURCE_LAUNCH_TASKS = (
    "matmul_bias_gelu",
)


def _load(path: Path, suffix: str):
    spec = importlib.util.spec_from_file_location(f"_kernmorph_test_{path.parent.name}_{suffix}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton source boundary checks")
@pytest.mark.parametrize("task_name", SOURCE_BOUNDARY_TASKS)
def test_benchmark_source_matches_source_reference(task_name):
    task_dir = REPO_ROOT / "benchmarks" / "tasks" / task_name
    inputs = _load(task_dir / "inputs.py", "inputs").make_kernmorph_inputs(device="cuda", dtype="fp32")
    source = _load(task_dir / "source.py", "source").run_kernmorph_source(*inputs)
    expected = _load(task_dir / "source_reference.py", "source_reference").source_reference(*inputs)
    torch.cuda.synchronize()

    assert source.shape == expected.shape
    assert torch.allclose(source.float(), expected.float(), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton source launch checks")
@pytest.mark.parametrize("task_name", BENCHMARK_SOURCE_LAUNCH_TASKS)
def test_benchmark_source_launches(task_name):
    task_dir = REPO_ROOT / "benchmarks" / "tasks" / task_name
    inputs = _load(task_dir / "inputs.py", "inputs").make_kernmorph_inputs(device="cuda", dtype="fp32")
    source = _load(task_dir / "source.py", "source").run_kernmorph_source(*inputs)
    torch.cuda.synchronize()

    a = inputs[0]
    b = inputs[1]
    assert torch.is_tensor(source)
    assert source.shape == (a.shape[0], b.shape[1])
    assert source.dtype == torch.float16
    assert torch.isfinite(source).all()
