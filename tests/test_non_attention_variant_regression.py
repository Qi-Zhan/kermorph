from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from benchmarks.lib.config import REPO_ROOT
from kernmorph.pipeline import KernMorph


NON_ATTENTION_SYNTHESIS_VARIANTS = (
    "matmul_bias_gelu",
    "stencil_boundary_relu",
)

SOURCE_BOUNDARY_TASKS = (
    "embedding_position_pool",
    "stencil_boundary_relu",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton synthesis regression")
@pytest.mark.parametrize("task_name", NON_ATTENTION_SYNTHESIS_VARIANTS)
def test_non_attention_variant_synthesis_regression(tmp_path, task_name):
    result = KernMorph().generate(
        REPO_ROOT / "benchmarks" / "tasks" / task_name,
        output_dir=tmp_path / "generated",
        force=True,
    )

    synthesis = result["pipeline"]["synthesis"]
    candidate = Path(result["candidate_path"]).read_text(encoding="utf-8")

    assert synthesis["status"] == "available"
    assert synthesis["verification"]["status"] == "passed"
    assert "def generated_kernel" in candidate
    assert "_kernmorph_delta_" in candidate


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton source boundary checks")
@pytest.mark.parametrize("task_name", SOURCE_BOUNDARY_TASKS)
def test_non_attention_source_matches_source_reference(task_name):
    task_dir = REPO_ROOT / "benchmarks" / "tasks" / task_name
    inputs = _load(task_dir / "inputs.py", "inputs").make_kernmorph_inputs(device="cuda", dtype="fp32")
    source = _load(task_dir / "source.py", "source").run_kernmorph_source(*inputs)
    expected = _load(task_dir / "source_reference.py", "source_reference").source_reference(*inputs)
    torch.cuda.synchronize()

    assert source.shape == expected.shape
    assert torch.allclose(source.float(), expected.float(), atol=1e-5, rtol=1e-5)


def _load(path: Path, suffix: str):
    spec = importlib.util.spec_from_file_location(f"_kernmorph_test_{path.parent.name}_{suffix}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
