from __future__ import annotations

from pathlib import Path

import pytest
import torch

from benchmarks.lib.config import REPO_ROOT
from kernmorph.pipeline import KernMorph


NON_ATTENTION_SYNTHESIS_VARIANTS = (
    "embedding_position_pool",
    "matmul_bias_gelu",
    "moe_grouped_gemm_gate",
    "quant_gemm_per_channel",
    "rmsnorm_residual_affine",
    "softmax_masked_log",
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
    assert "@triton.jit" in candidate
    assert "torch.ops.aten" not in candidate
    if task_name == "embedding_position_pool":
        generated_body = candidate.split("def generated_kernel", 1)[1]
        assert "embedding_gather(" not in generated_body
        assert "_kernmorph_delta_" in generated_body
    if task_name == "rmsnorm_residual_affine":
        assert "def _rms_norm_fwd_kernel" in candidate
