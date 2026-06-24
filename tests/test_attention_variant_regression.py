from pathlib import Path

import pytest
import torch

from benchmarks.lib.config import REPO_ROOT
from kernmorph.pipeline import KernMorph


ATTENTION_VARIANTS = (
    "causal",
    "prefix_lm",
    "causal_blockwise_mask",
    "share_question_mask",
    "sliding_window",
    "global_sliding_window",
    "softcap",
    "relative_position",
    "relu_attention",
    "sigmoid_attention",
    "combo",
)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton synthesis regression")
@pytest.mark.parametrize("task_name", ATTENTION_VARIANTS)
def test_attention_variant_synthesis_regression(tmp_path, task_name):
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
