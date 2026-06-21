from pathlib import Path

import pytest

from benchmarks.lib.config import REPO_ROOT
from kernmorph.pipeline import KernMorph, SynthesisUnavailableError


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

CURRENTLY_UNSUPPORTED_VARIANTS = {
    "relative_position",
}


@pytest.mark.parametrize("task_name", ATTENTION_VARIANTS)
def test_attention_variant_synthesis_regression(tmp_path, task_name):
    try:
        result = KernMorph().generate(
            REPO_ROOT / "benchmarks" / "tasks" / task_name,
            output_dir=tmp_path / "generated",
            force=True,
        )
    except SynthesisUnavailableError as exc:
        assert task_name in CURRENTLY_UNSUPPORTED_VARIANTS
        assert "no candidate passed verification" in str(exc)
        return

    synthesis = result["pipeline"]["synthesis"]
    candidate = Path(result["candidate_path"]).read_text(encoding="utf-8")

    assert task_name not in CURRENTLY_UNSUPPORTED_VARIANTS
    assert synthesis["status"] == "available"
    assert synthesis["verification"]["status"] == "passed"
    assert "def generated_kernel" in candidate
    assert "_kernmorph_delta_" in candidate
