from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import kernmorph.synthesis as synthesis
from kernmorph.synthesis import (
    ProgramCandidate,
    SynthesisConfig,
    SynthesisInputs,
    synthesize_candidate_for_task,
)
from kernmorph.pipeline import collect_synthesis_inputs_for_task


class _StaticGenerator:
    def __init__(self, *sources: str) -> None:
        self.sources = sources

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        for index, source in enumerate(self.sources):
            yield ProgramCandidate(name=f"static_{index}", source=source)


def test_synthesis_loop_reports_missing_default_candidate(tmp_path):
    synthesis_inputs = _make_simple_task(tmp_path)

    synthesis = synthesize_candidate_for_task(synthesis_inputs)

    assert synthesis.status == "unavailable"
    assert synthesis.reason == "candidate generator produced no candidates"
    assert synthesis.attempts == ()


def test_synthesis_loop_accepts_first_correct_candidate(tmp_path):
    synthesis_inputs = _make_simple_task(tmp_path)
    candidate_source = """
def generated_kernel(x, params):
    return x + float(params["offset"])
"""

    synthesis = synthesize_candidate_for_task(
        synthesis_inputs,
        generator=_StaticGenerator(candidate_source),
    )

    assert synthesis.status == "available"
    assert synthesis.candidate_source == candidate_source
    assert synthesis.verification is not None
    assert synthesis.verification["status"] == "passed"
    assert len(synthesis.attempts) == 1
    assert len(synthesis.verification["cases"]) == 1
    assert synthesis.verification["cases"][0]["label"] == "witness"


def test_default_generator_uses_synthesis_inputs_hook(tmp_path, monkeypatch):
    synthesis_inputs = _make_simple_task(tmp_path)
    seen = {}

    def fake_synthesize_candidate_source(inputs: SynthesisInputs, function_name: str) -> str:
        seen["inputs"] = inputs
        seen["function_name"] = function_name
        seen["source_text"] = inputs.source_text
        return """
def generated_kernel(x, params):
    return x + float(params["offset"])
"""

    monkeypatch.setattr(synthesis, "synthesize_candidate_source", fake_synthesize_candidate_source)

    result = synthesis.synthesize_candidate_for_task(synthesis_inputs, config=SynthesisConfig())

    assert result.status == "available"
    assert seen["inputs"] is synthesis_inputs
    assert seen["function_name"] == "generated_kernel"
    assert "run_kernmorph_source" in seen["source_text"]


def _make_simple_task(task_dir: Path) -> SynthesisInputs:
    (task_dir / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    return x
""",
        encoding="utf-8",
    )
    (task_dir / "source_reference.py").write_text(
        """
def source_reference(x, params):
    return x
""",
        encoding="utf-8",
    )
    (task_dir / "reference.py").write_text(
        """
def reference(x, params):
    return x + float(params["offset"])
""",
        encoding="utf-8",
    )
    (task_dir / "inputs.py").write_text(
        """
import torch


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0, **kwargs):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {"offset": 1.0})
""",
        encoding="utf-8",
    )
    (task_dir / "metrics.py").write_text(
        """
import torch


def compare(actual, expected, dtype):
    diff = (actual - expected).abs()
    return {
        "passed": bool(torch.allclose(actual, expected)),
        "max_abs_err": float(diff.max().item()),
    }
""",
        encoding="utf-8",
    )
    return collect_synthesis_inputs_for_task(task_dir, compile_inductor=False)
