from __future__ import annotations

from pathlib import Path

from benchmarks.lib.config import REPO_ROOT
from kernmorph.fx_export import diff_task_fx_graphs
from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs
from kernmorph.io import METHOD_INPUT_FILES, NON_INPUT_FILES, read_method_inputs
from kernmorph.patch_synthesis import synthesize_candidate_for_task
from kernmorph.synthesis_inputs import SynthesisInputs, collect_synthesis_inputs_for_task


class KernMorph:
    """High-level orchestration for graph delta, runtime evidence, and synthesis."""

    @staticmethod
    def infer_graph_delta_from_fx(source_graph_module, target_graph_module) -> OverlayGraph:
        """Diff two already-exported FX graphs into a shared overlay graph."""
        return diff_fx_graphs(source_graph_module, target_graph_module)

    @staticmethod
    def infer_graph_delta_for_task(task_dir: Path) -> OverlayGraph:
        """Export a benchmark task's references and diff their FX graphs."""
        return diff_task_fx_graphs(task_dir)

    def generate(
        self,
        task_dir: Path,
        output_dir: Path,
        function_name: str = "generated_kernel",
        force: bool = False,
    ) -> dict:
        """Run the evidence pipeline and write the current candidate artifact."""
        task_dir = Path(task_dir).resolve()
        task_name = task_dir.name
        read_method_inputs(task_dir)
        output_dir = Path(output_dir).resolve()
        task_output_dir = output_dir / task_name
        candidate_path = task_output_dir / "candidate.py"

        if not force:
            existing = [path for path in (candidate_path,) if path.exists()]
            if existing:
                raise FileExistsError(f"refusing to overwrite existing files: {existing}")

        pipeline, synthesis_inputs = self._collect_pipeline_state(task_dir)
        synthesis = synthesize_candidate_for_task(synthesis_inputs, function_name=function_name)
        pipeline["synthesis"] = synthesis.summary()
        candidate_source = synthesis.candidate_source or self._render_candidate(task_name, function_name)
        task_output_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_package_markers(output_dir, task_output_dir)
        candidate_path.write_text(candidate_source, encoding="utf-8")

        callable_path = _callable_path(candidate_path, function_name)
        return {
            "candidate_path": str(candidate_path),
            "callable_path": callable_path,
            "pipeline": pipeline,
        }

    def run_pipeline_for_task(self, task_dir: Path) -> dict:
        """Collect graph and execution evidence for one task without writing files."""
        task_dir = Path(task_dir).resolve()
        read_method_inputs(task_dir)
        pipeline, _ = self._collect_pipeline_state(task_dir)
        return pipeline

    def collect_synthesis_inputs_for_task(self, task_dir: Path) -> SynthesisInputs:
        return collect_synthesis_inputs_for_task(task_dir)

    def _collect_pipeline_state(
        self,
        task_dir: Path,
    ) -> tuple[dict, SynthesisInputs]:
        pipeline: dict = {
            "boundary": {
                "method_inputs": list(METHOD_INPUT_FILES),
                "non_inputs": list(NON_INPUT_FILES),
            },
            "graph_delta": {"status": "unavailable"},
            "graph_value_capture": {"status": "unavailable"},
            "source_triton_value_capture": {"status": "unavailable"},
            "execution_correspondence": {"status": "unavailable"},
            "delta_regions": [],
            "delta_lowerings": [],
            "synthesis": {"status": "not_run"},
        }

        synthesis_inputs = collect_synthesis_inputs_for_task(task_dir)
        pipeline.update(synthesis_inputs.summary())
        return pipeline, synthesis_inputs

    def _ensure_package_markers(self, output_dir: Path, task_output_dir: Path) -> None:
        repo_root = REPO_ROOT.resolve()
        try:
            relative_task_dir = task_output_dir.relative_to(repo_root)
        except ValueError:
            return

        current = repo_root
        for part in relative_task_dir.parts:
            current = current / part
            init = current / "__init__.py"
            if not init.exists():
                init.write_text("", encoding="utf-8")

    def _render_candidate(
        self,
        task_name: str,
        function_name: str,
    ) -> str:
        return f'''"""KernMorph-generated candidate placeholder for {task_name}.

This file is not a valid final solution yet. It deliberately does not call the
task reference; the mutation passes still need to synthesize a Triton candidate.
"""


def {function_name}(*task_inputs):
    raise NotImplementedError(
        "KernMorph delta inference and source mutation are not implemented yet. "
        "This placeholder records the boundary only: source.py, "
        "source_reference.py, reference.py, and inputs.py are method inputs; "
        "spec.py and metrics.py are not."
    )
'''


def _callable_path(candidate_path: Path, function_name: str) -> str | None:
    try:
        module_path = candidate_path.with_suffix("").relative_to(REPO_ROOT)
    except ValueError:
        return None
    return f"{'.'.join(module_path.parts)}:{function_name}"
