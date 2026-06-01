from __future__ import annotations

from collections import Counter
from pathlib import Path

from benchmarks.lib.config import REPO_ROOT
from kernmorph.correspondence import infer_execution_correspondence
from kernmorph.fx_export import TaskGraphExportError, diff_task_fx_graphs, export_task_graphs
from kernmorph.fx_values import capture_fx_values
from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs
from kernmorph.io import METHOD_INPUT_FILES, NON_INPUT_FILES, read_method_inputs
from kernmorph.patch_synthesis import synthesize_candidate_for_task
from kernmorph.pipeline_inputs import make_pipeline_example_inputs
from kernmorph.source_runtime import capture_source_triton_values_for_task


class KernMorph:
    def infer_graph_delta_from_fx(self, source_graph_module, target_graph_module) -> OverlayGraph:
        return diff_fx_graphs(source_graph_module, target_graph_module)

    def infer_delta_from_fx(self, source_graph_module, target_graph_module) -> OverlayGraph:
        return self.infer_graph_delta_from_fx(source_graph_module, target_graph_module)

    def infer_graph_delta_for_task(self, task_dir: Path) -> OverlayGraph:
        return diff_task_fx_graphs(task_dir)

    def infer_delta_for_task(self, task_dir: Path) -> OverlayGraph:
        return self.infer_graph_delta_for_task(task_dir)

    def infer_delta(
        self,
        source_code: str,
        source_reference_code: str,
        reference_code: str,
        inputs_code: str,
    ) -> dict:
        return {
            "status": "placeholder",
            "summary": "Delta inference is not implemented yet.",
            "notes": [
                "source.py, source_reference.py, reference.py, and inputs.py were read as source text.",
                "spec.py and metrics.py were not read.",
            ],
        }

    def generate(
        self,
        task_dir: Path,
        output_dir: Path,
        function_name: str = "generated_kernel",
        force: bool = False,
    ) -> dict:
        task_dir = Path(task_dir).resolve()
        task_name = task_dir.name
        method_inputs = read_method_inputs(task_dir)
        output_dir = Path(output_dir).resolve()
        task_output_dir = output_dir / task_name
        candidate_path = task_output_dir / "candidate.py"

        if not force:
            existing = [path for path in (candidate_path,) if path.exists()]
            if existing:
                raise FileExistsError(f"refusing to overwrite existing files: {existing}")

        pipeline = self.run_pipeline_for_task(task_dir, method_inputs)
        synthesis = synthesize_candidate_for_task(task_dir, function_name=function_name)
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

    def run_pipeline_for_task(self, task_dir: Path, method_inputs: dict[str, str] | None = None) -> dict:
        task_dir = Path(task_dir).resolve()
        method_inputs = method_inputs or read_method_inputs(task_dir)
        pipeline: dict = {
            "boundary": {
                "method_inputs": list(METHOD_INPUT_FILES),
                "non_inputs": list(NON_INPUT_FILES),
            },
            "graph_delta": {"status": "unavailable"},
            "graph_value_capture": {"status": "unavailable"},
            "source_triton_value_capture": {"status": "unavailable"},
            "execution_correspondence": {"status": "unavailable"},
            "synthesis": {"status": "not_implemented"},
        }

        try:
            example_inputs = make_pipeline_example_inputs(task_dir)
            graphs = export_task_graphs(task_dir, example_inputs=example_inputs)
            overlay = self.infer_graph_delta_from_fx(graphs.source_graph_module, graphs.target_graph_module)
            pipeline["graph_delta"] = _overlay_summary(overlay)

            graph_values = capture_fx_values(graphs.source_graph_module, example_inputs)
            pipeline["graph_value_capture"] = graph_values.summary()

            source_result = capture_source_triton_values_for_task(task_dir, example_inputs)
            pipeline["source_triton_value_capture"] = source_result.summary()

            if source_result.capture is not None:
                correspondence = infer_execution_correspondence(graph_values, source_result.capture)
                pipeline["execution_correspondence"] = correspondence.summary()
            else:
                pipeline["execution_correspondence"] = {
                    "status": "unavailable",
                    "reason": source_result.reason,
                }
        except TaskGraphExportError as exc:
            delta = self.infer_delta(
                method_inputs["source.py"],
                method_inputs["source_reference.py"],
                method_inputs["reference.py"],
                method_inputs["inputs.py"],
            )
            pipeline["graph_delta"] = {
                "status": "unavailable",
                "reason": str(exc),
                "fallback": delta,
            }
        return pipeline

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


def _relative_or_absolute(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        return path


def _callable_path(candidate_path: Path, function_name: str) -> str | None:
    try:
        module_path = candidate_path.with_suffix("").relative_to(REPO_ROOT)
    except ValueError:
        return None
    return f"{'.'.join(module_path.parts)}:{function_name}"


def _overlay_summary(overlay: OverlayGraph) -> dict:
    node_counts = Counter(node.membership for node in overlay.nodes.values())
    edge_counts = Counter(edge.membership for edge in overlay.edges)
    return {
        "status": "available",
        "nodes": {
            "source": node_counts["source"],
            "target": node_counts["target"],
            "both": node_counts["both"],
        },
        "edges": {
            "source": edge_counts["source"],
            "target": edge_counts["target"],
            "both": edge_counts["both"],
        },
        "matches": len(overlay.matches),
    }
