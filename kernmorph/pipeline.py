from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.lib.config import REPO_ROOT
from kernmorph.correspondence import ExecutionCorrespondence, infer_execution_correspondence
from kernmorph.delta_region import (
    DeltaLowering,
    DeltaRegion,
    DeltaSubgraph,
    UnsupportedViewLoweringError,
    build_delta_subgraph,
    find_replacement_regions,
    lower_view_subgraph_to_loop_body,
)
from kernmorph.fx_export import TaskFxGraphs, diff_task_fx_graphs, export_task_graphs, make_example_inputs
from kernmorph.fx_values import FxValueCapture, FxValueSnapshot, capture_fx_values
from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs
from kernmorph.inductor_bridge import InductorBridgeError, compile_fx_with_inductor_program
from kernmorph.io import METHOD_INPUT_FILES, NON_INPUT_FILES, read_method_inputs
from kernmorph.scalars import ScalarEnvironment, build_scalar_environment
from kernmorph.source_ir import SourceNodeInfo, SourceProgram
from kernmorph.source_runtime import SourceRuntimeCaptureResult, capture_source_triton_values_for_task
from kernmorph.synthesis import UnsupportedSynthesisError, SynthesisConfig, SynthesisInputs, summarize_source, synthesize_candidate_for_task


_PIPELINE_WITNESS_MODEL = {
    "q_heads": 2,
    "kv_heads": 2,
    "head_dim": 32,
    "attention": "MHA",
}


class SynthesisUnavailableError(RuntimeError):
    def __init__(self, message: str, pipeline: dict):
        super().__init__(message)
        self.pipeline = pipeline


class KernMorph:
    """High-level orchestration for graph delta, runtime evidence, and synthesis."""

    @staticmethod
    def infer_graph_delta_from_fx(source_graph_module, target_graph_module) -> OverlayGraph:
        """Diff two already-exported FX graphs into a shared overlay graph."""
        return diff_fx_graphs(source_graph_module, target_graph_module)

    @staticmethod
    def infer_graph_delta_for_task(task_dir: Path) -> OverlayGraph:
        """Export a benchmark task's references and diff their FX graphs."""
        example_inputs = make_example_inputs(task_dir, model=_PIPELINE_WITNESS_MODEL)
        return diff_task_fx_graphs(task_dir, example_inputs=example_inputs)

    def generate(
        self,
        task_dir: Path,
        output_dir: Path,
        function_name: str = "generated_kernel",
        force: bool = False,
        synthesis_config: SynthesisConfig | None = None,
    ) -> dict:
        """Run the evidence pipeline and write the current candidate artifact."""
        task_dir = Path(task_dir).resolve()
        task_name = task_dir.name
        read_method_inputs(task_dir)
        output_dir = Path(output_dir).resolve()
        task_output_dir = output_dir / task_name
        candidate_path = task_output_dir / "candidate.py"

        pipeline, synthesis_inputs = self._collect_pipeline_state(task_dir)
        try:
            synthesis = synthesize_candidate_for_task(
                synthesis_inputs, function_name=function_name, config=synthesis_config
            )
        except UnsupportedSynthesisError as exc:
            pipeline["synthesis"] = {"status": "unsupported", "reason": str(exc)}
            raise SynthesisUnavailableError(f"synthesis unsupported: {exc}", pipeline) from exc
        pipeline["synthesis"] = synthesis.summary()
        if synthesis.candidate_source is None:
            reason = synthesis.reason or synthesis.status
            raise SynthesisUnavailableError(f"synthesis did not produce a candidate: {reason}", pipeline)

        if not force:
            existing = [path for path in (candidate_path,) if path.exists()]
            if existing:
                raise FileExistsError(f"refusing to overwrite existing files: {existing}")

        task_output_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_package_markers(output_dir, task_output_dir)
        candidate_path.write_text(synthesis.candidate_source, encoding="utf-8")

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

    def collect_pipeline_evidence_for_task(self, task_dir: Path) -> "PipelineEvidence":
        return collect_pipeline_evidence_for_task(task_dir)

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

        evidence = collect_pipeline_evidence_for_task(task_dir)
        pipeline.update(evidence.summary())
        return pipeline, evidence.synthesis_inputs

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


@dataclass(frozen=True)
class PipelineEvidence:
    """Debuggable pipeline state collected before synthesis."""

    task_dir: Path
    source_program: SourceProgram
    example_inputs: tuple[Any, ...]
    graphs: TaskFxGraphs
    overlay: OverlayGraph
    regions: tuple[DeltaRegion, ...]
    source_fx_values: FxValueCapture
    target_fx_values: FxValueCapture
    source_runtime: SourceRuntimeCaptureResult
    correspondence: ExecutionCorrespondence
    scalar_env: ScalarEnvironment
    delta_lowerings: tuple[DeltaLowering, ...]
    synthesis_inputs: SynthesisInputs

    def summary(self) -> dict:
        return {
            "graph_delta": _overlay_summary(self.overlay),
            "source": summarize_source(self.source_program),
            "delta_regions": [region.summary() for region in self.regions],
            "graph_value_capture": self.source_fx_values.summary(),
            "target_graph_value_capture": self.target_fx_values.summary(),
            "source_triton_value_capture": self.source_runtime.summary(),
            "execution_correspondence": self.correspondence.summary(),
            "scalar_environment": self.scalar_env.summary(),
            "delta_lowerings": [lowering.summary() for lowering in self.delta_lowerings],
        }

    def to_text(self, max_matches: int = 24, max_lowerings: int = 12) -> str:
        return format_pipeline_evidence(self, max_matches, max_lowerings)


def collect_synthesis_inputs_for_task(task_dir: Path) -> SynthesisInputs:
    """Collect only the inputs needed by the source mutation stage."""
    return collect_pipeline_evidence_for_task(task_dir).synthesis_inputs


def collect_pipeline_evidence_for_task(task_dir: Path) -> PipelineEvidence:
    """Collect the method witness plus graph/debug evidence for reporting."""
    task_dir = Path(task_dir).resolve()

    # One sample run drives all later evidence: FX values, source runtime values,
    # and any concrete inputs needed to lower isolated delta subgraphs.
    example_inputs = make_example_inputs(
        task_dir,
        device=_pipeline_witness_device(),
        model=_PIPELINE_WITNESS_MODEL,
    )
    graphs = export_task_graphs(task_dir, example_inputs=example_inputs)
    overlay = diff_fx_graphs(graphs.source_graph_module, graphs.target_graph_module)
    regions = tuple(find_replacement_regions(overlay))

    source_fx_values = capture_fx_values(graphs.source_graph_module, example_inputs)
    target_fx_values = capture_fx_values(graphs.target_graph_module, example_inputs)
    source_runtime = capture_source_triton_values_for_task(task_dir, example_inputs)
    source_program = source_runtime.source_program
    scalar_env = build_scalar_environment(source_program, example_inputs)
    correspondence = infer_execution_correspondence(source_fx_values, source_runtime.capture)

    lowerings = tuple(
        _lower_delta_region(
            graphs.target_graph_module,
            region,
            target_fx_values,
        )
        for region in regions
    )
    synthesis_inputs = SynthesisInputs(
        task_dir=task_dir,
        source_program=source_program,
        example_inputs=example_inputs,
        source_runtime=source_runtime,
        correspondence=correspondence,
        delta_lowerings=lowerings,
        scalar_env=scalar_env,
        semantic_delta_present=any(e.membership != "both" for e in overlay.edges),
    )
    return PipelineEvidence(
        task_dir=task_dir,
        source_program=source_program,
        example_inputs=example_inputs,
        graphs=graphs,
        overlay=overlay,
        regions=regions,
        source_fx_values=source_fx_values,
        target_fx_values=target_fx_values,
        source_runtime=source_runtime,
        correspondence=correspondence,
        scalar_env=scalar_env,
        delta_lowerings=lowerings,
        synthesis_inputs=synthesis_inputs,
    )

def _pipeline_witness_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def format_pipeline_evidence(
    evidence: PipelineEvidence,
    max_matches: int = 24,
    max_lowerings: int = 12,
) -> str:
    """Render collected synthesis evidence as a compact human-readable report."""
    overlay = _overlay_summary(evidence.overlay)
    source_runtime = evidence.source_runtime.capture
    lines = [
        f"Synthesis evidence for {evidence.task_dir.name}",
        "",
        "Example inputs:",
        *_format_example_inputs(evidence.example_inputs),
        "",
        "Graph delta:",
        (
            "  nodes "
            f"source={overlay['nodes']['source']} "
            f"target={overlay['nodes']['target']} "
            f"both={overlay['nodes']['both']}; "
            "edges "
            f"source={overlay['edges']['source']} "
            f"target={overlay['edges']['target']} "
            f"both={overlay['edges']['both']}; "
            f"matches={overlay['matches']}; regions={len(evidence.regions)}"
        ),
        "",
        "Delta regions:",
    ]

    if not evidence.regions:
        lines.append("  (none)")
    for index, region in enumerate(evidence.regions):
        lines.extend(
            [
                f"  [{index}] {region.source_anchor} -> {region.source_consumer}",
                f"      target path: {region.target_anchor} -> {region.target_output} -> {region.target_consumer}",
                f"      target nodes: {', '.join(region.target_nodes)}",
            ]
        )

    lines.extend(
        [
            "",
            "Value captures:",
            f"  source FX snapshots: {len(evidence.source_fx_values.snapshots)}",
            f"  target FX snapshots: {len(evidence.target_fx_values.snapshots)}",
            f"  source Triton snapshots: {len(source_runtime.snapshots)}",
            "",
            "Value correspondence:",
        ]
    )
    if not evidence.correspondence.matches:
        lines.append("  (none)")
    for index, match in enumerate(evidence.correspondence.matches[:max_matches]):
        source_info = evidence.source_program.source_map.get(match.source_node_id)
        source_name = match.debug.get("source_name") or _source_info_name(source_info)
        location = _format_source_info(source_info, match.debug)
        loop = _format_loop_vars(match.loop_vars)
        program_id = "-" if match.program_id is None else str(tuple(match.program_id))
        lines.append(
            f"  [{index}] {match.fx_node_id} -> {match.source_node_id} "
            f"name={source_name or '-'} @ {location} kind={match.match_kind} err={match.value_error:.4g} "
            f"pid={program_id} loop={loop}"
        )
    if len(evidence.correspondence.matches) > max_matches:
        lines.append(f"  ... {len(evidence.correspondence.matches) - max_matches} more")

    lines.extend(["", "Delta lowerings:"])
    if not evidence.delta_lowerings:
        lines.append("  (none)")
    for index, lowering in enumerate(evidence.delta_lowerings[:max_lowerings]):
        lines.extend(_format_lowering(index, lowering))
    if len(evidence.delta_lowerings) > max_lowerings:
        lines.append(f"  ... {len(evidence.delta_lowerings) - max_lowerings} more")

    return "\n".join(lines) + "\n"


def _lower_delta_region(
    target_graph_module,
    region: DeltaRegion,
    target_fx_values: FxValueCapture,
) -> DeltaLowering:
    compile_device = torch.device("cuda") if torch.cuda.is_available() else None
    subgraph = build_delta_subgraph(target_graph_module, region, compile_device=compile_device)
    placeholder_inputs = _placeholder_inputs(subgraph, target_fx_values, compile_device)

    if region.kind == "bypass":
        return DeltaLowering(region=region, subgraph=subgraph, placeholder_inputs=placeholder_inputs, status="available")

    try:
        view_loop_body = lower_view_subgraph_to_loop_body(subgraph)
    except UnsupportedViewLoweringError as exc:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="unavailable",
            reason=str(exc),
        )
    if view_loop_body is not None:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            loop_body=view_loop_body,
            status="available",
        )

    if not torch.cuda.is_available():
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="unavailable",
            reason="CUDA is required for Inductor LoopBody lowering",
        )

    try:
        loop_program = compile_fx_with_inductor_program(subgraph.graph_module, placeholder_inputs)
    except InductorBridgeError as exc:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="unavailable",
            reason=str(exc),
        )
    pointwise_stages = loop_program.pointwise_stages
    if len(loop_program.stages) == 1 and len(pointwise_stages) == 1:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            loop_body=pointwise_stages[0],
            loop_program=loop_program,
            status="available",
        )

    return DeltaLowering(
        region=region,
        subgraph=subgraph,
        placeholder_inputs=placeholder_inputs,
        loop_program=loop_program,
        status="available",
    )


def _placeholder_inputs(
    subgraph: DeltaSubgraph,
    target_fx_values: FxValueCapture,
    device: torch.device | None,
) -> tuple[torch.Tensor, ...]:
    return tuple(_tensor_from_fx_snapshot(_single_snapshot(target_fx_values, name), device) for name in subgraph.placeholders)


def _single_snapshot(values: FxValueCapture, node_name: str) -> FxValueSnapshot:
    snapshots = values.by_name(node_name)
    if not snapshots:
        raise ValueError(f"missing target FX value for delta placeholder {node_name!r}")
    return snapshots[0]


def _tensor_from_fx_snapshot(snapshot: FxValueSnapshot, device: torch.device | None) -> torch.Tensor:
    if not isinstance(snapshot.value, np.ndarray):
        raise TypeError(f"delta placeholder {snapshot.node_name!r} is not tensor-valued")
    tensor = torch.as_tensor(snapshot.value)
    dtype = _torch_dtype(snapshot.dtype)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def _torch_dtype(dtype: str) -> torch.dtype | None:
    mapping = {
        "torch.bool": torch.bool,
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
        "torch.int8": torch.int8,
        "torch.int16": torch.int16,
        "torch.int32": torch.int32,
        "torch.int64": torch.int64,
        "torch.uint8": torch.uint8,
    }
    return mapping.get(dtype)


def _format_example_inputs(example_inputs: tuple[Any, ...]) -> list[str]:
    if not example_inputs:
        return ["  (none)"]
    return [f"  [{index}] {_format_value_brief(value)}" for index, value in enumerate(example_inputs)]


def _format_value_brief(value: Any) -> str:
    if torch.is_tensor(value):
        return f"Tensor shape={tuple(value.shape)} dtype={value.dtype} device={value.device}"
    if isinstance(value, dict):
        keys = ", ".join(str(key) for key in sorted(value)[:8])
        suffix = "" if len(value) <= 8 else ", ..."
        return f"dict keys=[{keys}{suffix}]"
    if isinstance(value, (tuple, list)):
        return f"{type(value).__name__} len={len(value)}"
    return repr(value)


def _format_source_info(source_info: SourceNodeInfo | None, debug: dict[str, Any]) -> str:
    if source_info is not None:
        return source_info.span.display()
    source_fn = debug.get("source_fn") or "?"
    source_line = debug.get("source_line")
    return f"{source_fn}:{source_line}" if source_line is not None else str(source_fn)


def _source_info_name(source_info: SourceNodeInfo | None) -> str | None:
    if source_info is None:
        return None
    return source_info.name


def _format_loop_vars(loop_vars: dict[str, Any]) -> str:
    keys = ("start_m", "start_n", "BLOCK_M", "BLOCK_N", "HEAD_DIM", "N_CTX")
    values = [f"{key}={loop_vars[key]}" for key in keys if key in loop_vars]
    return "{" + ", ".join(values) + "}" if values else "{}"


def _format_lowering(index: int, lowering: DeltaLowering) -> list[str]:
    lines = [
        f"  [{index}] status={lowering.status}",
        (
            f"      region: {lowering.region.target_anchor} -> "
            f"{lowering.region.target_output} -> {lowering.region.target_consumer}"
        ),
    ]
    if lowering.reason:
        lines.append(f"      reason: {lowering.reason}")

    if lowering.subgraph.placeholders:
        lines.append("      placeholders:")
        for placeholder, tensor in zip(lowering.subgraph.placeholders, lowering.placeholder_inputs, strict=True):
            lines.append(
                f"        {placeholder}: shape={tuple(tensor.shape)} "
                f"dtype={tensor.dtype} device={tensor.device}"
            )
    else:
        lines.append("      placeholders: none")

    if lowering.loop_body is not None:
        loop_body = lowering.loop_body
        lines.extend(
            [
                f"      var_ranges: {_format_mapping(loop_body.var_ranges)}",
                f"      index_defs: {_format_mapping(loop_body.index_defs)}",
                f"      store: {loop_body.store_buffer}[{_format_inductor_value(loop_body.store_index)}]",
                f"      value: {_format_inductor_value(loop_body.store_value)}",
            ]
        )
    return lines


def _format_mapping(mapping: dict[str, Any]) -> str:
    if not mapping:
        return "{}"
    return "{" + ", ".join(f"{key}={value}" for key, value in sorted(mapping.items())) + "}"


def _format_inductor_value(value: Any) -> str:
    op = getattr(value, "op", None)
    args = getattr(value, "args", None)
    if op is None or args is None:
        return _format_literal(value)
    if op == "constant" and len(args) == 1:
        return _format_literal(args[0])
    if op == "index" and len(args) == 1:
        return f"index({args[0]})"
    if op == "load" and len(args) == 2:
        return f"load({args[0]}, {_format_inductor_value(args[1])})"
    if op == "store" and len(args) == 3:
        return (
            f"store({args[0]}, {_format_inductor_value(args[1])}, "
            f"{_format_inductor_value(args[2])})"
        )
    return f"{op}(" + ", ".join(_format_inductor_value(arg) for arg in args) + ")"


def _format_literal(value: Any) -> str:
    if isinstance(value, float) and value == float("-inf"):
        return "-inf"
    return repr(value)


def _callable_path(candidate_path: Path, function_name: str) -> str | None:
    try:
        module_path = candidate_path.with_suffix("").relative_to(REPO_ROOT)
    except ValueError:
        return None
    return f"{'.'.join(module_path.parts)}:{function_name}"


def _overlay_summary(overlay: OverlayGraph) -> dict:
    node_counts = {
        "source": len(overlay.nodes_with("source")),
        "target": len(overlay.nodes_with("target")),
        "both": len(overlay.nodes_with("both")),
    }
    edge_counts = {
        "source": len(overlay.edges_with("source")),
        "target": len(overlay.edges_with("target")),
        "both": len(overlay.edges_with("both")),
    }
    return {
        "status": "available",
        "nodes": node_counts,
        "edges": edge_counts,
        "matches": len(overlay.matches),
        "metadata_constraints": {"source": list(overlay.source.metadata_constraints),
                                 "target": list(overlay.target.metadata_constraints)},
    }
