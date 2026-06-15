from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kernmorph.correspondence import infer_execution_correspondence
from kernmorph.delta_region import DeltaRegion, DeltaSubgraph, build_delta_subgraph, find_replacement_regions
from kernmorph.fx_export import TaskFxGraphs, export_task_graphs
from kernmorph.fx_values import FxValueCapture, FxValueSnapshot, capture_fx_values
from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs
from kernmorph.inductor_bridge import InductorBridgeError, InductorLoopBody, compile_fx_with_inductor_loop_body
from kernmorph.pipeline_inputs import make_pipeline_example_inputs
from kernmorph.source_runtime import SourceRuntimeCaptureResult, capture_source_triton_values_for_task


@dataclass(frozen=True)
class DeltaLowering:
    """Lowered representation of one candidate delta region."""

    region: DeltaRegion
    # FX module cut from the target graph.
    subgraph: DeltaSubgraph
    # Concrete tensor inputs for subgraph placeholders, derived from target FX values.
    placeholder_inputs: tuple[torch.Tensor, ...] = ()
    # Inductor object-level loop body when CUDA lowering succeeds.
    loop_body: InductorLoopBody | None = None
    status: str = "unavailable"
    reason: str | None = None

    def summary(self) -> dict:
        result: dict[str, Any] = {
            "status": self.status,
            "region": self.region.summary(),
            "placeholders": list(self.subgraph.placeholders),
            "placeholder_values": [
                {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "device": str(tensor.device),
                }
                for tensor in self.placeholder_inputs
            ],
        }
        if self.reason:
            result["reason"] = self.reason
        if self.loop_body is not None:
            result["inductor_loop"] = self.loop_body.summary()
        return result


@dataclass(frozen=True)
class SynthesisInputs:
    """Complete input boundary for candidate synthesis."""

    task_dir: Path
    # Same sample used for FX export, value capture, and source runtime capture.
    example_inputs: tuple[Any, ...]

    # Graph evidence.
    graphs: TaskFxGraphs
    overlay: OverlayGraph
    # Candidate target-only regions to lower and splice into source.py.
    regions: tuple[DeltaRegion, ...]

    # Value evidence.
    source_fx_values: FxValueCapture
    # Target values are required to feed isolated delta subgraphs into Inductor.
    target_fx_values: FxValueCapture
    source_runtime: SourceRuntimeCaptureResult
    # Numeric evidence linking source-reference FX nodes to source.py Triton vars.
    correspondence: ExecutionCorrespondence

    # Lowering evidence.
    # One lowering per replacement region; may be unavailable/skipped independently.
    delta_lowerings: tuple[DeltaLowering, ...]

    def summary(self) -> dict:
        return {
            "graph_delta": _overlay_summary(self.overlay),
            "delta_regions": [region.summary() for region in self.regions],
            "graph_value_capture": self.source_fx_values.summary(),
            "target_graph_value_capture": self.target_fx_values.summary(),
            "source_triton_value_capture": self.source_runtime.summary(),
            "execution_correspondence": self.correspondence.summary(),
            "delta_lowerings": [lowering.summary() for lowering in self.delta_lowerings],
        }


def collect_synthesis_inputs_for_task(
    task_dir: Path,
    compile_inductor: bool = True,
) -> SynthesisInputs:
    """Collect every non-synthesis input needed by the source mutation stage."""
    task_dir = Path(task_dir).resolve()

    # One sample run drives all later evidence: FX values, source runtime values,
    # and any concrete inputs needed to lower isolated delta subgraphs.
    example_inputs = make_pipeline_example_inputs(task_dir)
    graphs = export_task_graphs(task_dir, example_inputs=example_inputs)
    overlay = diff_fx_graphs(graphs.source_graph_module, graphs.target_graph_module)
    regions = tuple(find_replacement_regions(overlay))

    source_fx_values = capture_fx_values(graphs.source_graph_module, example_inputs)
    target_fx_values = capture_fx_values(graphs.target_graph_module, example_inputs)
    source_runtime = capture_source_triton_values_for_task(task_dir, example_inputs)
    correspondence = infer_execution_correspondence(source_fx_values, source_runtime.capture)

    lowerings = tuple(
        _lower_delta_region(
            graphs.target_graph_module,
            region,
            target_fx_values,
            compile_inductor=compile_inductor,
        )
        for region in regions
    )
    return SynthesisInputs(
        task_dir=task_dir,
        example_inputs=example_inputs,
        graphs=graphs,
        overlay=overlay,
        regions=regions,
        source_fx_values=source_fx_values,
        target_fx_values=target_fx_values,
        source_runtime=source_runtime,
        correspondence=correspondence,
        delta_lowerings=lowerings,
    )


def _lower_delta_region(
    target_graph_module,
    region: DeltaRegion,
    target_fx_values: FxValueCapture,
    compile_inductor: bool,
) -> DeltaLowering:
    compile_device = torch.device("cuda") if compile_inductor and torch.cuda.is_available() else None
    subgraph = build_delta_subgraph(target_graph_module, region, compile_device=compile_device)
    placeholder_inputs = _placeholder_inputs(subgraph, target_fx_values, compile_device)

    if not compile_inductor:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="skipped",
            reason="Inductor lowering was not requested",
        )

    if not torch.cuda.is_available():
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="unavailable",
            reason="CUDA is required for Inductor Triton codegen",
        )

    try:
        loop_body = compile_fx_with_inductor_loop_body(subgraph.graph_module, placeholder_inputs)
    except InductorBridgeError as exc:
        return DeltaLowering(
            region=region,
            subgraph=subgraph,
            placeholder_inputs=placeholder_inputs,
            status="unavailable",
            reason=str(exc),
        )

    return DeltaLowering(
        region=region,
        subgraph=subgraph,
        placeholder_inputs=placeholder_inputs,
        loop_body=loop_body,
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
    }
