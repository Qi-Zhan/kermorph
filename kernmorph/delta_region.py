from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node

from kernmorph.graph_diff import OverlayGraph
from kernmorph.inductor_bridge import InductorLoopBody


@dataclass(frozen=True)
class DeltaRegion:
    """A target-only subgraph inserted between matched source/target anchors."""

    # Whether this is a pure target insertion or a replacement for a source-only path.
    kind: str
    # Matched node before the insertion in the source graph.
    source_anchor: str
    # Corresponding matched node before the insertion in the target graph.
    target_anchor: str
    # Matched consumer after the insertion in the source graph.
    source_consumer: str
    # Corresponding matched consumer after the insertion in the target graph.
    target_consumer: str
    # Last target-only node whose value feeds the target consumer.
    target_output: str
    # Role of target_output at target_consumer, e.g. arg:0.
    target_consumer_role: str
    # Normalized target operation at target_consumer, e.g. aten::matmul.
    target_consumer_op: str
    # Topologically ordered target-only nodes that implement the delta.
    target_nodes: tuple[str, ...]

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "source_anchor": self.source_anchor,
            "target_anchor": self.target_anchor,
            "source_consumer": self.source_consumer,
            "target_consumer": self.target_consumer,
            "target_output": self.target_output,
            "target_consumer_role": self.target_consumer_role,
            "target_consumer_op": self.target_consumer_op,
            "target_nodes": list(self.target_nodes),
        }


@dataclass(frozen=True)
class DeltaSubgraph:
    """Executable FX module containing only one target-side delta region."""

    graph_module: GraphModule
    # Original target FX node names bound to graph_module placeholders.
    placeholders: tuple[str, ...]
    # Original target FX node name returned by the subgraph.
    output: str


@dataclass(frozen=True)
class DeltaLowering:
    """Lowered representation of one candidate delta region."""

    region: DeltaRegion
    # FX module cut from the target graph.
    subgraph: DeltaSubgraph
    # Concrete tensor inputs for subgraph placeholders, derived from target FX values.
    placeholder_inputs: tuple[torch.Tensor, ...] = ()
    # Object-level LoopBody when Inductor lowering succeeds.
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


def find_replacement_regions(overlay: OverlayGraph) -> list[DeltaRegion]:
    """Find target-only subgraphs inserted between matched source anchors."""
    target_only = {node.target for node in overlay.nodes_with("target") if node.target is not None}
    source_only = {node.source for node in overlay.nodes_with("source") if node.source is not None}
    regions: list[DeltaRegion] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for source_anchor, target_anchor in overlay.matches.items():
        for source_consumer in overlay.source.successors(source_anchor):
            target_consumer = overlay.matches.get(source_consumer)
            if target_consumer is None:
                continue
            if overlay.target.has_edge(target_anchor, target_consumer, "arg:0"):
                continue

            output_edges = [
                edge
                for edge in overlay.target.in_edges.get(target_consumer, ())
                if edge.src in target_only and overlay.target.reaches(target_anchor, edge.src)
            ]
            for edge in output_edges:
                target_output = edge.src
                target_nodes = _collect_target_region_nodes(overlay, target_anchor, target_output, target_only)
                if target_nodes:
                    _append_region(
                        regions,
                        seen,
                        "insertion",
                        source_anchor,
                        target_anchor,
                        source_consumer,
                        target_consumer,
                        target_output,
                        edge.role,
                        overlay.target.nodes[target_consumer].target_name,
                        tuple(target_nodes),
                    )

        for source_consumer, target_consumer in _replacement_join_candidates(overlay, source_anchor, source_only):
            output_edges = [
                edge
                for edge in overlay.target.in_edges.get(target_consumer, ())
                if edge.src in target_only and overlay.target.reaches(target_anchor, edge.src)
            ]
            for edge in output_edges:
                target_output = edge.src
                target_nodes = _collect_target_region_nodes(overlay, target_anchor, target_output, target_only)
                if target_nodes:
                    _append_region(
                        regions,
                        seen,
                        "replacement",
                        source_anchor,
                        target_anchor,
                        source_consumer,
                        target_consumer,
                        target_output,
                        edge.role,
                        overlay.target.nodes[target_consumer].target_name,
                        tuple(target_nodes),
                    )

    _append_output_tail_regions(overlay, target_only, regions, seen)
    return regions


def _append_output_tail_regions(
    overlay: OverlayGraph,
    target_only: set[str],
    regions: list[DeltaRegion],
    seen: set[tuple[str, str, str, str, str]],
) -> None:
    """Find target-only epilogues that replace the value returned by source."""
    reverse_matches = {target_name: source_name for source_name, target_name in overlay.matches.items()}
    source_outputs = {
        name
        for name, node in overlay.source.nodes.items()
        if node.target_name == "output"
    }
    if not source_outputs:
        return

    for target_consumer, node in overlay.target.nodes.items():
        if node.target_name != "output":
            continue
        for edge in overlay.target.in_edges.get(target_consumer, ()):
            if edge.src not in target_only:
                continue
            target_nodes = _collect_target_only_ancestors(overlay, edge.src, target_only)
            external_anchors = _external_matched_predecessors(overlay, target_nodes, target_only, reverse_matches)
            for target_anchor in external_anchors:
                source_anchor = reverse_matches[target_anchor]
                if not any(overlay.source.reaches(source_anchor, output) for output in source_outputs):
                    continue
                _append_region(
                    regions,
                    seen,
                    "output",
                    source_anchor,
                    target_anchor,
                    next(iter(source_outputs)),
                    target_consumer,
                    edge.src,
                    "arg:0",
                    node.target_name,
                    tuple(
                        node_name
                        for node_name, target_node in sorted(overlay.target.nodes.items(), key=lambda item: item[1].topo_index)
                        if node_name in target_nodes
                    ),
                )


def _collect_target_only_ancestors(
    overlay: OverlayGraph,
    target_output: str,
    target_only: set[str],
) -> set[str]:
    collected: set[str] = set()

    def visit(node_name: str) -> None:
        if node_name not in target_only or node_name in collected:
            return
        collected.add(node_name)
        for predecessor in overlay.target.predecessors(node_name):
            visit(predecessor)

    visit(target_output)
    return collected


def _external_matched_predecessors(
    overlay: OverlayGraph,
    target_nodes: set[str],
    target_only: set[str],
    reverse_matches: dict[str, str],
) -> list[str]:
    anchors: set[str] = set()
    for node_name in target_nodes:
        for predecessor in overlay.target.predecessors(node_name):
            if predecessor in target_only:
                continue
            if predecessor in reverse_matches:
                anchors.add(predecessor)
    return [
        node_name
        for node_name, node in sorted(overlay.target.nodes.items(), key=lambda item: item[1].topo_index)
        if node_name in anchors
    ]


def _append_region(
    regions: list[DeltaRegion],
    seen: set[tuple[str, str, str, str, str]],
    kind: str,
    source_anchor: str,
    target_anchor: str,
    source_consumer: str,
    target_consumer: str,
    target_output: str,
    target_consumer_role: str,
    target_consumer_op: str,
    target_nodes: tuple[str, ...],
) -> None:
    key = (source_anchor, target_anchor, source_consumer, target_consumer, target_output)
    if key in seen:
        return
    seen.add(key)
    regions.append(
        DeltaRegion(
            kind=kind,
            source_anchor=source_anchor,
            target_anchor=target_anchor,
            source_consumer=source_consumer,
            target_consumer=target_consumer,
            target_output=target_output,
            target_consumer_role=target_consumer_role,
            target_consumer_op=target_consumer_op,
            target_nodes=target_nodes,
        )
    )


def _replacement_join_candidates(
    overlay: OverlayGraph,
    source_anchor: str,
    source_only: set[str],
) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    queue: list[tuple[str, bool]] = [(successor, False) for successor in overlay.source.successors(source_anchor)]
    visited: set[tuple[str, bool]] = set()
    while queue:
        node_name, crossed_source_only = queue.pop(0)
        state = (node_name, crossed_source_only)
        if state in visited:
            continue
        visited.add(state)

        target_match = overlay.matches.get(node_name)
        if target_match is not None:
            if crossed_source_only:
                candidates.append((node_name, target_match))
            continue

        if node_name not in source_only:
            continue
        for successor in overlay.source.successors(node_name):
            queue.append((successor, True))
    return candidates


def build_delta_subgraph(
    target_graph_module: GraphModule,
    region: DeltaRegion,
    compile_device: torch.device | str | None = None,
) -> DeltaSubgraph:
    """Build an FX module for the target-side delta region.

    The target anchor becomes the first placeholder. Other external tensor inputs
    become additional placeholders, which keeps this usable beyond attention masks.
    """
    target_nodes = {node.name: node for node in target_graph_module.graph.nodes}
    output_node = target_nodes[region.target_output]
    needed = _collect_needed_fx_nodes(output_node, region.target_anchor, set(region.target_nodes))

    graph = Graph()
    env: dict[Node, Node] = {}
    placeholders: list[str] = []
    device = torch.device(compile_device) if compile_device is not None else None

    def placeholder_for(node: Node) -> Node:
        if node in env:
            return env[node]
        name = f"delta_input_{len(placeholders)}"
        placeholders.append(node.name)
        copied = graph.placeholder(name)
        copied.meta.update(node.meta)
        env[node] = copied
        return copied

    for node in target_graph_module.graph.nodes:
        if node not in needed:
            continue
        if node.name == region.target_anchor:
            placeholder_for(node)
            continue
        if node.op == "placeholder":
            continue

        copied = graph.node_copy(
            node,
            lambda arg: placeholder_for(arg) if isinstance(arg, Node) and arg not in env else env[arg],
        )
        copied.args = _retarget_device(copied.args, device)
        copied.kwargs = _retarget_device(copied.kwargs, device)
        copied.meta.update(node.meta)
        env[node] = copied

    graph.output(env[output_node])
    graph.lint()
    return DeltaSubgraph(
        graph_module=GraphModule(target_graph_module, graph, "delta_region"),
        placeholders=tuple(placeholders),
        output=region.target_output,
    )


def _collect_target_region_nodes(
    overlay: OverlayGraph,
    target_anchor: str,
    target_output: str,
    target_only: set[str],
) -> list[str]:
    target = overlay.target
    collected: set[str] = set()

    def visit(node_name: str) -> None:
        if node_name == target_anchor:
            return
        if node_name not in target_only:
            return
        collected.add(node_name)
        for predecessor in target.predecessors(node_name):
            visit(predecessor)

    visit(target_output)
    return [
        node_name
        for node_name, node in sorted(target.nodes.items(), key=lambda item: item[1].topo_index)
        if node_name in collected
    ]


def _collect_needed_fx_nodes(output_node: Node, anchor_name: str, region_nodes: set[str]) -> set[Node]:
    needed: set[Node] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Node):
            if value in needed:
                return
            if value.name != anchor_name and value.name not in region_nodes and value.op != "placeholder":
                return
            needed.add(value)
            for arg in value.args:
                visit(arg)
            for arg in value.kwargs.values():
                visit(arg)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)

    visit(output_node)
    return needed


def _retarget_device(value: Any, device: torch.device | None) -> Any:
    if device is None:
        return value
    if isinstance(value, torch.device):
        return device
    if isinstance(value, tuple):
        return tuple(_retarget_device(item, device) for item in value)
    if isinstance(value, list):
        return [_retarget_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _retarget_device(item, device) for key, item in value.items()}
    return value
