from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node

from kernmorph.graph_diff import OverlayGraph
from kernmorph.inductor_bridge import InductorExpr, InductorInputBuffer, InductorLoopBody, InductorProgram


class UnsupportedViewLoweringError(RuntimeError):
    pass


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
    # Pure bypass: reconnect an existing operand, without introducing a helper.
    source_bypass_op: str | None = None
    source_bypass_inputs: tuple[str, ...] = ()
    bypass_arg_index: int = 0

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
            "source_bypass_op": self.source_bypass_op,
            "source_bypass_inputs": list(self.source_bypass_inputs),
            "bypass_arg_index": self.bypass_arg_index,
        }


@dataclass(frozen=True)
class DeltaSubgraph:
    """Executable FX module containing only one target-side delta region."""

    graph_module: GraphModule
    # Original target FX node names bound to graph_module placeholders.
    placeholders: tuple[str, ...]
    # Original target FX placeholder names that each delta placeholder derives
    # from through transparent tensor conversions, when recoverable.
    placeholder_origins: tuple[str | None, ...]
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
    # Multi-stage Inductor program when the delta uses reductions or temporaries.
    loop_program: InductorProgram | None = None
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
        if self.loop_program is not None:
            result["inductor_program"] = self.loop_program.summary()
        return result


@dataclass(frozen=True)
class _AffineCoord:
    coeffs: tuple[int, ...]
    constant: int = 0

    def scale_add(self, scale: int, offset: int) -> "_AffineCoord":
        return _AffineCoord(
            coeffs=tuple(scale * coeff for coeff in self.coeffs),
            constant=scale * self.constant + offset,
        )


@dataclass(frozen=True)
class _ViewValue:
    placeholder_index: int
    base_shape: tuple[int, ...]
    shape: tuple[int, ...]
    coords: tuple[_AffineCoord, ...]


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

    regions.extend(_find_operand_bypasses(overlay, source_only))
    _append_output_tail_regions(overlay, target_only, regions, seen)
    return regions


def _find_operand_bypasses(overlay: OverlayGraph, source_only: set[str]) -> list[DeltaRegion]:
    """Recognize an operand bypass only when every use is explicitly rewired.

    Source-only operators with surviving/different consumers are not globally
    deleted. Longer paths remain unsupported rather than being guessed.
    """
    result = []
    for name in sorted(source_only, key=lambda n: overlay.source.nodes[n].topo_index):
        node = overlay.source.nodes[name]
        incoming = sorted(overlay.source.in_edges.get(name, ()), key=lambda e: e.role)
        outgoing = overlay.source.out_edges.get(name, ())
        if not outgoing or len(incoming) != 2 or [e.role for e in incoming] != ["arg:0", "arg:1"]:
            continue
        for index, edge in enumerate(incoming):
            target_anchor = overlay.matches.get(edge.src)
            if target_anchor is None:
                continue
            if not all(consumer.dst in overlay.matches and
                       overlay.target.has_edge(target_anchor, overlay.matches[consumer.dst], consumer.role)
                       for consumer in outgoing):
                continue
            consumer = outgoing[0]
            result.append(DeltaRegion(
                kind="bypass", source_anchor=edge.src, target_anchor=target_anchor,
                source_consumer=consumer.dst, target_consumer=overlay.matches[consumer.dst],
                target_output=target_anchor, target_consumer_role=consumer.role,
                target_consumer_op=overlay.target.nodes[overlay.matches[consumer.dst]].target_name,
                target_nodes=(), source_bypass_op=node.target_name,
                source_bypass_inputs=tuple(e.src for e in incoming), bypass_arg_index=index,
            ))
            break
    return result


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
        placeholder_origins=tuple(_placeholder_origin_name(target_nodes[name]) for name in placeholders),
        output=region.target_output,
    )


def _placeholder_origin_name(node: Node) -> str | None:
    if node.op == "placeholder":
        return node.name
    if not _is_transparent_placeholder_origin_op(node):
        return None
    node_args = [arg for arg in node.args if isinstance(arg, Node)]
    if len(node_args) != 1:
        return None
    return _placeholder_origin_name(node_args[0])


def _is_transparent_placeholder_origin_op(node: Node) -> bool:
    if node.op != "call_function":
        return False
    target = str(node.target)
    return target in {
        "aten.to.dtype",
        "aten.detach.default",
        "aten.clone.default",
        "aten.contiguous.default",
        "aten.view.default",
        "aten.reshape.default",
    }


def lower_view_subgraph_to_loop_body(subgraph: DeltaSubgraph) -> InductorLoopBody | None:
    """Lower a view-only FX delta into an affine load/store LoopBody.

    This handles view semantics that Inductor may not materialize as a pointwise
    store, e.g. aten.slice.Tensor. Non-view subgraphs return None so the caller
    can continue with normal Inductor lowering.
    """
    nodes = list(subgraph.graph_module.graph.nodes)
    call_nodes = [node for node in nodes if node.op == "call_function"]
    if not call_nodes:
        return None
    if not all(_is_supported_view_target(node.target) for node in call_nodes):
        # Mixed view/arithmetic graphs belong to general Inductor lowering.
        return None

    env: dict[Node, _ViewValue] = {}
    placeholder_index = 0
    output_value: _ViewValue | None = None

    for node in nodes:
        if node.op == "placeholder":
            shape = _tensor_shape(node)
            if shape is None:
                raise UnsupportedViewLoweringError(f"view placeholder {node.name!r} has no tensor shape metadata")
            if any(dim <= 0 for dim in shape):
                raise UnsupportedViewLoweringError(f"view placeholder {node.name!r} has non-positive shape {shape}")
            coords = tuple(
                _AffineCoord(tuple(1 if index == dim else 0 for index in range(len(shape))))
                for dim in range(len(shape))
            )
            env[node] = _ViewValue(
                placeholder_index=placeholder_index,
                base_shape=shape,
                shape=shape,
                coords=coords,
            )
            placeholder_index += 1
            continue

        if node.op == "call_function":
            env[node] = _lower_view_call(node, env)
            continue

        if node.op == "output":
            output_value = _resolve_output_view(node, env)
            continue

    if output_value is None:
        raise UnsupportedViewLoweringError("view delta subgraph has no view output")
    if output_value.placeholder_index != 0:
        raise UnsupportedViewLoweringError("view delta output is not derived from the first placeholder")
    if any(dim <= 0 for dim in output_value.shape):
        raise UnsupportedViewLoweringError(f"view output has non-positive shape {output_value.shape}")

    output_index = _flatten_index_expr(_logical_coords(len(output_value.shape)), output_value.shape)
    input_index = _flatten_index_expr(output_value.coords, output_value.base_shape)
    input_buffer = "arg0_1"
    return InductorLoopBody(
        var_ranges={f"p{index}": str(dim) for index, dim in enumerate(output_value.shape)},
        index_defs={
            "index0": output_index,
            "index1": input_index,
        },
        store_buffer="buf0",
        store_index=InductorExpr("index", (output_index,)),
        store_value=InductorExpr(
            "load",
            (
                input_buffer,
                InductorExpr("index", (input_index,)),
            ),
        ),
        input_buffers=(InductorInputBuffer(buffer_name=input_buffer, graph_arg_index=0),),
    )


def _lower_view_call(node: Node, env: dict[Node, _ViewValue]) -> _ViewValue:
    if _target_name(node.target) == "aten.slice.Tensor":
        return _lower_slice_view(node, env)
    raise UnsupportedViewLoweringError(f"unsupported view op: {_target_name(node.target)}")


def _lower_slice_view(node: Node, env: dict[Node, _ViewValue]) -> _ViewValue:
    if not node.args or not isinstance(node.args[0], Node):
        raise UnsupportedViewLoweringError("aten.slice.Tensor expects a tensor input")
    base = env.get(node.args[0])
    if base is None:
        raise UnsupportedViewLoweringError("aten.slice.Tensor input is not a view value")
    rank = len(base.shape)
    dim = _normalize_dim(_int_arg(node.args, 1, 0), rank)
    step = _int_arg(node.args, 4, 1)
    if step <= 0:
        raise UnsupportedViewLoweringError(f"aten.slice.Tensor only supports positive step, got {step}")
    start = _normalize_slice_bound(_optional_int_arg(node.args, 2), base.shape[dim], default=0)
    end = _normalize_slice_bound(_optional_int_arg(node.args, 3), base.shape[dim], default=base.shape[dim])
    if end < start:
        end = start

    output_shape = _tensor_shape(node)
    if output_shape is None:
        output_shape = tuple(
            _slice_extent(start, end, step) if index == dim else size
            for index, size in enumerate(base.shape)
        )
    if len(output_shape) != rank:
        raise UnsupportedViewLoweringError("aten.slice.Tensor changed rank unexpectedly")

    coords = list(base.coords)
    coords[dim] = coords[dim].scale_add(step, start)
    return _ViewValue(
        placeholder_index=base.placeholder_index,
        base_shape=base.base_shape,
        shape=output_shape,
        coords=tuple(coords),
    )


def _resolve_output_view(node: Node, env: dict[Node, _ViewValue]) -> _ViewValue:
    if len(node.args) != 1:
        raise UnsupportedViewLoweringError("view delta output expects one arg tuple")
    output = node.args[0]
    if isinstance(output, tuple):
        if len(output) != 1:
            raise UnsupportedViewLoweringError("view delta output tuple must contain one value")
        output = output[0]
    if not isinstance(output, Node):
        raise UnsupportedViewLoweringError("view delta output is not an FX node")
    result = env.get(output)
    if result is None:
        raise UnsupportedViewLoweringError("view delta output is not a view value")
    return result


def _is_supported_view_target(target: Any) -> bool:
    return _target_name(target) == "aten.slice.Tensor"


def _is_view_target(target: Any) -> bool:
    return _target_name(target).startswith("aten.slice") or _target_name(target).startswith("aten.select")


def _target_name(target: Any) -> str:
    if hasattr(target, "_schema"):
        base = str(target._schema.name).replace("::", ".")
        return base + ("." + target._schema.overload_name if target._schema.overload_name else "")
    if hasattr(target, "__module__") and hasattr(target, "__name__"):
        return f"{target.__module__}.{target.__name__}"
    return str(target)


def _tensor_shape(node: Node) -> tuple[int, ...] | None:
    tensor_meta = node.meta.get("tensor_meta")
    shape = getattr(tensor_meta, "shape", None)
    if shape is None:
        return None
    return tuple(int(dim) for dim in shape)


def _int_arg(args: tuple[Any, ...], index: int, default: int) -> int:
    if index >= len(args):
        return default
    value = args[index]
    if value is None:
        return default
    if not isinstance(value, int):
        raise UnsupportedViewLoweringError(f"expected integer view argument at index {index}, got {value!r}")
    return int(value)


def _optional_int_arg(args: tuple[Any, ...], index: int) -> int | None:
    if index >= len(args):
        return None
    value = args[index]
    if value is None:
        return None
    if not isinstance(value, int):
        raise UnsupportedViewLoweringError(f"expected integer slice bound at index {index}, got {value!r}")
    return int(value)


def _normalize_dim(dim: int, rank: int) -> int:
    if dim < 0:
        dim += rank
    if dim < 0 or dim >= rank:
        raise UnsupportedViewLoweringError(f"view dim {dim} out of range for rank {rank}")
    return dim


def _normalize_slice_bound(value: int | None, dim_size: int, default: int) -> int:
    if value is None:
        value = default
    if value < 0:
        value += dim_size
    return min(max(value, 0), dim_size)


def _slice_extent(start: int, end: int, step: int) -> int:
    if end <= start:
        return 0
    return (end - start + step - 1) // step


def _logical_coords(rank: int) -> tuple[_AffineCoord, ...]:
    return tuple(
        _AffineCoord(tuple(1 if index == dim else 0 for index in range(rank)))
        for dim in range(rank)
    )


def _flatten_index_expr(coords: tuple[_AffineCoord, ...], shape: tuple[int, ...]) -> str:
    strides = _row_major_strides(shape)
    terms: list[str] = []
    constant = 0
    for coord, stride in zip(coords, strides, strict=True):
        constant += coord.constant * stride
        for index, coeff in enumerate(coord.coeffs):
            scaled = coeff * stride
            if scaled == 0:
                continue
            symbol = f"p{index}"
            if scaled == 1:
                terms.append(symbol)
            elif scaled == -1:
                terms.append(f"-{symbol}")
            else:
                terms.append(f"{scaled}*{symbol}")
    if constant:
        terms.append(str(constant))
    return _join_index_terms(terms)


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    for index in range(len(shape)):
        suffix = shape[index + 1 :]
        strides.append(reduce(mul, suffix, 1))
    return tuple(strides)


def _join_index_terms(terms: list[str]) -> str:
    if not terms:
        return "0"
    result = terms[0]
    for term in terms[1:]:
        if term.startswith("-"):
            result += f" - {term[1:]}"
        else:
            result += f" + {term}"
    return result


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
