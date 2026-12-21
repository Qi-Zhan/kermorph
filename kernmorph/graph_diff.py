from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal


Membership = Literal["source", "target", "both"]


@dataclass(frozen=True)
class DagNode:
    """A normalized FX node used by graph matching.

    `label` is the match key, while `target` keeps the original callable/object
    for later stages that need executable metadata.
    """

    name: str
    label: str
    op: str
    target: Any
    target_name: str
    topo_index: int
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] | None = None
    num_users: int = 0
    # FX tensor_meta is preserved so later synthesis can recover shape/dtype
    # for anchors without re-running graph analysis.
    tensor_meta: Any = None


@dataclass(frozen=True)
class DagEdge:
    """A data-dependency edge between FX nodes."""

    src: str
    dst: str
    # Role records how the value flows into the consumer, e.g. arg:0 or kw:mask.
    # It prevents unrelated same-label nodes from matching through wrong inputs.
    role: str


@dataclass
class FxDag:
    """A compact DAG view of an FX graph with cached reachability."""

    nodes: dict[str, DagNode]
    edges: list[DagEdge]
    in_edges: dict[str, list[DagEdge]]
    out_edges: dict[str, list[DagEdge]]
    # Transitive closure used by anchor matching to preserve ordering constraints.
    reachable: dict[str, set[str]]
    # Exported guards remain executable in the original graph, but are not
    # numeric-computation anchors or mutation targets.
    metadata_constraints: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def from_graph_module(cls, graph_module: Any) -> "FxDag":
        """Convert an FX GraphModule into a labeled data-dependency DAG."""
        nodes: dict[str, DagNode] = {}
        edges: list[DagEdge] = []

        all_nodes = list(graph_module.graph.nodes)
        guards = [node for node in all_nodes
                  if node.op == "call_function"
                  and _target_name(node.target) == "aten::_assert_tensor_metadata"
                  and not node.users]
        guard_set = set(guards)
        constraints = tuple({"name": node.name, "op": _target_name(node.target),
                             "inputs": [(parent.name, role) for parent, role in _iter_node_inputs(node)],
                             "arguments": repr(node.args), "keywords": repr(node.kwargs)}
                            for node in guards)
        fx_nodes = [node for node in all_nodes if node not in guard_set]
        placeholder_index = 0
        for topo_index, node in enumerate(fx_nodes):
            label = _node_label(node, graph_module, placeholder_index)
            if node.op == "placeholder":
                placeholder_index += 1
            nodes[node.name] = DagNode(
                name=node.name,
                label=label,
                op=str(node.op),
                target=node.target,
                target_name=_target_name(node.target),
                topo_index=topo_index,
                args=tuple(node.args),
                kwargs=dict(node.kwargs),
                num_users=sum(user not in guard_set for user in node.users),
                tensor_meta=node.meta.get("tensor_meta"),
            )

        for node in fx_nodes:
            for parent, role in _iter_node_inputs(node):
                edges.append(DagEdge(src=parent.name, dst=node.name, role=role))

        in_edges: dict[str, list[DagEdge]] = defaultdict(list)
        out_edges: dict[str, list[DagEdge]] = defaultdict(list)
        for edge in edges:
            in_edges[edge.dst].append(edge)
            out_edges[edge.src].append(edge)
        return cls(
            nodes=nodes,
            edges=edges,
            in_edges=dict(in_edges),
            out_edges=dict(out_edges),
            reachable=_compute_reachable(nodes, out_edges),
            metadata_constraints=constraints,
        )

    def predecessors(self, node: str) -> list[str]:
        return [edge.src for edge in self.in_edges.get(node, [])]

    def successors(self, node: str) -> list[str]:
        return [edge.dst for edge in self.out_edges.get(node, [])]

    def has_edge(self, src: str, dst: str, role: str) -> bool:
        return any(edge.dst == dst and edge.role == role for edge in self.out_edges.get(src, []))

    def reaches(self, src: str, dst: str) -> bool:
        return dst in self.reachable.get(src, set())


@dataclass(frozen=True)
class OverlayNode:
    """One node in the shared source/target overlay graph."""

    id: str
    # Original node names in each side. One is None for source-only/target-only.
    source: str | None
    target: str | None
    label: str
    membership: Membership


@dataclass(frozen=True)
class OverlayEdge:
    """One data-dependency edge in the shared source/target overlay graph."""

    src: str
    dst: str
    role: str
    membership: Membership
    # Keep original edges so synthesis can map overlay edges back to FX node names.
    source: DagEdge | None = None
    target: DagEdge | None = None


@dataclass
class OverlayGraph:
    """Source and target DAGs plus their matched shared structure."""

    source: FxDag
    target: FxDag
    # Mapping from source FX node name to target FX node name.
    matches: dict[str, str]
    nodes: dict[str, OverlayNode]
    edges: list[OverlayEdge]

    def nodes_with(self, membership: Membership) -> list[OverlayNode]:
        return [node for node in self.nodes.values() if node.membership == membership]

    def edges_with(self, membership: Membership) -> list[OverlayEdge]:
        return [edge for edge in self.edges if edge.membership == membership]

    def to_dot(
        self,
        name: str = "overlay",
        max_label_chars: int = 160,
        detail: str = "compact",
    ) -> str:
        from kernmorph.visualize import overlay_to_dot

        return overlay_to_dot(self, name=name, max_label_chars=max_label_chars, detail=detail)

    def print_dot(
        self,
        name: str = "overlay",
        max_label_chars: int = 160,
        detail: str = "compact",
        file=None,
    ) -> None:
        from kernmorph.visualize import print_overlay_dot

        print_overlay_dot(
            self,
            name=name,
            max_label_chars=max_label_chars,
            detail=detail,
            file=file,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata_constraints": {"source": list(self.source.metadata_constraints),
                                     "target": list(self.target.metadata_constraints)},
            "nodes": [
                {
                    "id": node.id,
                    "source": node.source,
                    "target": node.target,
                    "label": node.label,
                    "membership": node.membership,
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "src": edge.src,
                    "dst": edge.dst,
                    "role": edge.role,
                    "membership": edge.membership,
                    "source": _edge_to_tuple(edge.source),
                    "target": _edge_to_tuple(edge.target),
                }
                for edge in self.edges
            ],
            "matches": dict(self.matches),
        }


def diff_fx_graphs(source_graph_module: Any, target_graph_module: Any) -> OverlayGraph:
    """Return one overlay graph with source/target/both node and edge membership."""
    source = FxDag.from_graph_module(source_graph_module)
    target = FxDag.from_graph_module(target_graph_module)
    matches = match_labeled_dags(source, target)
    return build_overlay(source, target, matches)


def match_labeled_dags(source: FxDag, target: FxDag) -> dict[str, str]:
    """Approximate a maximum common subgraph with deterministic anchor growth."""
    matches: dict[str, str] = {}
    used_targets: set[str] = set()

    # Unique labels are high-confidence anchors; later matches must preserve
    # reachability against these anchors.
    for src_name, tgt_name in _initial_anchor_matches(source, target):
        matches[src_name] = tgt_name
        used_targets.add(tgt_name)

    while True:
        best: tuple[int, int, str, str] | None = None
        for src_name, src_node in source.nodes.items():
            if src_name in matches:
                continue
            for tgt_name, tgt_node in target.nodes.items():
                if tgt_name in used_targets or src_node.label != tgt_node.label:
                    continue
                if not _topology_compatible(source, target, matches, src_name, tgt_name):
                    continue
                score = _candidate_score(source, target, matches, src_name, tgt_name)
                if score <= 0:
                    continue
                tie_breaker = -abs(src_node.topo_index - tgt_node.topo_index)
                candidate = (score, tie_breaker, src_name, tgt_name)
                if best is None or candidate > best:
                    best = candidate

        if best is None:
            break
        _, _, src_name, tgt_name = best
        matches[src_name] = tgt_name
        used_targets.add(tgt_name)

    return matches


def build_overlay(source: FxDag, target: FxDag, matches: dict[str, str]) -> OverlayGraph:
    """Merge two DAGs according to node matches and preserve unmatched structure."""
    reverse_matches = {target_name: source_name for source_name, target_name in matches.items()}
    nodes: dict[str, OverlayNode] = {}
    source_to_overlay: dict[str, str] = {}
    target_to_overlay: dict[str, str] = {}

    for src_name, src_node in source.nodes.items():
        tgt_name = matches.get(src_name)
        if tgt_name is None:
            overlay_id = f"source:{src_name}"
            nodes[overlay_id] = OverlayNode(
                id=overlay_id,
                source=src_name,
                target=None,
                label=src_node.label,
                membership="source",
            )
            source_to_overlay[src_name] = overlay_id
            continue

        overlay_id = f"both:{src_name}|{tgt_name}"
        nodes[overlay_id] = OverlayNode(
            id=overlay_id,
            source=src_name,
            target=tgt_name,
            label=src_node.label,
            membership="both",
        )
        source_to_overlay[src_name] = overlay_id
        target_to_overlay[tgt_name] = overlay_id

    for tgt_name, tgt_node in target.nodes.items():
        if tgt_name in reverse_matches:
            continue
        overlay_id = f"target:{tgt_name}"
        nodes[overlay_id] = OverlayNode(
            id=overlay_id,
            source=None,
            target=tgt_name,
            label=tgt_node.label,
            membership="target",
        )
        target_to_overlay[tgt_name] = overlay_id

    overlay_edges: list[OverlayEdge] = []
    consumed_target_edges: Counter[tuple[str, str, str]] = Counter()
    target_edge_counts = Counter((edge.src, edge.dst, edge.role) for edge in target.edges)

    for edge in source.edges:
        mapped_src = matches.get(edge.src)
        mapped_dst = matches.get(edge.dst)
        target_key = (mapped_src, mapped_dst, edge.role)
        source_overlay_src = source_to_overlay[edge.src]
        source_overlay_dst = source_to_overlay[edge.dst]

        if (
            mapped_src is not None
            and mapped_dst is not None
            and consumed_target_edges[target_key] < target_edge_counts[target_key]
        ):
            consumed_target_edges[target_key] += 1
            overlay_edges.append(
                OverlayEdge(
                    src=source_overlay_src,
                    dst=source_overlay_dst,
                    role=edge.role,
                    membership="both",
                    source=edge,
                    target=DagEdge(*target_key),
                )
            )
        else:
            overlay_edges.append(
                OverlayEdge(
                    src=source_overlay_src,
                    dst=source_overlay_dst,
                    role=edge.role,
                    membership="source",
                    source=edge,
                )
            )

    for edge in target.edges:
        target_key = (edge.src, edge.dst, edge.role)
        if consumed_target_edges[target_key] > 0:
            consumed_target_edges[target_key] -= 1
            continue
        overlay_edges.append(
            OverlayEdge(
                src=target_to_overlay[edge.src],
                dst=target_to_overlay[edge.dst],
                role=edge.role,
                membership="target",
                target=edge,
            )
        )

    return OverlayGraph(source=source, target=target, matches=matches, nodes=nodes, edges=overlay_edges)


def _initial_anchor_matches(source: FxDag, target: FxDag) -> list[tuple[str, str]]:
    source_by_label: dict[str, list[str]] = defaultdict(list)
    target_by_label: dict[str, list[str]] = defaultdict(list)
    for name, node in source.nodes.items():
        source_by_label[node.label].append(name)
    for name, node in target.nodes.items():
        target_by_label[node.label].append(name)

    anchors: list[tuple[str, str]] = []
    tentative: dict[str, str] = {}
    for label, src_names in source_by_label.items():
        tgt_names = target_by_label.get(label, [])
        if len(src_names) == 1 and len(tgt_names) == 1:
            src_name = src_names[0]
            tgt_name = tgt_names[0]
            if _topology_compatible(source, target, tentative, src_name, tgt_name):
                anchors.append((src_name, tgt_name))
                tentative[src_name] = tgt_name
    anchors.sort(key=lambda pair: source.nodes[pair[0]].topo_index)
    return anchors


def _candidate_score(
    source: FxDag,
    target: FxDag,
    matches: dict[str, str],
    src_name: str,
    tgt_name: str,
) -> int:
    reverse_matches = {target_name: source_name for source_name, target_name in matches.items()}
    score = 1
    for edge in source.in_edges.get(src_name, []):
        matched_parent = matches.get(edge.src)
        if matched_parent is not None and target.has_edge(matched_parent, tgt_name, edge.role):
            score += 8
    for edge in source.out_edges.get(src_name, []):
        matched_child = matches.get(edge.dst)
        if matched_child is not None and target.has_edge(tgt_name, matched_child, edge.role):
            score += 8
    for edge in target.in_edges.get(tgt_name, []):
        matched_parent = reverse_matches.get(edge.src)
        if matched_parent is not None and _source_has_edge(source, matched_parent, src_name, edge.role):
            score += 4
    for edge in target.out_edges.get(tgt_name, []):
        matched_child = reverse_matches.get(edge.dst)
        if matched_child is not None and _source_has_edge(source, src_name, matched_child, edge.role):
            score += 4

    score -= abs(len(source.predecessors(src_name)) - len(target.predecessors(tgt_name)))
    score -= abs(len(source.successors(src_name)) - len(target.successors(tgt_name)))
    return score


def _source_has_edge(source: FxDag, src: str, dst: str, role: str) -> bool:
    return source.has_edge(src, dst, role)


def _topology_compatible(
    source: FxDag,
    target: FxDag,
    matches: dict[str, str],
    src_name: str,
    tgt_name: str,
) -> bool:
    for matched_src, matched_tgt in matches.items():
        if source.reaches(src_name, matched_src) != target.reaches(tgt_name, matched_tgt):
            return False
        if source.reaches(matched_src, src_name) != target.reaches(matched_tgt, tgt_name):
            return False
    return True


def _compute_reachable(
    nodes: dict[str, DagNode],
    out_edges: dict[str, list[DagEdge]],
) -> dict[str, set[str]]:
    reachable: dict[str, set[str]] = {}

    def visit(node: str) -> set[str]:
        if node in reachable:
            return reachable[node]
        seen: set[str] = set()
        for edge in out_edges.get(node, []):
            seen.add(edge.dst)
            seen.update(visit(edge.dst))
        reachable[node] = seen
        return seen

    for name in nodes:
        visit(name)
    return reachable


def _node_label(node: Any, graph_module: Any, placeholder_index: int) -> str:
    if node.op == "placeholder":
        return f"placeholder:{placeholder_index}"
    if node.op == "output":
        return "output"
    if node.op == "call_function":
        return f"call_function:{_target_name(node.target)}:{_literal_signature(node)}"
    if node.op == "call_method":
        return f"call_method:{_target_name(node.target)}:{_literal_signature(node)}"
    if node.op == "call_module":
        module_type = _module_type_name(graph_module, str(node.target))
        return f"call_module:{module_type}:{_literal_signature(node)}"
    if node.op == "get_attr":
        return f"get_attr:{_target_name(node.target)}"
    return f"{node.op}:{_target_name(node.target)}:{_literal_signature(node)}"


def _module_type_name(graph_module: Any, target: str) -> str:
    try:
        return type(graph_module.get_submodule(target)).__qualname__
    except Exception:
        return target


def _target_name(target: Any) -> str:
    schema = getattr(target, "_schema", None)
    if schema is not None:
        name = getattr(schema, "name", None)
        overload = getattr(schema, "overload_name", "")
        if name:
            return f"{name}.{overload}" if overload else str(name)
    if hasattr(target, "__module__") and hasattr(target, "__name__"):
        module = str(target.__module__)
        name = str(target.__name__)
        if module and module != "builtins":
            return f"{module}.{name}"
        return name
    return str(target)


def _literal_signature(node: Any) -> str:
    parts: list[str] = []
    for index, arg in enumerate(node.args):
        if not _is_fx_node(arg):
            parts.append(f"arg{index}={_literal_repr(arg)}")
    for key, value in sorted(node.kwargs.items()):
        if not _is_fx_node(value):
            parts.append(f"kw:{key}={_literal_repr(value)}")
    return "|".join(parts)


def _literal_repr(value: Any) -> str:
    if _is_fx_node(value):
        return "<node>"
    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}({','.join(_literal_repr(item) for item in value)})"
    if isinstance(value, dict):
        items = ",".join(f"{key}:{_literal_repr(value[key])}" for key in sorted(value))
        return f"dict({items})"
    return str(value)


def _iter_node_inputs(node: Any) -> list[tuple[Any, str]]:
    inputs: list[tuple[Any, str]] = []

    def visit(value: Any, role: str) -> None:
        if _is_fx_node(value):
            inputs.append((value, role))
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{role}.{index}")
            return
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], f"{role}.{key}")

    for index, arg in enumerate(node.args):
        visit(arg, f"arg:{index}")
    for key in sorted(node.kwargs):
        visit(node.kwargs[key], f"kw:{key}")
    return inputs


def _is_fx_node(value: Any) -> bool:
    return hasattr(value, "op") and hasattr(value, "target") and hasattr(value, "name")


def _edge_to_tuple(edge: DagEdge | None) -> tuple[str, str, str] | None:
    if edge is None:
        return None
    return (edge.src, edge.dst, edge.role)
