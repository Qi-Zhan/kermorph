from __future__ import annotations

import sys
from typing import Literal, TextIO

from kernmorph.graph_diff import DagNode, Membership, OverlayEdge, OverlayGraph, OverlayNode


OverlayDetail = Literal["compact", "fx"]


_NODE_STYLE = {
    "both": {"color": "#4f5d75", "fillcolor": "#eef3ff"},
    "source": {"color": "#b54708", "fillcolor": "#fff4e5"},
    "target": {"color": "#027a48", "fillcolor": "#ecfdf3"},
}

_EDGE_STYLE = {
    "both": {"color": "#4f5d75", "style": "solid"},
    "source": {"color": "#b54708", "style": "dashed"},
    "target": {"color": "#027a48", "style": "dashed"},
}


def overlay_to_dot(
    overlay: OverlayGraph,
    *,
    name: str = "overlay",
    max_label_chars: int = 160,
    detail: OverlayDetail = "compact",
) -> str:
    lines = [
        f"digraph {_dot_id(name)} {{",
        "  graph [rankdir=TB, concentrate=false];",
        '  node [shape=record, style="rounded,filled", fontname="monospace", fontsize=10, margin="0.08,0.05"];',
        '  edge [fontname="monospace", fontsize=9, arrowsize=0.7];',
        "",
    ]

    for node in overlay.nodes.values():
        lines.append(_render_node(overlay, node, max_label_chars=max_label_chars, detail=detail))

    if overlay.nodes:
        lines.append("")

    for edge in overlay.edges:
        lines.append(_render_edge(edge))

    lines.append("}")
    return "\n".join(lines) + "\n"


def print_overlay_dot(
    overlay: OverlayGraph,
    *,
    name: str = "overlay",
    max_label_chars: int = 160,
    detail: OverlayDetail = "compact",
    file: TextIO | None = None,
) -> None:
    output = sys.stdout if file is None else file
    output.write(overlay_to_dot(overlay, name=name, max_label_chars=max_label_chars, detail=detail))


def _render_node(
    overlay: OverlayGraph,
    node: OverlayNode,
    *,
    max_label_chars: int,
    detail: OverlayDetail,
) -> str:
    style = _NODE_STYLE[node.membership]
    label_lines = _node_record_fields(
        overlay,
        node,
        max_label_chars=max_label_chars,
        detail=detail,
    )
    attrs = {
        "label": _record_label(label_lines),
        "color": style["color"],
        "fillcolor": style["fillcolor"],
    }
    return f"  {_dot_string(node.id)} [{_attrs(attrs)}];"


def _render_edge(edge: OverlayEdge) -> str:
    style = _EDGE_STYLE[edge.membership]
    attrs = {
        "label": _edge_label(edge),
        "color": style["color"],
        "style": style["style"],
    }
    return f"  {_dot_string(edge.src)} -> {_dot_string(edge.dst)} [{_attrs(attrs)}];"


def _edge_label(edge: OverlayEdge) -> str:
    if edge.role:
        return f"{edge.membership}:{edge.role}"
    return edge.membership


def _node_record_fields(
    overlay: OverlayGraph,
    node: OverlayNode,
    *,
    max_label_chars: int,
    detail: OverlayDetail,
) -> list[str]:
    source_node = overlay.source.nodes.get(node.source) if node.source is not None else None
    target_node = overlay.target.nodes.get(node.target) if node.target is not None else None
    primary = source_node or target_node

    fields = [
        f"membership={node.membership}",
        f"source=%{node.source}" if node.source is not None else "source=-",
        f"target=%{node.target}" if node.target is not None else "target=-",
    ]
    if primary is None:
        fields.append(_shorten(node.label, max_label_chars))
        return fields

    fields.extend(
        [
            f"op_code={primary.op}",
            f"target={_shorten(primary.target_name, max_label_chars)}",
        ]
    )
    fields.extend(
        _arg_fields(
            source_node,
            target_node,
            max_label_chars=max_label_chars,
            detail=detail,
        )
    )
    if detail == "fx":
        fields.append(_num_users_field(source_node, target_node))
        fields.extend(_tensor_meta_fields(source_node, target_node, max_label_chars=max_label_chars))
    return fields


def _arg_fields(
    source_node: DagNode | None,
    target_node: DagNode | None,
    *,
    max_label_chars: int,
    detail: OverlayDetail,
) -> list[str]:
    primary = source_node or target_node
    if primary is None:
        return []

    fields: list[str] = []
    source_args = _display_args(source_node.args) if source_node is not None else ()
    target_args = _display_args(target_node.args) if target_node is not None else ()
    primary_args = _display_args(primary.args)
    if source_node is not None and target_node is not None and source_args != target_args:
        fields.append(f"src_args={_format_args(source_args, max_label_chars)}")
        fields.append(f"tgt_args={_format_args(target_args, max_label_chars)}")
    elif primary_args and detail == "fx":
        fields.append(f"args={_format_args(primary_args, max_label_chars)}")

    source_kwargs = _display_kwargs(source_node.kwargs) if source_node is not None else ()
    target_kwargs = _display_kwargs(target_node.kwargs) if target_node is not None else ()
    primary_kwargs = _display_kwargs(primary.kwargs)
    if source_node is not None and target_node is not None and source_kwargs != target_kwargs:
        fields.append(f"src_kwargs={_format_kwargs(source_kwargs, max_label_chars)}")
        fields.append(f"tgt_kwargs={_format_kwargs(target_kwargs, max_label_chars)}")
    elif primary_kwargs and detail == "fx":
        fields.append(f"kwargs={_format_kwargs(primary_kwargs, max_label_chars)}")
    return fields


def _num_users_field(source_node: DagNode | None, target_node: DagNode | None) -> str:
    if source_node is not None and target_node is not None:
        return f"num_users=src:{source_node.num_users}, tgt:{target_node.num_users}"
    node = source_node or target_node
    if node is None:
        return "num_users=0"
    return f"num_users={node.num_users}"


def _tensor_meta_fields(
    source_node: DagNode | None,
    target_node: DagNode | None,
    *,
    max_label_chars: int,
) -> list[str]:
    primary = source_node or target_node
    if primary is None:
        return []
    if (
        source_node is not None
        and target_node is not None
        and _tensor_meta_lines(source_node.tensor_meta) != _tensor_meta_lines(target_node.tensor_meta)
    ):
        return [
            f"src_{_shorten(line, max_label_chars)}"
            for line in _tensor_meta_lines(source_node.tensor_meta)
        ] + [
            f"tgt_{_shorten(line, max_label_chars)}"
            for line in _tensor_meta_lines(target_node.tensor_meta)
        ]
    return [_shorten(line, max_label_chars) for line in _tensor_meta_lines(primary.tensor_meta)]


def _format_args(values: tuple[str, ...], max_label_chars: int) -> str:
    return _shorten("(" + ", ".join(values) + ")", max_label_chars)


def _format_kwargs(values: tuple[tuple[str, str], ...], max_label_chars: int) -> str:
    text = "{" + ", ".join(f"{key}: {value}" for key, value in values) + "}"
    return _shorten(text, max_label_chars)


def _display_args(values: object) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        return ()
    return tuple(_display_value(value) for value in values)


def _display_kwargs(values: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(values, dict):
        return ()
    return tuple((str(key), _display_value(values[key])) for key in sorted(values))


def _display_value(value: object, max_items: int = 8) -> str:
    if _is_fx_node(value):
        return f"%{value.name}"
    if _is_tensor_like(value):
        return f"{getattr(value, 'dtype', type(value).__name__)}{tuple(value.shape)}"
    if isinstance(value, tuple):
        items = [_display_value(item) for item in value[:max_items]]
        if len(value) > max_items:
            items.append("...")
        return "(" + ", ".join(items) + ")"
    if isinstance(value, list):
        items = [_display_value(item) for item in value[:max_items]]
        if len(value) > max_items:
            items.append("...")
        return "[" + ", ".join(items) + "]"
    if isinstance(value, dict):
        items = []
        for index, key in enumerate(sorted(value)):
            if index >= max_items:
                items.append("...")
                break
            items.append(f"{key}: {_display_value(value[key])}")
        return "{" + ", ".join(items) + "}"
    return str(value)


def _is_fx_node(value: object) -> bool:
    return hasattr(value, "op") and hasattr(value, "target") and hasattr(value, "name")


def _is_tensor_like(value: object) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _tensor_meta_lines(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        lines = [
            f"dtype={value.dtype}",
            f"shape={tuple(value.shape)}",
        ]
        if hasattr(value, "requires_grad"):
            lines.append(f"requires_grad={value.requires_grad}")
        if hasattr(value, "stride"):
            lines.append(f"stride={tuple(value.stride)}")
        return tuple(lines)
    if isinstance(value, (list, tuple)):
        lines: list[str] = []
        for item in value:
            lines.extend(_tensor_meta_lines(item))
        return tuple(lines)
    if isinstance(value, dict):
        lines = []
        for key in sorted(value):
            lines.extend(_tensor_meta_lines(value[key]))
        return tuple(lines)
    return ()


def _attrs(values: dict[str, str]) -> str:
    parts = []
    for key, value in values.items():
        rendered = _dot_label_string(value) if key == "label" else _dot_string(value)
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)


def _record_label(fields: list[str]) -> str:
    return "{" + "|".join(_record_escape(field) for field in fields) + "}"


def _record_escape(value: str) -> str:
    return (
        value.replace("{", r"\{")
        .replace("}", r"\}")
        .replace("|", r"\|")
        .replace("<", r"\<")
        .replace(">", r"\>")
    )


def _dot_id(value: str) -> str:
    if value.replace("_", "").isalnum() and not value[:1].isdigit():
        return value
    return _dot_string(value)


def _dot_string(value: object) -> str:
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace('"', '\\"')
    text = text.replace("\n", "\\n")
    return f'"{text}"'


def _dot_label_string(value: object) -> str:
    text = str(value)
    text = text.replace('"', '\\"')
    text = text.replace("\n", "\\n")
    return f'"{text}"'


def _shorten(value: str, max_chars: int) -> str:
    if max_chars <= 0 or len(value) <= max_chars:
        return value
    return value[: max(0, max_chars - 1)] + "..."
