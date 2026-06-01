from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from kernmorph.delta_region import build_delta_subgraph, find_replacement_regions
from kernmorph.fx_export import export_task_graphs
from kernmorph.fx_values import FxValueCapture
from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs
from kernmorph.inductor_bridge import (
    InductorBridgeError,
    InductorExpr,
    InductorLoopBody,
    compile_fx_with_inductor_loop_body,
)
from kernmorph.pipeline_inputs import make_pipeline_example_inputs


@dataclass(frozen=True)
class CandidateSynthesis:
    status: str
    candidate_source: str | None = None
    reason: str | None = None
    patch: str | None = None
    region: dict | None = None
    inductor_loop: dict | None = None

    def summary(self) -> dict:
        result: dict[str, Any] = {"status": self.status}
        if self.reason:
            result["reason"] = self.reason
        if self.patch:
            result["patch"] = self.patch
        if self.region:
            result["region"] = self.region
        if self.inductor_loop:
            result["inductor_loop"] = self.inductor_loop
        return result


def synthesize_candidate_for_task(
    task_dir: Path,
    *,
    function_name: str = "generated_kernel",
    overlay: OverlayGraph | None = None,
    graph_values: FxValueCapture | None = None,
) -> CandidateSynthesis:
    task_dir = Path(task_dir).resolve()
    source_path = task_dir / "source.py"
    if not source_path.is_file():
        return CandidateSynthesis(status="unavailable", reason=f"missing source.py: {source_path}")

    try:
        example_inputs = make_pipeline_example_inputs(task_dir)
        graphs = export_task_graphs(task_dir, example_inputs=example_inputs)
        overlay = overlay or diff_fx_graphs(graphs.source_graph_module, graphs.target_graph_module)
        regions = find_replacement_regions(overlay)
        region = _select_score_replacement_region(overlay, regions)
        if region is None:
            return CandidateSynthesis(status="unavailable", reason="no single-output score replacement region found")

        subgraph = build_delta_subgraph(graphs.target_graph_module, region, compile_device="cuda")
        anchor_shape = _target_anchor_shape(overlay, region)
        anchor_dtype = _target_anchor_dtype(overlay, region)
        example = torch.randn(anchor_shape, device="cuda", dtype=anchor_dtype)
        loop_body = compile_fx_with_inductor_loop_body(subgraph.graph_module, (example,))
        inline_patch = retarget_score_tile_patch(loop_body, target_variable="qk")
        candidate = patch_attention_source(source_path.read_text(encoding="utf-8"), inline_patch, function_name)
        return CandidateSynthesis(
            status="available",
            candidate_source=candidate,
            patch=inline_patch,
            region=region.summary(),
            inductor_loop=loop_body.summary(),
        )
    except (InductorBridgeError, RuntimeError, ValueError, SyntaxError) as exc:
        return CandidateSynthesis(status="unavailable", reason=str(exc))


def retarget_score_tile_patch(loop_body: InductorLoopBody, *, target_variable: str) -> str:
    expr = _simplify_where(loop_body.store_value)
    value = _emit_triton_expr(expr, target_variable=target_variable)
    return f"{target_variable} = {value}"


def patch_attention_source(source: str, inline_patch: str, function_name: str) -> str:
    tree = ast.parse(source)
    insert_after_line = _find_qk_dot_line(tree)
    lines = source.splitlines()
    indent = _line_indent(lines[insert_after_line - 1])
    lines.insert(insert_after_line, f"{indent}{inline_patch}")
    patched = "\n".join(lines) + "\n"
    return patched + _render_generated_kernel_wrapper(function_name)


def _select_score_replacement_region(overlay: OverlayGraph, regions):
    for region in regions:
        output = overlay.target.nodes[region.target_output]
        anchor = overlay.target.nodes[region.target_anchor]
        consumer = overlay.target.nodes[region.target_consumer]
        if (
            "masked_fill" in output.target_name
            and "aten::mul" in anchor.target_name
            and "softmax" in consumer.target_name
        ):
            return region
    return regions[0] if regions else None


def _target_anchor_shape(overlay: OverlayGraph, region) -> tuple[int, ...]:
    meta = overlay.target.nodes[region.target_anchor].tensor_meta
    if meta is None or not hasattr(meta, "shape"):
        raise ValueError(f"target anchor {region.target_anchor} has no tensor shape metadata")
    return tuple(int(dim) for dim in meta.shape)


def _target_anchor_dtype(overlay: OverlayGraph, region) -> torch.dtype:
    meta = overlay.target.nodes[region.target_anchor].tensor_meta
    dtype = getattr(meta, "dtype", torch.float32)
    return dtype if isinstance(dtype, torch.dtype) else torch.float32


def _simplify_where(expr: Any) -> Any:
    if not (isinstance(expr, InductorExpr) and expr.op == "where" and len(expr.args) == 3):
        return expr
    cond, true_value, false_value = expr.args
    if isinstance(cond, InductorExpr) and cond.op == "logical_not":
        return InductorExpr("where", (cond.args[0], false_value, true_value))
    return expr


def _emit_triton_expr(expr: Any, *, target_variable: str) -> str:
    if isinstance(expr, InductorExpr):
        args = expr.args
        if expr.op == "index":
            return _emit_index_expr(str(args[0]))
        if expr.op == "load":
            return target_variable
        if expr.op == "constant":
            return _emit_constant(args[0])
        if expr.op == "where":
            cond = _emit_triton_expr(args[0], target_variable=target_variable)
            true_value = _emit_triton_expr(args[1], target_variable=target_variable)
            false_value = _emit_triton_expr(args[2], target_variable=target_variable)
            return f"tl.where({cond}, {true_value}, {false_value})"
        if expr.op in {"le", "lt", "ge", "gt", "eq"}:
            op = {"le": "<=", "lt": "<", "ge": ">=", "gt": ">", "eq": "=="}[expr.op]
            return (
                f"{_emit_triton_expr(args[0], target_variable=target_variable)} "
                f"{op} "
                f"{_emit_triton_expr(args[1], target_variable=target_variable)}"
            )
        if expr.op in {"add", "sub", "mul", "truediv", "div"}:
            op = {"add": "+", "sub": "-", "mul": "*", "truediv": "/", "div": "/"}[expr.op]
            return (
                f"({_emit_triton_expr(args[0], target_variable=target_variable)} "
                f"{op} "
                f"{_emit_triton_expr(args[1], target_variable=target_variable)})"
            )
        if expr.op == "logical_not":
            return f"~({_emit_triton_expr(args[0], target_variable=target_variable)})"
        if expr.op in {"logical_and", "bitwise_and", "and_"}:
            return (
                f"({_emit_triton_expr(args[0], target_variable=target_variable)}) "
                f"& ({_emit_triton_expr(args[1], target_variable=target_variable)})"
            )
        if expr.op in {"logical_or", "bitwise_or", "or_"}:
            return (
                f"({_emit_triton_expr(args[0], target_variable=target_variable)}) "
                f"| ({_emit_triton_expr(args[1], target_variable=target_variable)})"
            )
        if expr.op == "sigmoid":
            return f"tl.sigmoid({_emit_triton_expr(args[0], target_variable=target_variable)})"
        if expr.op == "tanh":
            return f"tl.libdevice.tanh({_emit_triton_expr(args[0], target_variable=target_variable)})"
    if isinstance(expr, str):
        return expr
    return _emit_constant(expr)


def _emit_index_expr(expr: str) -> str:
    stripped = expr.strip()
    if stripped == "p0":
        return "offs_m[:, None]"
    if stripped == "p1":
        return "start_n + offs_n[None, :]"
    if stripped.startswith("index"):
        return stripped
    return stripped.replace("p0", "offs_m[:, None]").replace("p1", "start_n + offs_n[None, :]")


def _emit_constant(value: Any) -> str:
    if value == "-inf":
        return '-float("inf")'
    if isinstance(value, float) and value == float("-inf"):
        return '-float("inf")'
    return repr(value)


def _find_qk_dot_line(tree: ast.AST) -> int:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_attn_fwd_inner":
            for child in ast.walk(node):
                if _is_qk_dot_assign(child):
                    return int(child.lineno)
    raise ValueError("could not locate qk = tl.dot(...) in _attn_fwd_inner")


def _is_qk_dot_assign(node: ast.AST) -> bool:
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    target = node.targets[0]
    if not isinstance(target, ast.Name) or target.id != "qk":
        return False
    value = node.value
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "dot"
        and isinstance(value.func.value, ast.Name)
        and value.func.value.id == "tl"
    )


def _line_indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _render_generated_kernel_wrapper(function_name: str) -> str:
    return f'''

def {function_name}(q, k, v, params=None, warp_specialize=True):
    import math

    return attention(q, k, v, 1.0 / math.sqrt(q.shape[-1]), warp_specialize)
'''
