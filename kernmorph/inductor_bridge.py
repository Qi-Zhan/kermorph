from __future__ import annotations

import operator
import os
import ast as py_ast
import tempfile
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import torch
import torch._inductor.graph as inductor_graph
import torch._inductor.scheduler as inductor_scheduler


class InductorBridgeError(RuntimeError):
    pass


@dataclass(frozen=True)
class InductorExpr:
    """Small serializable expression tree extracted from Inductor LoopBody FX."""

    op: str
    args: tuple[Any, ...] = ()

    def to_dict(self) -> Any:
        return {
            "op": self.op,
            "args": [_expr_to_dict(arg) for arg in self.args],
        }


@dataclass(frozen=True)
class InductorInputBuffer:
    """One Inductor input buffer and its delta graph argument index."""

    buffer_name: str
    graph_arg_index: int
    shape: tuple[str, ...] = ()
    dtype: str | None = None

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "buffer": self.buffer_name,
            "graph_arg_index": self.graph_arg_index,
        }
        if self.shape:
            result["shape"] = list(self.shape)
        if self.dtype is not None:
            result["dtype"] = self.dtype
        return result


@dataclass(frozen=True)
class InductorLoopBody:
    """Object-level lowering of an isolated delta region by Inductor."""

    # Loop symbols and their extents, as reported by Inductor.
    var_ranges: dict[str, str]
    # Inductor index placeholders mapped to scalar index expressions.
    index_defs: dict[str, str]
    # Buffer written by the captured store; usually the delta subgraph output.
    store_buffer: str
    store_index: Any
    # Scalar/tensor expression that will become the patch grammar.
    store_value: Any
    # Store operation kind captured from Inductor. Pointwise loops use "store";
    # reductions use "store_reduction".
    store_kind: str = "store"
    kernel_name: str | None = None
    input_buffers: tuple[InductorInputBuffer, ...] = ()

    def summary(self) -> dict:
        return {
            "var_ranges": dict(self.var_ranges),
            "index_defs": dict(self.index_defs),
            "store_buffer": self.store_buffer,
            "store_index": _expr_to_dict(self.store_index),
            "store_value": _expr_to_dict(self.store_value),
            "store_kind": self.store_kind,
            "kernel_name": self.kernel_name,
            "input_buffers": [input_buffer.summary() for input_buffer in self.input_buffers],
        }


@dataclass(frozen=True)
class InductorProgram:
    """Multi-stage Inductor lowering for reductions and final pointwise stores."""

    stages: tuple[InductorLoopBody, ...]

    def summary(self) -> dict[str, Any]:
        return {
            "stages": [stage.summary() for stage in self.stages],
        }

    @property
    def pointwise_stages(self) -> tuple[InductorLoopBody, ...]:
        return tuple(stage for stage in self.stages if stage.store_kind == "store")

    @property
    def reduction_stages(self) -> tuple[InductorLoopBody, ...]:
        return tuple(stage for stage in self.stages if stage.store_kind == "store_reduction")


def compile_fx_with_inductor_loop_body(
    graph_module: torch.fx.GraphModule,
    example_inputs: tuple[torch.Tensor, ...],
) -> InductorLoopBody:
    """Compile a delta graph and capture Inductor's object-level LoopBody.

    This intentionally does not parse generated source. It intercepts
    SchedulerNode construction and walks the captured LoopBody FX graph.
    """
    program = compile_fx_with_inductor_program(graph_module, example_inputs)
    return _select_single_loop_body(program.stages)


def compile_fx_with_inductor_program(
    graph_module: torch.fx.GraphModule,
    example_inputs: tuple[torch.Tensor, ...],
) -> InductorProgram:
    """Compile a delta graph and capture all Inductor LoopBody stages."""
    if not torch.cuda.is_available():
        raise InductorBridgeError("CUDA is required for Inductor LoopBody lowering")

    captured_nodes: list[Any] = []
    captured_input_buffers: list[InductorInputBuffer] = []
    seen_input_buffers: set[str] = set()
    original_init = inductor_scheduler.SchedulerNode.__init__
    original_placeholder = inductor_graph.GraphLowering.placeholder

    def hooked_init(self, *args, **kwargs):  # noqa: ANN001 - mirrors private API.
        original_init(self, *args, **kwargs)
        captured_nodes.append(self)

    def hooked_placeholder(self, target, args, kwargs):  # noqa: ANN001 - mirrors private API.
        result = original_placeholder(self, target, args, kwargs)
        qualified = self.qualify_name(target)
        original_input = getattr(self, "graph_inputs_original", {}).get(qualified)
        buffer_name = getattr(original_input, "name", None)
        if buffer_name is not None and buffer_name not in seen_input_buffers:
            seen_input_buffers.add(buffer_name)
            shape, dtype = _input_buffer_signature(original_input)
            captured_input_buffers.append(
                InductorInputBuffer(
                    buffer_name=str(buffer_name),
                    graph_arg_index=len(captured_input_buffers),
                    shape=shape,
                    dtype=dtype,
                )
            )
        return result

    with tempfile.TemporaryDirectory(prefix="kernmorph-inductor-cache-") as cache_dir:
        old_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
        try:
            with (
                patch.object(inductor_scheduler.SchedulerNode, "__init__", hooked_init),
                patch.object(inductor_graph.GraphLowering, "placeholder", hooked_placeholder),
            ):
                try:
                    compiled = torch.compile(graph_module, backend="inductor", fullgraph=True)
                    with torch.no_grad():
                        result = compiled(*example_inputs)
                        _force_result(result)
                    torch.cuda.synchronize()
                except Exception as exc:  # noqa: BLE001 - object capture may already be complete.
                    if not captured_nodes:
                        raise InductorBridgeError(f"Inductor failed before producing SchedulerNode: {exc}") from exc
        finally:
            if old_cache is None:
                os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            else:
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = old_cache

    loop_bodies = tuple(
        _loop_body_from_scheduler_node(node, tuple(captured_input_buffers))
        for node in captured_nodes
        if getattr(node, "_body", None) is not None
    )
    if not loop_bodies:
        raise InductorBridgeError("Inductor did not produce a LoopBody")
    return InductorProgram(stages=loop_bodies)


def _select_single_loop_body(loop_bodies: tuple[InductorLoopBody, ...]) -> InductorLoopBody:
    pointwise = tuple(stage for stage in loop_bodies if stage.store_kind == "store")
    if not pointwise:
        raise InductorBridgeError("Inductor did not produce a pointwise LoopBody")
    if len(loop_bodies) != 1 or len(pointwise) != 1:
        raise InductorBridgeError(
            f"Inductor produced {len(loop_bodies)} LoopBodies; final output selection is not implemented"
        )
    return pointwise[0]


def loop_body_from_inductor_object(
    loop_body: Any,
    kernel_name: str | None = None,
    input_buffers: tuple[InductorInputBuffer, ...] = (),
) -> InductorLoopBody:
    index_defs = {name: str(expr) for name, expr in loop_body.indexing_exprs.items()}
    var_ranges = {str(symbol): str(size) for symbol, size in loop_body.var_ranges.items()}
    env: dict[torch.fx.Node, Any] = {}
    indirect_defs: dict[str, Any] = {}

    for node in loop_body.root_block.graph.nodes:
        if node.op == "placeholder":
            env[node] = str(node.target)
            continue
        if node.op == "call_module" and node.target == "get_index":
            index_name = str(node.args[0])
            env[node] = _index_expr(index_defs.get(index_name, index_name), indirect_defs)
            continue
        if node.op == "call_module" and str(node.target).startswith("set_indirect"):
            if len(node.args) != 1:
                raise InductorBridgeError(f"unexpected Inductor indirect binding args: {node.target}")
            indirect_defs[str(node.target).removeprefix("set_")] = _resolve_arg(node.args[0], env)
            env[node] = indirect_defs[str(node.target).removeprefix("set_")]
            continue
        if node.op == "call_method":
            env[node] = _expr_from_call_method(node, env)
            continue
        if node.op == "call_function":
            env[node] = _expr_from_call_function(node, env)
            continue
        if node.op == "output":
            continue
        raise InductorBridgeError(f"unsupported Inductor LoopBody FX node: {node.op}:{node.target}")

    store_expr = next(
        (
            value
            for value in env.values()
            if isinstance(value, InductorExpr) and value.op in {"store", "store_reduction"}
        ),
        None,
    )
    if store_expr is None:
        raise InductorBridgeError("captured LoopBody does not contain ops.store or ops.store_reduction")

    return InductorLoopBody(
        var_ranges=var_ranges,
        index_defs=index_defs,
        store_buffer=str(store_expr.args[0]),
        store_index=store_expr.args[1],
        store_value=store_expr.args[2],
        store_kind=store_expr.op,
        kernel_name=kernel_name,
        input_buffers=input_buffers,
    )


def _loop_body_from_scheduler_node(
    node: Any,
    input_buffers: tuple[InductorInputBuffer, ...],
) -> InductorLoopBody:
    name = node.get_name() if hasattr(node, "get_name") else None
    return loop_body_from_inductor_object(node._body, kernel_name=name, input_buffers=input_buffers)


def _input_buffer_signature(input_buffer: Any) -> tuple[tuple[str, ...], str | None]:
    layout = getattr(input_buffer, "layout", None)
    if layout is None:
        return (), None
    size = getattr(layout, "size", None)
    dtype = getattr(layout, "dtype", None)
    shape = tuple(str(dim) for dim in size) if size is not None else ()
    return shape, str(dtype) if dtype is not None else None


def _expr_from_call_method(node: torch.fx.Node, env: dict[torch.fx.Node, Any]) -> Any:
    method = str(node.target)
    args = [_resolve_arg(arg, env) for arg in node.args]
    if not args or args[0] != "ops":
        raise InductorBridgeError(f"unexpected non-ops call_method in LoopBody: {node.target}")
    args = args[1:]

    if method == "index_expr":
        return args[0]
    if method == "constant":
        return InductorExpr("constant", (args[0],))
    if method == "load":
        return InductorExpr("load", (str(args[0]), args[1]))
    if method == "reduction":
        return InductorExpr("reduction", tuple(args))
    if method == "store":
        return InductorExpr("store", (str(args[0]), args[1], args[2]))
    if method == "store_reduction":
        return InductorExpr("store_reduction", (str(args[0]), args[1], args[2]))
    return InductorExpr(method, tuple(args))


def _expr_from_call_function(node: torch.fx.Node, env: dict[torch.fx.Node, Any]) -> Any:
    if node.target is operator.getitem:
        base = _resolve_arg(node.args[0], env)
        index = _resolve_arg(node.args[1], env)
        if isinstance(base, (tuple, list)) and isinstance(index, int):
            return base[index]
        return InductorExpr("getitem", (base, index))

    target_to_op = {
        operator.le: "le",
        operator.lt: "lt",
        operator.ge: "ge",
        operator.gt: "gt",
        operator.eq: "eq",
        operator.add: "add",
        operator.sub: "sub",
        operator.mul: "mul",
        operator.truediv: "truediv",
        operator.and_: "logical_and",
        operator.or_: "logical_or",
        operator.invert: "logical_not",
    }
    op = target_to_op.get(node.target)
    if op is None:
        raise InductorBridgeError(f"unsupported Inductor LoopBody call_function: {node.target}")
    return InductorExpr(op, tuple(_resolve_arg(arg, env) for arg in node.args))


def _index_expr(source: str, indirect_defs: dict[str, Any]) -> Any:
    if not indirect_defs or not any(name in source for name in indirect_defs):
        return InductorExpr("index", (source,))
    try:
        parsed = py_ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise InductorBridgeError(f"unsupported Inductor index expression syntax: {source!r}") from exc
    return _index_ast_expr(parsed, indirect_defs)


def _index_ast_expr(node: py_ast.AST, indirect_defs: dict[str, Any]) -> Any:
    if isinstance(node, py_ast.Name):
        if node.id in indirect_defs:
            return indirect_defs[node.id]
        return InductorExpr("index", (node.id,))
    if isinstance(node, py_ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, py_ast.UnaryOp) and isinstance(node.op, py_ast.USub):
        operand = _index_ast_expr(node.operand, indirect_defs)
        if isinstance(operand, (int, float)):
            return -operand
        return InductorExpr("neg", (operand,))
    if isinstance(node, py_ast.BinOp):
        op = _index_binary_op(node.op)
        return InductorExpr(
            op,
            (
                _index_ast_expr(node.left, indirect_defs),
                _index_ast_expr(node.right, indirect_defs),
            ),
        )
    raise InductorBridgeError(f"unsupported Inductor index expression node: {py_ast.dump(node)}")


def _index_binary_op(op: py_ast.operator) -> str:
    mapping: dict[type[py_ast.operator], str] = {
        py_ast.Add: "add",
        py_ast.Sub: "sub",
        py_ast.Mult: "mul",
        py_ast.FloorDiv: "floordiv",
        py_ast.Mod: "mod",
    }
    result = mapping.get(type(op))
    if result is None:
        raise InductorBridgeError(f"unsupported Inductor index binary op: {type(op).__name__}")
    return result


def _resolve_arg(value: Any, env: dict[torch.fx.Node, Any]) -> Any:
    if isinstance(value, torch.fx.Node):
        return env[value]
    return value


def _force_result(result: Any) -> None:
    if torch.is_tensor(result):
        result.sum().item()
        return
    if isinstance(result, (tuple, list)):
        for item in result:
            _force_result(item)


def _expr_to_dict(value: Any) -> Any:
    if isinstance(value, InductorExpr):
        return value.to_dict()
    return value
