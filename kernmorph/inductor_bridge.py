from __future__ import annotations

import os
import operator
import tempfile
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import torch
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
class InductorLoopBody:
    """Object-level lowering of an isolated delta region by Inductor."""

    # Loop symbols and their extents, as reported by Inductor.
    var_ranges: dict[str, str]
    # Inductor index placeholders mapped to scalar index expressions.
    index_defs: dict[str, str]
    # Buffer written by the captured store; usually the delta subgraph output.
    store_buffer: str
    store_index: Any
    # Triton-like scalar/tensor expression that will become the patch grammar.
    store_value: Any
    kernel_name: str | None = None

    def summary(self) -> dict:
        return {
            "var_ranges": dict(self.var_ranges),
            "index_defs": dict(self.index_defs),
            "store_buffer": self.store_buffer,
            "store_index": _expr_to_dict(self.store_index),
            "store_value": _expr_to_dict(self.store_value),
            "kernel_name": self.kernel_name,
        }


def compile_fx_with_inductor_loop_body(
    graph_module: torch.fx.GraphModule,
    example_inputs: tuple[torch.Tensor, ...],
) -> InductorLoopBody:
    """Compile a delta graph and capture Inductor's object-level LoopBody.

    This intentionally does not parse Inductor debug text. It intercepts
    SchedulerNode construction and walks the captured LoopBody FX graph.
    """
    if not torch.cuda.is_available():
        raise InductorBridgeError("CUDA is required for Inductor Triton codegen")

    captured_nodes: list[Any] = []
    original_init = inductor_scheduler.SchedulerNode.__init__

    def hooked_init(self, *args, **kwargs):  # noqa: ANN001 - mirrors private API.
        original_init(self, *args, **kwargs)
        captured_nodes.append(self)

    with tempfile.TemporaryDirectory(prefix="kernmorph-inductor-cache-") as cache_dir:
        old_cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
        try:
            with patch.object(inductor_scheduler.SchedulerNode, "__init__", hooked_init):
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

    loop_bodies = [
        _loop_body_from_scheduler_node(node)
        for node in captured_nodes
        if getattr(node, "_body", None) is not None
    ]
    if not loop_bodies:
        raise InductorBridgeError("Inductor did not produce a pointwise LoopBody")
    return loop_bodies[0]


def loop_body_from_inductor_object(loop_body: Any, kernel_name: str | None = None) -> InductorLoopBody:
    index_defs = {name: str(expr) for name, expr in loop_body.indexing_exprs.items()}
    var_ranges = {str(symbol): str(size) for symbol, size in loop_body.var_ranges.items()}
    env: dict[torch.fx.Node, Any] = {}

    for node in loop_body.root_block.graph.nodes:
        if node.op == "placeholder":
            env[node] = str(node.target)
            continue
        if node.op == "call_module" and node.target == "get_index":
            index_name = str(node.args[0])
            env[node] = InductorExpr("index", (index_defs.get(index_name, index_name),))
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
            if isinstance(value, InductorExpr) and value.op == "store"
        ),
        None,
    )
    if store_expr is None:
        raise InductorBridgeError("captured LoopBody does not contain ops.store")

    return InductorLoopBody(
        var_ranges=var_ranges,
        index_defs=index_defs,
        store_buffer=str(store_expr.args[0]),
        store_index=store_expr.args[1],
        store_value=store_expr.args[2],
        kernel_name=kernel_name,
    )


def _loop_body_from_scheduler_node(node: Any) -> InductorLoopBody:
    name = node.get_name() if hasattr(node, "get_name") else None
    return loop_body_from_inductor_object(node._body, kernel_name=name)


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
    if method == "store":
        return InductorExpr("store", (str(args[0]), args[1], args[2]))
    return InductorExpr(method, tuple(args))


def _expr_from_call_function(node: torch.fx.Node, env: dict[torch.fx.Node, Any]) -> Any:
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
