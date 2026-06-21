from __future__ import annotations

import ast as py_ast
from dataclasses import dataclass
from typing import Any

from kernmorph.inductor_bridge import InductorExpr, InductorLoopBody
from kernmorph.scalars import ScalarEnvironment


class UnsupportedDeltaSemanticsError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeltaExpr:
    """Target delta expression compiled from Inductor LoopBody."""

    op: str
    args: tuple[Any, ...] = ()

    def summary(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "args": [_summary_value(arg) for arg in self.args],
        }


@dataclass(frozen=True)
class DeltaComputation:
    """A compiled LoopBody store: output[index] = value."""

    store_buffer: str
    store_index: DeltaExpr | Any
    value: DeltaExpr | Any

    def summary(self) -> dict[str, Any]:
        return {
            "store_buffer": self.store_buffer,
            "store_index": _summary_value(self.store_index),
            "value": _summary_value(self.value),
        }


def compile_loop_body_delta(loop_body: InductorLoopBody, scalar_env: ScalarEnvironment | None = None) -> DeltaComputation:
    """Compile an Inductor LoopBody store expression into generic delta IR."""
    if loop_body.store_kind != "store":
        raise UnsupportedDeltaSemanticsError(
            f"unsupported Inductor LoopBody store kind for scalar delta: {loop_body.store_kind}"
        )
    return DeltaComputation(
        store_buffer=loop_body.store_buffer,
        store_index=_compile_value(loop_body.store_index, scalar_env),
        value=_compile_value(loop_body.store_value, scalar_env),
    )


def _compile_value(value: Any, scalar_env: ScalarEnvironment | None = None) -> DeltaExpr | Any:
    if not isinstance(value, InductorExpr):
        return value

    if value.op == "index":
        if len(value.args) != 1:
            raise UnsupportedDeltaSemanticsError(f"index expects 1 arg, got {len(value.args)}")
        return _compile_index_expr(str(value.args[0]), scalar_env)

    if value.op == "constant":
        if len(value.args) != 1:
            raise UnsupportedDeltaSemanticsError(f"constant expects 1 arg, got {len(value.args)}")
        if scalar_env is not None:
            binding = scalar_env.resolve_constant(value.args[0])
            if binding is not None:
                return DeltaExpr("scalar", (binding.name,))
        return value.args[0]

    if value.op == "load":
        if len(value.args) != 2:
            raise UnsupportedDeltaSemanticsError(f"load expects 2 args, got {len(value.args)}")
        return DeltaExpr("load", (str(value.args[0]), _compile_value(value.args[1], scalar_env)))

    supported_arities = {
        "where": 3,
        "logical_not": 1,
        "to_dtype": 2,
        "tanh": 1,
        "sigmoid": 1,
        "exp": 1,
        "erf": 1,
        "relu": 1,
        "le": 2,
        "lt": 2,
        "ge": 2,
        "gt": 2,
        "eq": 2,
        "add": 2,
        "sub": 2,
        "mul": 2,
        "truediv": 2,
        "maximum": 2,
        "minimum": 2,
        "logical_and": 2,
        "logical_or": 2,
        "bitwise_and": 2,
        "bitwise_or": 2,
    }
    arity = supported_arities.get(value.op)
    if arity is None:
        raise UnsupportedDeltaSemanticsError(f"unsupported Inductor delta op: {value.op}")
    if len(value.args) != arity:
        raise UnsupportedDeltaSemanticsError(f"{value.op} expects {arity} args, got {len(value.args)}")
    return DeltaExpr(value.op, tuple(_compile_value(arg, scalar_env) for arg in value.args))


def _compile_index_expr(source: str, scalar_env: ScalarEnvironment | None = None) -> DeltaExpr | Any:
    try:
        parsed = py_ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise UnsupportedDeltaSemanticsError(f"unsupported Inductor index expression syntax: {source!r}") from exc
    return _compile_index_ast(parsed, scalar_env)


def _compile_index_ast(node: py_ast.AST, scalar_env: ScalarEnvironment | None = None) -> DeltaExpr | Any:
    if isinstance(node, py_ast.Name):
        return DeltaExpr("index", (node.id,))
    if isinstance(node, py_ast.Constant) and isinstance(node.value, (int, float)):
        if scalar_env is not None:
            binding = scalar_env.resolve_constant(node.value)
            if binding is not None:
                return DeltaExpr("scalar", (binding.name,))
        return node.value
    if isinstance(node, py_ast.UnaryOp) and isinstance(node.op, py_ast.USub):
        operand = _compile_index_ast(node.operand, scalar_env)
        if isinstance(operand, (int, float)):
            return -operand
        return DeltaExpr("neg", (operand,))
    if isinstance(node, py_ast.BinOp):
        op = _index_binary_op(node.op)
        return DeltaExpr(op, (_compile_index_ast(node.left, scalar_env), _compile_index_ast(node.right, scalar_env)))
    raise UnsupportedDeltaSemanticsError(f"unsupported Inductor index expression node: {py_ast.dump(node)}")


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
        raise UnsupportedDeltaSemanticsError(f"unsupported Inductor index binary op: {type(op).__name__}")
    return result


def _summary_value(value: Any) -> Any:
    if isinstance(value, DeltaExpr):
        return value.summary()
    return value
