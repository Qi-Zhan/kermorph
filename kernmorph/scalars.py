from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any

import torch

from kernmorph.source_ir import SourceProgram


@dataclass(frozen=True)
class ScalarBinding:
    """A host-owned scalar value that a synthesized Triton helper may need."""

    name: str
    value: int | float | bool
    source_expr: ast.expr
    source: str

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "source": self.source,
            "source_expr": ast.unparse(ast.fix_missing_locations(self.source_expr)),
        }


@dataclass(frozen=True)
class ScalarEnvironment:
    """Concrete witness scalar values with source expressions in the host wrapper."""

    bindings: tuple[ScalarBinding, ...] = ()

    def resolve_constant(self, value: object) -> ScalarBinding | None:
        if not isinstance(value, (int, float, bool)):
            return None
        if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
            return None
        matches = [binding for binding in self.bindings if _same_scalar(binding.value, value)]
        if not matches:
            return None
        params = [binding for binding in matches if _is_task_parameter_binding(binding)]
        if len(params) == 1:
            return params[0]
        derived = [binding for binding in matches if binding.source.startswith("derived.")]
        if len(derived) == 1:
            return derived[0]
        named_shapes = [binding for binding in matches if _is_named_shape_binding(binding)]
        if len(named_shapes) == 1:
            return named_shapes[0]
        if len(matches) == 1:
            return matches[0]
        return None

    def binding(self, name: str) -> ScalarBinding | None:
        return next((binding for binding in self.bindings if binding.name == name), None)

    def summary(self) -> dict[str, Any]:
        return {"bindings": [binding.summary() for binding in self.bindings]}


def build_scalar_environment(source_program: SourceProgram, example_inputs: tuple[Any, ...]) -> ScalarEnvironment:
    entrypoint = source_program.functions.get("run_kernmorph_source")
    if entrypoint is None:
        return ScalarEnvironment()
    arg_names = [arg.arg for arg in entrypoint.node.args.args]
    bindings: list[ScalarBinding] = []
    for arg_name, value in zip(arg_names, example_inputs, strict=False):
        if torch.is_tensor(value):
            _extend_tensor_shape_bindings(bindings, arg_name, value)
        elif isinstance(value, dict):
            _extend_param_bindings(bindings, arg_name, value, ())
    _extend_derived_bindings(bindings)
    return ScalarEnvironment(tuple(_dedupe_bindings(bindings)))


def _extend_tensor_shape_bindings(bindings: list[ScalarBinding], arg_name: str, tensor) -> None:
    axis_names = {
        "q": ("batch", "q_heads", "seq_len", "head_dim"),
        "k": ("batch", "kv_heads", "seq_len", "head_dim"),
        "v": ("batch", "kv_heads", "seq_len", "head_dim"),
    }.get(arg_name)
    for dim, value in enumerate(tuple(int(size) for size in tensor.shape)):
        source_expr = ast.Call(
            func=ast.Name(id="int", ctx=ast.Load()),
            args=[_shape_index_expr(arg_name, dim)],
            keywords=[],
        )
        bindings.append(
            ScalarBinding(
                name=f"__km_scalar_{arg_name}_dim_{dim}",
                value=value,
                source_expr=source_expr,
                source=f"shape.{arg_name}.{dim}",
            )
        )
        if axis_names is not None and dim < len(axis_names):
            bindings.append(
                ScalarBinding(
                    name=f"__km_scalar_{axis_names[dim]}",
                    value=value,
                    source_expr=source_expr,
                    source=f"shape.{axis_names[dim]}",
                )
            )


def _extend_param_bindings(bindings: list[ScalarBinding], root_name: str, value: dict, path: tuple[str, ...]) -> None:
    for key, item in value.items():
        next_path = (*path, str(key))
        if isinstance(item, dict):
            _extend_param_bindings(bindings, root_name, item, next_path)
        elif isinstance(item, (int, float, bool)) and not isinstance(item, bool):
            bindings.append(
                ScalarBinding(
                    name="__km_scalar_" + "_".join((root_name, *next_path)),
                    value=item,
                    source_expr=_dict_path_expr(root_name, next_path),
                    source="params." + ".".join(next_path),
                )
            )


def _extend_derived_bindings(bindings: list[ScalarBinding]) -> None:
    seq_len = next((binding for binding in bindings if binding.source == "shape.seq_len"), None)
    if seq_len is None or not isinstance(seq_len.value, int) or seq_len.value == 0:
        return
    bindings.append(
        ScalarBinding(
            name="__km_scalar_inv_seq_len",
            value=1.0 / float(seq_len.value),
            source_expr=ast.BinOp(
                left=ast.Constant(value=1.0),
                op=ast.Div(),
                right=ast.Call(
                    func=ast.Name(id="float", ctx=ast.Load()),
                    args=[copy_ast_expr(seq_len.source_expr)],
                    keywords=[],
                ),
            ),
            source="derived.inv_seq_len",
        )
    )


def _dedupe_bindings(bindings: list[ScalarBinding]) -> list[ScalarBinding]:
    result: list[ScalarBinding] = []
    seen: set[str] = set()
    for binding in bindings:
        if binding.name in seen:
            continue
        result.append(binding)
        seen.add(binding.name)
    return result


def _shape_index_expr(arg_name: str, dim: int) -> ast.expr:
    return ast.Subscript(
        value=ast.Attribute(value=ast.Name(id=arg_name, ctx=ast.Load()), attr="shape", ctx=ast.Load()),
        slice=ast.Constant(value=dim),
        ctx=ast.Load(),
    )


def _dict_path_expr(root_name: str, path: tuple[str, ...]) -> ast.expr:
    expr: ast.expr = ast.Name(id=root_name, ctx=ast.Load())
    for key in path:
        expr = ast.Subscript(value=expr, slice=ast.Constant(value=key), ctx=ast.Load())
    return expr


def copy_ast_expr(expr: ast.expr) -> ast.expr:
    return ast.fix_missing_locations(ast.parse(ast.unparse(ast.fix_missing_locations(expr)), mode="eval").body)


def _same_scalar(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1.0e-12)
    return False


def _is_task_parameter_binding(binding: ScalarBinding) -> bool:
    if not binding.source.startswith("params."):
        return False
    if binding.source in {"params.batch", "params.seq_len"}:
        return False
    if binding.source.startswith("params.model."):
        return False
    return True


def _is_named_shape_binding(binding: ScalarBinding) -> bool:
    parts = binding.source.split(".")
    return len(parts) == 2 and parts[0] == "shape"
