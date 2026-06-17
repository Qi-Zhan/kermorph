from __future__ import annotations

import ast as py_ast
import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product

from kernmorph.source_ir import (
    KernelArgument,
    SourceNodeId,
    SourceProgram,
    SourceValueSlot,
    get_source_expr_id,
    get_source_node_id,
)


@dataclass(frozen=True)
class SourceArgumentValue:
    """One caller-side value version available for a callee parameter."""

    parameter_name: str
    local_name: str
    caller_expr: py_ast.expr


class SourceValueGraph:
    """SSA-ish source value graph used to enumerate expression-level slots."""

    def __init__(self, source_program: SourceProgram) -> None:
        self.source_program = source_program
        self._argument_values: dict[str, dict[str, tuple[SourceArgumentValue, ...]]] = {}

    def replacement_input_slots(
        self,
        block: list[py_ast.stmt],
        producer_index: int,
        boundary_index: int,
        input_slot: SourceValueSlot,
    ) -> Iterable[SourceValueSlot]:
        source_info = self.source_program.source_map.get(input_slot.producer_node_id)
        if source_info is None:
            yield input_slot
            return

        argument_values = self.argument_values_for_function(source_info.function_name)
        in_scope = set(_in_scope_names(self.source_program, input_slot.producer_node_id))
        in_scope.add(input_slot.value_name)
        seen: set[tuple[SourceNodeId | None, str, tuple[tuple[str, str], ...]]] = set()

        def make_slot(
            expr: py_ast.expr,
            slot_node_id: SourceNodeId | None,
            kernel_arguments: tuple[KernelArgument, ...] = (),
        ) -> SourceValueSlot | None:
            key = (
                py_ast.dump(expr, include_attributes=False),
                tuple(
                    (argument.arg_name, py_ast.dump(argument.source_expr, include_attributes=False))
                    for argument in kernel_arguments
                ),
            )
            if key in seen:
                return None
            seen.add(key)
            return SourceValueSlot(
                producer_node_id=input_slot.producer_node_id,
                consumer_node_id=input_slot.consumer_node_id,
                value_name=input_slot.value_name,
                slot_node_id=slot_node_id,
                value_expr=copy.deepcopy(expr),
                kernel_arguments=kernel_arguments,
            )

        for expr in self._replacement_input_expressions(
            block,
            producer_index,
            boundary_index,
            input_slot.value_name,
            in_scope,
        ):
            slot_node_id = get_source_expr_id(expr) or get_source_node_id(expr)
            slot = make_slot(expr, slot_node_id)
            if slot is not None:
                yield slot
            for alias_expr, kernel_arguments in self._alias_expression_slots(
                expr,
                argument_values,
                source_info.function_name,
            ):
                slot = make_slot(alias_expr, slot_node_id, kernel_arguments)
                if slot is not None:
                    yield slot

        fallback = make_slot(
            input_slot.value_expr or py_ast.Name(id=input_slot.value_name, ctx=py_ast.Load()),
            input_slot.slot_node_id,
            input_slot.kernel_arguments,
        )
        if fallback is not None:
            yield fallback

    def expression_slots_for_function(
        self,
        function_name: str,
    ) -> Iterable[SourceValueSlot]:
        function = self.source_program.functions.get(function_name)
        if function is None:
            return

        argument_values = self.argument_values_for_function(function_name)
        seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        for stmt in _statements_in_execution_order(function.node.body):
            stmt_id = get_source_node_id(stmt)
            if stmt_id is None:
                continue
            available_names = set(_in_scope_names(self.source_program, stmt_id))
            for expr in _replaceable_exprs_in_statement(stmt):
                slot_node_id = get_source_expr_id(expr) or get_source_node_id(expr)
                if slot_node_id is None:
                    continue
                used = _used_names(expr)
                if not used <= available_names:
                    continue
                for slot in self._make_expression_slots(
                    stmt_id,
                    slot_node_id,
                    expr,
                    argument_values,
                    function_name,
                    seen,
                ):
                    yield slot

    def argument_values_for_function(self, function_name: str) -> dict[str, tuple[SourceArgumentValue, ...]]:
        cached = self._argument_values.get(function_name)
        if cached is not None:
            return cached

        callee = self.source_program.functions.get(function_name)
        if callee is None:
            self._argument_values[function_name] = {}
            return {}

        parameter_names = [arg.arg for arg in callee.node.args.args]
        reserved_names = set(parameter_names)
        values: dict[str, list[SourceArgumentValue]] = {}
        seen: set[tuple[str, str]] = set()

        def add(parameter_name: str, caller_expr: py_ast.expr) -> None:
            if isinstance(caller_expr, py_ast.Name) and caller_expr.id == parameter_name:
                return
            key = (parameter_name, py_ast.dump(caller_expr, include_attributes=False))
            if key in seen:
                return
            seen.add(key)
            local_name = _alias_local_name(parameter_name, caller_expr, reserved_names)
            reserved_names.add(local_name)
            values.setdefault(parameter_name, []).append(
                SourceArgumentValue(
                    parameter_name=parameter_name,
                    local_name=local_name,
                    caller_expr=copy.deepcopy(caller_expr),
                )
            )

        for caller in self.source_program.functions.values():
            _collect_argument_values_from_statements(
                caller.node.body,
                function_name,
                parameter_names,
                add,
            )

        result = {name: tuple(items) for name, items in values.items()}
        self._argument_values[function_name] = result
        return result

    def _replacement_input_expressions(
        self,
        block: list[py_ast.stmt],
        producer_index: int,
        boundary_index: int,
        input_name: str,
        available_names: set[str],
    ) -> Iterable[py_ast.expr]:
        seen: set[str] = set()

        def should_yield(expr: py_ast.expr) -> bool:
            key = py_ast.dump(expr, include_attributes=False)
            if key in seen:
                return False
            if not _is_replacement_input_expr(expr, input_name, available_names):
                return False
            seen.add(key)
            return True

        for stmt in block[producer_index + 1 : boundary_index]:
            for expr in _value_exprs_in_statement(stmt):
                for node in py_ast.walk(expr):
                    if isinstance(node, py_ast.expr) and should_yield(node):
                        yield node

    def _alias_expression_slots(
        self,
        expr: py_ast.expr,
        argument_values: dict[str, tuple[SourceArgumentValue, ...]],
        function_name: str,
    ) -> Iterable[tuple[py_ast.expr, tuple[KernelArgument, ...]]]:
        alias_choices: list[tuple[str, tuple[SourceArgumentValue, ...]]] = [
            (parameter_name, argument_values[parameter_name])
            for parameter_name in sorted(_used_names(expr))
            if argument_values.get(parameter_name)
        ]
        if not alias_choices:
            return

        choice_lists = [(None, *values) for _, values in alias_choices]
        for choices in product(*choice_lists):
            selected = [
                (parameter_name, value)
                for (parameter_name, _), value in zip(alias_choices, choices, strict=True)
                if value is not None
            ]
            if not selected:
                continue
            rewritten = copy.deepcopy(expr)
            kernel_arguments: list[KernelArgument] = []
            for parameter_name, value in selected:
                replacement = py_ast.Name(id=value.local_name, ctx=py_ast.Load())
                rewritten = _replace_name(rewritten, parameter_name, replacement)
                kernel_arguments.append(
                    KernelArgument(
                        kernel_name=function_name,
                        arg_name=value.local_name,
                        source_expr=copy.deepcopy(value.caller_expr),
                    )
                )
            yield rewritten, tuple(kernel_arguments)

    def _make_expression_slots(
        self,
        producer_node_id: SourceNodeId,
        slot_node_id: SourceNodeId,
        expr: py_ast.expr,
        argument_values: dict[str, tuple[SourceArgumentValue, ...]],
        function_name: str,
        seen: set[tuple[SourceNodeId | None, str, tuple[tuple[str, str], ...]]],
    ) -> Iterable[SourceValueSlot]:
        def make_slot(
            value_expr: py_ast.expr,
            kernel_arguments: tuple[KernelArgument, ...] = (),
        ) -> SourceValueSlot | None:
            key = (
                slot_node_id,
                py_ast.dump(value_expr, include_attributes=False),
                tuple(
                    (argument.arg_name, py_ast.dump(argument.source_expr, include_attributes=False))
                    for argument in kernel_arguments
                ),
            )
            if key in seen:
                return None
            seen.add(key)
            return SourceValueSlot(
                producer_node_id=producer_node_id,
                value_name=_unparse_expr(value_expr),
                slot_node_id=slot_node_id,
                value_expr=copy.deepcopy(value_expr),
                kernel_arguments=kernel_arguments,
            )

        slot = make_slot(expr)
        if slot is not None:
            yield slot
        for alias_expr, kernel_arguments in self._alias_expression_slots(
            expr,
            argument_values,
            function_name,
        ):
            slot = make_slot(alias_expr, kernel_arguments)
            if slot is not None:
                yield slot


def build_source_value_graph(source_program: SourceProgram) -> SourceValueGraph:
    return SourceValueGraph(source_program)


def _collect_argument_values_from_statements(
    statements: list[py_ast.stmt],
    function_name: str,
    parameter_names: list[str],
    add: Callable[[str, py_ast.expr], None],
) -> None:
    for index, stmt in enumerate(statements):
        for call in _calls_in_current_statement(stmt):
            if _call_name(call.func) != function_name:
                continue
            for arg_index, actual in enumerate(call.args):
                if arg_index >= len(parameter_names):
                    continue
                for value in _call_actual_value_versions(statements, index, actual):
                    add(parameter_names[arg_index], value)
        for body in _nested_statement_lists(stmt):
            _collect_argument_values_from_statements(body, function_name, parameter_names, add)


def _call_actual_value_versions(
    statements: list[py_ast.stmt],
    before_index: int,
    actual: py_ast.expr,
) -> tuple[py_ast.expr, ...]:
    env: dict[str, py_ast.expr] = {}
    versions_by_name: dict[str, list[py_ast.expr]] = {}
    for stmt in statements[:before_index]:
        if isinstance(stmt, py_ast.Assign):
            for target in stmt.targets:
                for assigned_name in _target_names(target):
                    value = _substitute_names(stmt.value, env)
                    env[assigned_name] = value
                    versions_by_name.setdefault(assigned_name, []).append(copy.deepcopy(value))
        elif isinstance(stmt, py_ast.AnnAssign) and stmt.value is not None:
            for assigned_name in _target_names(stmt.target):
                value = _substitute_names(stmt.value, env)
                env[assigned_name] = value
                versions_by_name.setdefault(assigned_name, []).append(copy.deepcopy(value))
        elif isinstance(stmt, py_ast.AugAssign):
            for assigned_name in _target_names(stmt.target):
                base = copy.deepcopy(env.get(assigned_name, py_ast.Name(id=assigned_name, ctx=py_ast.Load())))
                value = py_ast.BinOp(
                    left=base,
                    op=copy.deepcopy(stmt.op),
                    right=_substitute_names(stmt.value, env),
                )
                env[assigned_name] = value
                versions_by_name.setdefault(assigned_name, []).append(copy.deepcopy(value))

    versions: list[py_ast.expr] = []
    if isinstance(actual, py_ast.Name):
        versions.extend(copy.deepcopy(value) for value in versions_by_name.get(actual.id, ()))
    versions.append(_substitute_names(actual, env))
    return tuple(_unique_exprs(versions))


def _substitute_names(expr: py_ast.expr, env: dict[str, py_ast.expr]) -> py_ast.expr:
    class Rewriter(py_ast.NodeTransformer):
        def visit_Name(self, node: py_ast.Name):
            if node.id not in env:
                return node
            replacement = copy.deepcopy(env[node.id])
            if isinstance(replacement, py_ast.Name):
                replacement.ctx = copy.deepcopy(node.ctx)
            return py_ast.copy_location(replacement, node)

    return Rewriter().visit(copy.deepcopy(expr))


def _unique_exprs(exprs: Iterable[py_ast.expr]) -> Iterable[py_ast.expr]:
    seen: set[str] = set()
    for expr in exprs:
        key = py_ast.dump(expr, include_attributes=False)
        if key in seen:
            continue
        seen.add(key)
        yield expr


def _is_replacement_input_expr(expr: py_ast.expr, input_name: str, available_names: set[str]) -> bool:
    if isinstance(expr, py_ast.Name):
        return False
    used = _used_names(expr)
    if input_name not in used:
        return False
    if not used <= available_names:
        return False
    if _contains_shape_changing_call(expr):
        return False
    return True


def _contains_shape_changing_call(expr: py_ast.expr) -> bool:
    shape_changing_calls = {
        "tl.dot",
        "tl.load",
        "tl.max",
        "tl.min",
        "tl.store",
        "tl.sum",
    }
    for node in py_ast.walk(expr):
        if isinstance(node, py_ast.Call) and _call_name(node.func) in shape_changing_calls:
            return True
    return False


def _value_exprs_in_statement(stmt: py_ast.stmt) -> Iterable[py_ast.expr]:
    if isinstance(stmt, py_ast.Assign):
        yield stmt.value
        return
    if isinstance(stmt, py_ast.AnnAssign):
        if stmt.value is not None:
            yield stmt.value
        return
    if isinstance(stmt, py_ast.AugAssign):
        yield stmt.value
        return
    if isinstance(stmt, py_ast.Return):
        if stmt.value is not None:
            yield stmt.value
        return
    if isinstance(stmt, py_ast.Expr):
        yield stmt.value
        return
    if isinstance(stmt, py_ast.If):
        yield stmt.test
        return
    if isinstance(stmt, py_ast.While):
        yield stmt.test
        return
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        yield stmt.iter
        return


def _replaceable_exprs_in_statement(stmt: py_ast.stmt) -> Iterable[py_ast.expr]:
    if isinstance(stmt, py_ast.Assign):
        yield from _replaceable_exprs(stmt.value)
        return
    if isinstance(stmt, py_ast.AnnAssign):
        if stmt.value is not None:
            yield from _replaceable_exprs(stmt.value)
        return
    if isinstance(stmt, py_ast.AugAssign):
        yield from _replaceable_exprs(stmt.value)
        return
    if isinstance(stmt, py_ast.Return):
        if stmt.value is not None:
            yield from _replaceable_exprs(stmt.value)
        return
    if isinstance(stmt, py_ast.Expr):
        yield from _replaceable_exprs(stmt.value)
        return
    if isinstance(stmt, py_ast.If):
        yield from _replaceable_exprs(stmt.test)
        return
    if isinstance(stmt, py_ast.While):
        yield from _replaceable_exprs(stmt.test)
        return
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        yield from _replaceable_exprs(stmt.iter)
        return


def _replaceable_exprs(expr: py_ast.expr) -> Iterable[py_ast.expr]:
    if _is_replaceable_expr(expr):
        yield expr
    for child in _replaceable_expr_children(expr):
        yield from _replaceable_exprs(child)


def _replaceable_expr_children(expr: py_ast.expr) -> Iterable[py_ast.expr]:
    if isinstance(expr, py_ast.Call):
        yield from _replaceable_call_children(expr)
        return

    for field_name, value in py_ast.iter_fields(expr):
        if field_name == "ctx":
            continue
        if isinstance(value, py_ast.expr):
            yield value
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, py_ast.expr):
                    yield item


def _replaceable_call_children(call: py_ast.Call) -> Iterable[py_ast.expr]:
    call_name = _call_name(call.func)
    if call_name == "tl.store":
        yield from _call_positional_args(call, 0, 1)
        yield from _call_keyword_values(call, {"mask"})
        return
    if call_name == "tl.load":
        yield from _call_positional_args(call, 0)
        yield from _call_keyword_values(call, {"mask", "other"})
        return
    if isinstance(call.func, py_ast.Attribute):
        receiver = call.func.value
        if isinstance(receiver, py_ast.expr):
            yield receiver


def _call_positional_args(call: py_ast.Call, *arg_indexes: int) -> Iterable[py_ast.expr]:
    for index in arg_indexes:
        if index < len(call.args):
            yield call.args[index]


def _call_keyword_values(call: py_ast.Call, names: set[str]) -> Iterable[py_ast.expr]:
    for keyword in call.keywords:
        if keyword.arg in names:
            yield keyword.value


def _is_replaceable_expr(expr: py_ast.expr) -> bool:
    if get_source_expr_id(expr) is None:
        return False
    if isinstance(expr, py_ast.Name):
        return isinstance(expr.ctx, py_ast.Load)
    if isinstance(expr, py_ast.Call) and _call_name(expr.func) == "tl.store":
        return False
    return not _contains_store_context(expr)


def _contains_store_context(expr: py_ast.expr) -> bool:
    return any(
        isinstance(child, py_ast.Name) and isinstance(child.ctx, (py_ast.Store, py_ast.Del))
        for child in py_ast.walk(expr)
    )


def _calls_in_current_statement(stmt: py_ast.stmt) -> Iterable[py_ast.Call]:
    for expr in _value_exprs_in_statement(stmt):
        for node in py_ast.walk(expr):
            if isinstance(node, py_ast.Call):
                yield node


def _alias_local_name(parameter_name: str, caller_expr: py_ast.expr, reserved_names: set[str]) -> str:
    if isinstance(caller_expr, py_ast.Name) and caller_expr.id not in reserved_names:
        return caller_expr.id
    suffix = _identifier_suffix(py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(caller_expr))))
    base = f"__km_{parameter_name}_{suffix}"
    candidate = base
    counter = 1
    while candidate in reserved_names:
        candidate = f"{base}_{counter}"
        counter += 1
    return candidate


def _replace_name(expr: py_ast.expr, name: str, replacement: py_ast.expr) -> py_ast.expr:
    class Rewriter(py_ast.NodeTransformer):
        def visit_Name(self, node: py_ast.Name):
            if node.id != name:
                return node
            rewritten = copy.deepcopy(replacement)
            if isinstance(rewritten, py_ast.Name):
                rewritten.ctx = copy.deepcopy(node.ctx)
            return py_ast.copy_location(rewritten, node)

    return Rewriter().visit(copy.deepcopy(expr))


def _in_scope_names(source_program: SourceProgram, source_node_id: SourceNodeId | None) -> list[str]:
    if source_node_id is None:
        return []
    source_info = source_program.source_map.get(source_node_id)
    if source_info is None:
        return []
    function = source_program.functions.get(source_info.function_name)
    if function is None:
        return []
    initial = [arg.arg for arg in function.node.args.args]
    names = _in_scope_names_from_statements(function.node.body, source_node_id, initial)
    return names or []


def _in_scope_names_from_statements(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    incoming: list[str],
) -> list[str] | None:
    names = list(incoming)
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return names

        nested_incoming = list(names)
        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            _append_unique(nested_incoming, _target_names(stmt.target))
            found = _in_scope_names_from_statements(stmt.body, source_node_id, nested_incoming)
            if found is not None:
                return found
            found = _in_scope_names_from_statements(stmt.orelse, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, (py_ast.While, py_ast.If)):
            found = _in_scope_names_from_statements(stmt.body, source_node_id, names)
            if found is not None:
                return found
            found = _in_scope_names_from_statements(stmt.orelse, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            found = _in_scope_names_from_statements(stmt.body, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, py_ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                found = _in_scope_names_from_statements(body, source_node_id, names)
                if found is not None:
                    return found

        _append_unique(names, _assigned_names(stmt))
    return None


def _append_unique(names: list[str], additions: Iterable[str]) -> None:
    for name in additions:
        if name not in names:
            names.append(name)


def _assigned_names(stmt: py_ast.stmt) -> list[str]:
    if isinstance(stmt, py_ast.Assign):
        return [name for target in stmt.targets for name in _target_names(target)]
    if isinstance(stmt, py_ast.AnnAssign):
        return _target_names(stmt.target)
    if isinstance(stmt, py_ast.AugAssign):
        return _target_names(stmt.target)
    return []


def _target_names(target: py_ast.AST) -> list[str]:
    if isinstance(target, py_ast.Name):
        return [target.id]
    if isinstance(target, (py_ast.Tuple, py_ast.List)):
        return [name for item in target.elts for name in _target_names(item)]
    return []


def _used_names(node: py_ast.AST) -> set[str]:
    names: set[str] = set()
    for child in py_ast.walk(node):
        if isinstance(child, py_ast.Name) and isinstance(child.ctx, py_ast.Load):
            names.add(child.id)
    return names


def _statements_in_execution_order(statements: list[py_ast.stmt]) -> Iterable[py_ast.stmt]:
    for stmt in statements:
        yield stmt
        for body in _nested_statement_lists(stmt):
            yield from _statements_in_execution_order(body)


def _nested_statement_lists(stmt: py_ast.stmt) -> tuple[list[py_ast.stmt], ...]:
    bodies: list[list[py_ast.stmt]] = []
    for field_name in ("body", "orelse", "finalbody"):
        value = getattr(stmt, field_name, None)
        if isinstance(value, list):
            bodies.append(value)
    if isinstance(stmt, py_ast.Try):
        bodies.extend(handler.body for handler in stmt.handlers)
    return tuple(bodies)


def _unparse_expr(expr: py_ast.expr) -> str:
    return py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(expr)))


def _call_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Name):
        return node.id
    if isinstance(node, py_ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, py_ast.Subscript):
        return _call_name(node.value)
    return None


def _identifier_suffix(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)
