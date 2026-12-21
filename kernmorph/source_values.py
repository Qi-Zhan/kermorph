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


@dataclass(frozen=True)
class SourceValueEdge:
    """One source value-flow edge that can be cut and reconnected."""

    kernel_name: str
    slot: SourceValueSlot
    placement: str
    axis_exprs: tuple[py_ast.expr, ...]
    axis_masks: tuple[py_ast.expr, ...] = ()
    source_values_by_external_arg: tuple[tuple[str, py_ast.expr], ...] = ()
    kernel_param_by_external_arg: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SourceKernelValueFlow:
    """A loop-local source value-flow site with input and continuation edges."""

    kernel_name: str
    input_edges: tuple[SourceValueEdge, ...]
    output_edge: SourceValueEdge


@dataclass(frozen=True)
class SourceSsaValue:
    """One reaching-definition value version in a source function."""

    value_id: str
    function_name: str
    name: str
    producer_node_id: SourceNodeId
    value_expr: py_ast.expr | None
    value_expr_id: SourceNodeId | None
    version: int


@dataclass(frozen=True)
class SourceSsaUse:
    """One `Name` load connected to the exact SSA value it reads."""

    function_name: str
    name: str
    definition: SourceSsaValue
    use_node_id: SourceNodeId
    consumer_node_id: SourceNodeId


@dataclass(frozen=True)
class SourceSsaExpression:
    """One replaceable expression occurrence plus its reaching definitions."""

    function_name: str
    expr_node_id: SourceNodeId
    statement_node_id: SourceNodeId
    expr: py_ast.expr
    dependencies: tuple[SourceSsaValue, ...]


@dataclass(frozen=True)
class _SsaFunctionGraph:
    function_name: str
    values: tuple[SourceSsaValue, ...]
    uses: tuple[SourceSsaUse, ...]
    expressions: tuple[SourceSsaExpression, ...]


class SourceValueGraph:
    """Source SSA/use-def graph used to enumerate value-flow slots."""

    def __init__(self, source_program: SourceProgram) -> None:
        self.source_program = source_program
        self._argument_values: dict[str, dict[str, tuple[SourceArgumentValue, ...]]] = {}
        self._ssa_functions = {
            name: _build_ssa_function_graph(name, function.node)
            for name, function in source_program.functions.items()
        }

    def value_slots_for_source_node(self, source_node_id: SourceNodeId) -> Iterable[SourceValueSlot]:
        """Return the SSA definition slot and all use-edge slots for one source node."""

        graph = self._ssa_graph_for_source_node(source_node_id)
        if graph is None:
            return
        values = [value for value in graph.values if value.producer_node_id == source_node_id]
        for value in values:
            yield self._slot_for_value(value)
            for use in graph.uses:
                if use.definition.value_id != value.value_id:
                    continue
                yield SourceValueSlot(
                    producer_node_id=value.producer_node_id,
                    consumer_node_id=use.consumer_node_id,
                    slot_node_id=use.use_node_id,
                    value_name=value.name,
                    value_expr=py_ast.Name(id=value.name, ctx=py_ast.Load()),
                    placement="before_consumer",
                )

    def assignment_slots_for_function(self, function_name: str) -> Iterable[SourceValueSlot]:
        graph = self._ssa_functions.get(function_name)
        if graph is None:
            return
        for value in graph.values:
            if value.producer_node_id not in self.source_program.source_map:
                continue
            source_info = self.source_program.source_map[value.producer_node_id]
            if source_info.kind != "assignment":
                continue
            yield self._slot_for_value(value)

    def ssa_graph_for_function(self, function_name: str) -> _SsaFunctionGraph | None:
        return self._ssa_functions.get(function_name)

    def _slot_for_value(self, value: SourceSsaValue) -> SourceValueSlot:
        return SourceValueSlot(
            producer_node_id=value.producer_node_id,
            value_name=value.name,
            value_expr=py_ast.Name(id=value.name, ctx=py_ast.Load()),
            placement="after_producer",
        )

    def _ssa_graph_for_source_node(self, source_node_id: SourceNodeId) -> _SsaFunctionGraph | None:
        source_info = self.source_program.source_map.get(source_node_id)
        if source_info is None:
            return None
        return self._ssa_functions.get(source_info.function_name)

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
        graph = self._ssa_functions.get(function_name)
        if graph is None:
            return

        argument_values = self.argument_values_for_function(function_name)
        seen: set[tuple[SourceNodeId | None, str, tuple[tuple[str, str], ...]]] = set()
        for expression in graph.expressions:
            producer_node_id = self._expression_runtime_node_id(expression)
            for slot in self._make_expression_slots(
                producer_node_id,
                expression.statement_node_id,
                expression.expr_node_id,
                expression.expr,
                argument_values,
                function_name,
                seen,
            ):
                yield slot

    def kernel_loop_value_flows(self) -> Iterable[SourceKernelValueFlow]:
        """Enumerate source-kernel loop value-flow sites without target-specific patterns."""

        for kernel in self.source_program.kernels.values():
            if not kernel.launched_from_entrypoint:
                continue
            yield from self._kernel_loop_value_flows(kernel.name, kernel.node.body)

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
        consumer_node_id: SourceNodeId,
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
                consumer_node_id=consumer_node_id,
                value_name=_unparse_expr(value_expr),
                slot_node_id=slot_node_id,
                value_expr=copy.deepcopy(value_expr),
                placement="replace_expr",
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

    def _expression_runtime_node_id(self, expression: SourceSsaExpression) -> SourceNodeId:
        if not expression.dependencies:
            return expression.statement_node_id
        for dependency in expression.dependencies:
            source_info = self.source_program.source_map.get(dependency.producer_node_id)
            if source_info is not None and source_info.kind == "assignment":
                return dependency.producer_node_id
        return expression.statement_node_id

    def _kernel_loop_value_flows(
        self,
        kernel_name: str,
        statements: list[py_ast.stmt],
    ) -> Iterable[SourceKernelValueFlow]:
        prefix: list[py_ast.stmt] = []
        for index, stmt in enumerate(statements):
            if isinstance(stmt, py_ast.For):
                flow = self._kernel_loop_value_flow(
                    kernel_name,
                    stmt,
                    prefix,
                    statements[index + 1 :],
                )
                if flow is not None:
                    yield flow
                yield from self._kernel_loop_value_flows(kernel_name, stmt.body)
                yield from self._kernel_loop_value_flows(kernel_name, stmt.orelse)
            elif isinstance(stmt, (py_ast.While, py_ast.If)):
                yield from self._kernel_loop_value_flows(kernel_name, stmt.body)
                yield from self._kernel_loop_value_flows(kernel_name, stmt.orelse)
            elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
                yield from self._kernel_loop_value_flows(kernel_name, stmt.body)
            elif isinstance(stmt, py_ast.Try):
                for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                    yield from self._kernel_loop_value_flows(kernel_name, body)
            prefix.append(stmt)

    def _kernel_loop_value_flow(
        self,
        kernel_name: str,
        loop: py_ast.For,
        pre_loop_statements: list[py_ast.stmt],
        post_loop_statements: list[py_ast.stmt],
    ) -> SourceKernelValueFlow | None:
        if not isinstance(loop.target, py_ast.Name) or not _is_tl_range_call(loop.iter):
            return None

        store = _first_store_with_resolved_pointer(post_loop_statements)
        if store is None:
            return None
        store_call, store_pointer, store_masks = store
        store_id = get_source_node_id(store_call) or f"kernel:{kernel_name}/body/store"

        kernel_param_by_external_arg = _kernel_param_by_external_arg_map(self.source_program, kernel_name)
        external_arg_by_kernel_param = {parameter: arg for arg, parameter in kernel_param_by_external_arg.items()}

        input_edges: list[SourceValueEdge] = []
        loop_statements = list(loop.body)
        for index, stmt in enumerate(loop_statements):
            update = _loop_accumulator_update(stmt)
            if update is None:
                continue
            accumulator_name, call = update

            source_statements = [*pre_loop_statements, *loop_statements[:index]]
            accumulator_node_id = get_source_node_id(stmt) or f"kernel:{kernel_name}/body/loop:acc"
            output_edge = _source_output_edge(
                kernel_name,
                accumulator_name,
                accumulator_node_id,
                store_id,
                store_pointer,
                store_masks,
                kernel_param_by_external_arg,
            )
            if output_edge is None:
                continue

            for arg in call.args:
                edge = _source_call_arg_edge(
                    kernel_name,
                    stmt,
                    arg,
                    source_statements,
                    external_arg_by_kernel_param,
                    kernel_param_by_external_arg,
                )
                if edge is not None:
                    input_edges.append(edge)

            if input_edges:
                return SourceKernelValueFlow(
                    kernel_name=kernel_name,
                    input_edges=tuple(input_edges),
                    output_edge=output_edge,
                )
        return None


def build_source_value_graph(source_program: SourceProgram) -> SourceValueGraph:
    return SourceValueGraph(source_program)


def _loop_accumulator_update(stmt: py_ast.stmt) -> tuple[str, py_ast.Call] | None:
    if isinstance(stmt, py_ast.AugAssign):
        if isinstance(stmt.target, py_ast.Name) and isinstance(stmt.value, py_ast.Call):
            return stmt.target.id, stmt.value
        return None
    if not isinstance(stmt, py_ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, py_ast.Name) or not isinstance(stmt.value, py_ast.Call):
        return None
    if not _call_mentions_accumulator(stmt.value, target.id):
        return None
    return target.id, stmt.value


def _call_mentions_accumulator(call: py_ast.Call, accumulator_name: str) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "acc" and isinstance(keyword.value, py_ast.Name) and keyword.value.id == accumulator_name:
            return True
    return any(
        isinstance(node, py_ast.Name) and isinstance(node.ctx, py_ast.Load) and node.id == accumulator_name
        for node in py_ast.walk(call)
    )


def _build_ssa_function_graph(
    function_name: str,
    function: py_ast.FunctionDef | py_ast.AsyncFunctionDef,
) -> _SsaFunctionGraph:
    builder = _SsaBuilder(function_name, function)
    return builder.build()


class _SsaBuilder:
    def __init__(self, function_name: str, function: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> None:
        self.function_name = function_name
        self.function = function
        self.values: list[SourceSsaValue] = []
        self.uses: list[SourceSsaUse] = []
        self.expressions: list[SourceSsaExpression] = []
        self.versions: dict[str, int] = {}

    def build(self) -> _SsaFunctionGraph:
        env: dict[str, SourceSsaValue] = {}
        function_id = get_source_node_id(self.function) or f"function:{self.function_name}"
        for arg in self.function.args.args:
            env[arg.arg] = self._define_value(
                arg.arg,
                function_id,
                py_ast.Name(id=arg.arg, ctx=py_ast.Load()),
                None,
            )
        self._visit_statement_list(self.function.body, env)
        return _SsaFunctionGraph(
            function_name=self.function_name,
            values=tuple(self.values),
            uses=tuple(self.uses),
            expressions=tuple(self.expressions),
        )

    def _visit_statement_list(self, statements: list[py_ast.stmt], env: dict[str, SourceSsaValue]) -> None:
        for stmt in statements:
            self._visit_statement(stmt, env)

    def _visit_statement(self, stmt: py_ast.stmt, env: dict[str, SourceSsaValue]) -> None:
        statement_id = get_source_node_id(stmt)
        if statement_id is None:
            return

        self._record_statement_expressions(stmt, statement_id, env)
        self._record_statement_uses(stmt, statement_id, env)

        if isinstance(stmt, py_ast.Assign):
            self._define_assignment_targets(stmt.targets, stmt.value, statement_id, env)
            return

        if isinstance(stmt, py_ast.AnnAssign):
            if stmt.value is not None:
                self._define_assignment_targets((stmt.target,), stmt.value, statement_id, env)
            return

        if isinstance(stmt, py_ast.AugAssign):
            for name in _target_names(stmt.target):
                value_expr = py_ast.BinOp(
                    left=py_ast.Name(id=name, ctx=py_ast.Load()),
                    op=copy.deepcopy(stmt.op),
                    right=copy.deepcopy(stmt.value),
                )
                env[name] = self._define_value(name, statement_id, value_expr, get_source_expr_id(stmt.value))
            return

        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            loop_env = dict(env)
            for name in _target_names(stmt.target):
                loop_env[name] = self._define_value(
                    name,
                    statement_id,
                    py_ast.Name(id=name, ctx=py_ast.Load()),
                    get_source_expr_id(stmt.target),
                )
            self._visit_statement_list(stmt.body, loop_env)
            self._visit_statement_list(stmt.orelse, dict(env))
            for name in _assigned_names_in_block(stmt.body):
                if name in loop_env:
                    env[name] = loop_env[name]
            return

        if isinstance(stmt, (py_ast.While, py_ast.If)):
            self._visit_statement_list(stmt.body, dict(env))
            self._visit_statement_list(stmt.orelse, dict(env))
            return

        if isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            self._visit_statement_list(stmt.body, env)
            return

        if isinstance(stmt, py_ast.Try):
            self._visit_statement_list(stmt.body, dict(env))
            self._visit_statement_list(stmt.orelse, dict(env))
            self._visit_statement_list(stmt.finalbody, dict(env))
            for handler in stmt.handlers:
                self._visit_statement_list(handler.body, dict(env))

    def _define_assignment_targets(
        self,
        targets: Iterable[py_ast.expr],
        value_expr: py_ast.expr,
        statement_id: SourceNodeId,
        env: dict[str, SourceSsaValue],
    ) -> None:
        value_expr_id = get_source_expr_id(value_expr)
        for target in targets:
            for name in _target_names(target):
                env[name] = self._define_value(name, statement_id, value_expr, value_expr_id)

    def _define_value(
        self,
        name: str,
        producer_node_id: SourceNodeId,
        value_expr: py_ast.expr | None,
        value_expr_id: SourceNodeId | None,
    ) -> SourceSsaValue:
        version = self.versions.get(name, 0)
        self.versions[name] = version + 1
        value = SourceSsaValue(
            value_id=f"{producer_node_id}::{name}#{version}",
            function_name=self.function_name,
            name=name,
            producer_node_id=producer_node_id,
            value_expr=copy.deepcopy(value_expr) if value_expr is not None else None,
            value_expr_id=value_expr_id,
            version=version,
        )
        self.values.append(value)
        return value

    def _record_statement_expressions(
        self,
        stmt: py_ast.stmt,
        statement_id: SourceNodeId,
        env: dict[str, SourceSsaValue],
    ) -> None:
        for expr in _replaceable_exprs_in_statement(stmt):
            expr_id = get_source_expr_id(expr) or get_source_node_id(expr)
            if expr_id is None:
                continue
            dependencies = tuple(_unique_ssa_values(self._dependencies_for_expr(expr, env)))
            self.expressions.append(
                SourceSsaExpression(
                    function_name=self.function_name,
                    expr_node_id=expr_id,
                    statement_node_id=statement_id,
                    expr=copy.deepcopy(expr),
                    dependencies=dependencies,
                )
            )

    def _record_statement_uses(
        self,
        stmt: py_ast.stmt,
        statement_id: SourceNodeId,
        env: dict[str, SourceSsaValue],
    ) -> None:
        for expr in _value_exprs_in_statement(stmt):
            for node in py_ast.walk(expr):
                if not isinstance(node, py_ast.Name) or not isinstance(node.ctx, py_ast.Load):
                    continue
                definition = env.get(node.id)
                if definition is None:
                    continue
                use_node_id = get_source_expr_id(node)
                if use_node_id is None:
                    continue
                self.uses.append(
                    SourceSsaUse(
                        function_name=self.function_name,
                        name=node.id,
                        definition=definition,
                        use_node_id=use_node_id,
                        consumer_node_id=statement_id,
                    )
                )

    def _dependencies_for_expr(
        self,
        expr: py_ast.expr,
        env: dict[str, SourceSsaValue],
    ) -> Iterable[SourceSsaValue]:
        for node in py_ast.walk(expr):
            if not isinstance(node, py_ast.Name) or not isinstance(node.ctx, py_ast.Load):
                continue
            definition = env.get(node.id)
            if definition is not None:
                yield definition


def _unique_ssa_values(values: Iterable[SourceSsaValue]) -> Iterable[SourceSsaValue]:
    seen: set[str] = set()
    for value in values:
        if value.value_id in seen:
            continue
        seen.add(value.value_id)
        yield value


def _assigned_names_in_block(statements: list[py_ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in statements:
        names.update(_assigned_names(stmt))
        for body in _nested_statement_lists(stmt):
            names.update(_assigned_names_in_block(body))
    return names


def _source_call_arg_edge(
    kernel_name: str,
    stmt: py_ast.AugAssign,
    arg: py_ast.expr,
    source_statements: list[py_ast.stmt],
    external_arg_by_kernel_param: dict[str, str],
    kernel_param_by_external_arg: dict[str, str],
) -> SourceValueEdge | None:
    slot_node_id = get_source_expr_id(arg) or get_source_node_id(arg)
    if slot_node_id is None:
        return None
    try:
        axis_exprs = tuple(_source_value_axis_exprs(source_statements, arg))
    except ValueError:
        return None
    axis_masks = tuple(_source_value_axis_masks(source_statements, arg))
    node_id = get_source_node_id(stmt) or f"kernel:{kernel_name}/body/loop:value"
    value_expr = copy.deepcopy(arg)
    source_values = _source_values_by_external_arg(source_statements, arg, external_arg_by_kernel_param)
    return SourceValueEdge(
        kernel_name=kernel_name,
        slot=SourceValueSlot(
            producer_node_id=node_id,
            consumer_node_id=node_id,
            slot_node_id=slot_node_id,
            value_name=_unparse_expr(value_expr),
            value_expr=value_expr,
        ),
        placement="replace_expr",
        axis_exprs=axis_exprs,
        axis_masks=axis_masks,
        source_values_by_external_arg=tuple(sorted(source_values.items())),
        kernel_param_by_external_arg=tuple(sorted(kernel_param_by_external_arg.items())),
    )


def _source_output_edge(
    kernel_name: str,
    accumulator_name: str,
    accumulator_node_id: SourceNodeId,
    store_id: SourceNodeId,
    store_pointer: py_ast.expr,
    store_masks: tuple[py_ast.expr, ...],
    kernel_param_by_external_arg: dict[str, str],
) -> SourceValueEdge | None:
    try:
        axis_exprs = tuple(_source_kernel_store_axis_exprs(store_pointer))
    except ValueError:
        return None
    return SourceValueEdge(
        kernel_name=kernel_name,
        slot=SourceValueSlot(
            producer_node_id=accumulator_node_id,
            consumer_node_id=store_id,
            value_name=accumulator_name,
            value_expr=py_ast.Name(id=accumulator_name, ctx=py_ast.Load()),
        ),
        placement="before_consumer",
        axis_exprs=axis_exprs,
        axis_masks=store_masks,
        kernel_param_by_external_arg=tuple(sorted(kernel_param_by_external_arg.items())),
    )


def _source_value_axis_exprs(
    source_statements: list[py_ast.stmt],
    expr: py_ast.expr,
) -> list[py_ast.expr]:
    env: dict[str, py_ast.expr] = {}
    for stmt in source_statements:
        _update_simple_assignment_env(env, stmt)
    for node in py_ast.walk(expr):
        if not isinstance(node, py_ast.Name) or not isinstance(node.ctx, py_ast.Load):
            continue
        value = env.get(node.id)
        if value is None:
            continue
        axes = _axis_exprs_from_loaded_value(_resolve_expr_aliases(value, env))
        if len(axes) >= 2:
            return axes
    raise ValueError("cannot infer source value axes")


def _axis_exprs_from_loaded_value(expr: py_ast.expr) -> list[py_ast.expr]:
    for call in _calls_named(expr, "tl.load"):
        if not call.args:
            continue
        offset = _pointer_offset(call.args[0])
        if offset is None:
            continue
        axes = _axis_exprs_from_offset(offset)
        if axes:
            return axes
    return []


def _source_value_axis_masks(
    source_statements: list[py_ast.stmt],
    expr: py_ast.expr,
) -> list[py_ast.expr]:
    env: dict[str, py_ast.expr] = {}
    for stmt in source_statements:
        _update_simple_assignment_env(env, stmt)
    for node in py_ast.walk(expr):
        if not isinstance(node, py_ast.Name) or not isinstance(node.ctx, py_ast.Load):
            continue
        value = env.get(node.id)
        if value is None:
            continue
        masks = _axis_masks_from_loaded_value(_resolve_expr_aliases(value, env))
        if masks:
            return masks
    return []


def _axis_masks_from_loaded_value(expr: py_ast.expr) -> list[py_ast.expr]:
    for call in _calls_named(expr, "tl.load"):
        mask = _keyword_value(call, "mask")
        if mask is not None:
            return [copy.deepcopy(mask)]
    return []


def _source_kernel_store_axis_exprs(store_pointer: py_ast.expr) -> list[py_ast.expr]:
    offset = _pointer_offset(copy.deepcopy(store_pointer))
    if offset is None:
        raise ValueError("cannot recover store offset")
    axes = _axis_exprs_from_offset(offset)
    if not axes:
        raise ValueError("cannot recover store axes")
    return axes


def _axis_exprs_from_offset(expr: py_ast.expr) -> list[py_ast.expr]:
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, (py_ast.Add, py_ast.Sub)):
        return [*_axis_exprs_from_offset(expr.left), *_axis_exprs_from_offset(expr.right)]
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Mult):
        left = _axis_exprs_from_offset(expr.left)
        right = _axis_exprs_from_offset(expr.right)
        if left and not right:
            return left
        if right and not left:
            return right
        return left + right
    if _is_axis_coordinate_expr(expr):
        return [copy.deepcopy(expr)]
    return []


def _is_axis_coordinate_expr(expr: py_ast.expr) -> bool:
    if isinstance(expr, py_ast.Subscript):
        return True
    if isinstance(expr, py_ast.Name):
        return not expr.id.isupper() and not expr.id.startswith("stride")
    return False


def _source_values_by_external_arg(
    source_statements: list[py_ast.stmt],
    expr: py_ast.expr,
    external_arg_by_kernel_param: dict[str, str],
) -> dict[str, py_ast.expr]:
    external_to_expr: dict[str, py_ast.expr] = {}
    env: dict[str, py_ast.expr] = {}
    for stmt in source_statements:
        _update_simple_assignment_env(env, stmt)
    for value_expr in _source_value_subexpressions(expr, env):
        resolved = _resolve_expr_aliases(value_expr, env, preserve_names=set())
        root_args = _source_expr_root_external_args(resolved, external_arg_by_kernel_param)
        if len(root_args) == 1:
            external_to_expr.setdefault(root_args[0], copy.deepcopy(value_expr))
    return external_to_expr


def _source_value_subexpressions(expr: py_ast.expr, env: dict[str, py_ast.expr]) -> Iterable[py_ast.expr]:
    for node in py_ast.walk(expr):
        if not isinstance(node, py_ast.expr):
            continue
        names = _used_names(node)
        if names and names <= set(env):
            yield copy.deepcopy(node)


def _source_expr_root_external_args(
    expr: py_ast.expr,
    external_arg_by_kernel_param: dict[str, str],
) -> tuple[str, ...]:
    result: set[str] = set()
    for call in _calls_named(expr, "tl.load"):
        if not call.args:
            continue
        root = _pointer_root_name(call.args[0])
        if root is not None and root in external_arg_by_kernel_param:
            result.add(external_arg_by_kernel_param[root])
    return tuple(sorted(result))


def _kernel_param_by_external_arg_map(source_program: SourceProgram, kernel_name: str) -> dict[str, str]:
    kernel = source_program.kernels.get(kernel_name)
    entrypoint = source_program.functions.get("run_kernmorph_source")
    if kernel is None or entrypoint is None:
        return {}
    launch = _first_launch_call(entrypoint.node.body, kernel_name)
    if launch is None:
        return {}
    dependency_env = _entrypoint_dependencies_before_launch(entrypoint.node.body, launch)
    parameter_names = _positional_arg_names(kernel.node)
    result: dict[str, str] = {}
    for parameter, actual in zip(parameter_names, launch.args, strict=False):
        deps = _expr_dependencies(actual, dependency_env)
        if len(deps) == 1:
            result.setdefault(next(iter(deps)), parameter)
    return result


def _first_store_with_resolved_pointer(
    statements: list[py_ast.stmt],
) -> tuple[py_ast.Call, py_ast.expr, tuple[py_ast.expr, ...]] | None:
    env: dict[str, py_ast.expr] = {}
    for stmt in statements:
        for call in _calls_named(stmt, "tl.store"):
            if not call.args:
                continue
            masks = []
            mask = _keyword_value(call, "mask")
            if mask is not None:
                masks.append(_resolve_expr_aliases(mask, env))
            return call, _resolve_expr_aliases(call.args[0], env), tuple(masks)
        _update_simple_assignment_env(env, stmt)
    return None


def _update_simple_assignment_env(env: dict[str, py_ast.expr], stmt: py_ast.stmt) -> None:
    if not isinstance(stmt, py_ast.Assign) or len(stmt.targets) != 1:
        return
    target = stmt.targets[0]
    if not isinstance(target, py_ast.Name):
        return
    env[target.id] = copy.deepcopy(stmt.value)


def _resolve_expr_aliases(
    expr: py_ast.expr,
    env: dict[str, py_ast.expr],
    preserve_names: set[str] | None = None,
) -> py_ast.expr:
    preserve = preserve_names or set()

    class Resolver(py_ast.NodeTransformer):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_Name(self, node: py_ast.Name):
            if (
                not isinstance(node.ctx, py_ast.Load)
                or node.id in preserve
                or node.id not in env
                or node.id in self.stack
            ):
                return node
            self.stack.append(node.id)
            try:
                replacement = self.visit(copy.deepcopy(env[node.id]))
            finally:
                self.stack.pop()
            return py_ast.copy_location(replacement, node)

    resolved = Resolver().visit(copy.deepcopy(expr))
    if not isinstance(resolved, py_ast.expr):
        raise ValueError("source pointer alias did not resolve to an expression")
    return resolved


def _calls_named(
    node: py_ast.AST,
    call_name: str,
) -> Iterable[py_ast.Call]:
    for child in py_ast.walk(node):
        if isinstance(child, py_ast.Call) and _call_name(child.func) == call_name:
            yield child


def _keyword_value(call: py_ast.Call, name: str) -> py_ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name and isinstance(keyword.value, py_ast.expr):
            return keyword.value
    return None


def _first_launch_call(
    statements: list[py_ast.stmt],
    kernel_name: str,
) -> py_ast.Call | None:
    for stmt in statements:
        for node in py_ast.walk(stmt):
            if isinstance(node, py_ast.Call) and _launch_target_name(node.func) == kernel_name:
                return node
    return None


def _launch_target_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Subscript):
        return _launch_target_name(node.value)
    if isinstance(node, py_ast.Name):
        return node.id
    return None


def _entrypoint_dependencies_before_launch(
    statements: list[py_ast.stmt],
    launch: py_ast.Call,
) -> dict[str, set[str]]:
    env: dict[str, set[str]] = {}
    for stmt in statements:
        if any(node is launch for node in py_ast.walk(stmt)):
            break
        if not isinstance(stmt, (py_ast.Assign, py_ast.AnnAssign)):
            continue
        value = stmt.value
        if value is None:
            continue
        deps = _expr_dependencies(value, env)
        targets = stmt.targets if isinstance(stmt, py_ast.Assign) else [stmt.target]
        for target in targets:
            for name in _target_names(target):
                env[name] = set(deps) or {name}
    return env


def _expr_dependencies(expr: py_ast.AST, env: dict[str, set[str]]) -> set[str]:
    deps: set[str] = set()
    for name in _used_names(expr):
        deps.update(env.get(name, {name}))
    return deps


def _positional_arg_names(function: py_ast.FunctionDef | py_ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]


def _pointer_root_name(expr: py_ast.expr) -> str | None:
    if isinstance(expr, py_ast.Name):
        return expr.id
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Add):
        return _pointer_root_name(expr.left)
    return None


def _pointer_offset(expr: py_ast.expr) -> py_ast.expr | None:
    if not isinstance(expr, py_ast.BinOp) or not isinstance(expr.op, py_ast.Add):
        return None
    if isinstance(expr.left, py_ast.Name):
        return copy.deepcopy(expr.right)
    left_offset = _pointer_offset(expr.left)
    if left_offset is not None:
        return py_ast.BinOp(left=left_offset, op=py_ast.Add(), right=copy.deepcopy(expr.right))
    return None


def _is_tl_range_call(node: py_ast.AST) -> bool:
    return isinstance(node, py_ast.Call) and _call_name(node.func) in {"tl.range", "range"}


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
    if call_name == "tl.where":
        # Values are editable independently of the enclosing predicate.
        yield from _call_positional_args(call, 1, 2)
        return
    if call_name == "tl.dot":
        yield from _call_positional_args(call, 0, 1)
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
