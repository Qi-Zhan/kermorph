from __future__ import annotations

import ast as py_ast
import copy
from dataclasses import dataclass

from kernmorph.source_ir import SourceNodeId, SourceProgram, get_source_node_id
from kernmorph.triton.values import ValueCapture, ValueSnapshot


@dataclass(frozen=True)
class SourceIndexCandidate:
    """One source-local expression that can stand for a delta index axis."""

    expr: py_ast.expr

    def display(self) -> str:
        return py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(self.expr)))


@dataclass(frozen=True)
class _VectorBinding:
    name: str
    shape: tuple[int, ...]
    extent_symbols: tuple[str, ...]


@dataclass(frozen=True)
class _LoopBinding:
    target_name: str
    step_symbol: str | None


class SourceBindingContext:
    """Structural source bindings recovered from SourceProgram AST and runtime values."""

    def __init__(self, source_program: SourceProgram, capture: ValueCapture) -> None:
        self.source_program = source_program
        self.capture = capture
        self._assignment_extents = _assignment_arange_extents(source_program)
        self._vectors = _runtime_vector_bindings(capture, self._assignment_extents)

    def index_candidates_for_slot_axis(
        self,
        slot_snapshot: ValueSnapshot,
        axis: int,
        scope_node_id: SourceNodeId | None = None,
    ) -> tuple[SourceIndexCandidate, ...]:
        """Return source expressions that structurally represent one semantic index axis."""
        if slot_snapshot.source_node_id is None:
            return ()
        scope_id = scope_node_id or slot_snapshot.source_node_id
        source_info = self.source_program.source_map.get(scope_id)
        if source_info is None:
            return ()

        in_scope = set(_in_scope_names(self.source_program, scope_id))
        if not in_scope or axis >= len(slot_snapshot.shape):
            return ()

        dim = slot_snapshot.shape[axis]
        rank = len(slot_snapshot.shape)
        vectors = [
            vector
            for vector in self._vectors
            if vector.name in in_scope and vector.shape == (dim,) and vector.extent_symbols
        ]
        loops = _enclosing_tl_range_loops(self.source_program, scope_id)

        candidates: list[SourceIndexCandidate] = []
        seen: set[str] = set()

        def add(expr: py_ast.expr) -> None:
            key = py_ast.dump(expr, include_attributes=False)
            if key in seen:
                return
            seen.add(key)
            candidates.append(SourceIndexCandidate(expr=expr))

        for vector in vectors:
            add(_broadcast_axis_expr(vector.name, axis, rank))

        for loop in loops:
            if loop.target_name not in in_scope:
                continue
            for vector in vectors:
                if vector.name == loop.target_name:
                    continue
                if not _loop_step_matches_vector(loop, vector, slot_snapshot, dim):
                    continue
                add(
                    py_ast.BinOp(
                        left=py_ast.Name(id=loop.target_name, ctx=py_ast.Load()),
                        op=py_ast.Add(),
                        right=_broadcast_axis_expr(vector.name, axis, rank),
                    )
                )

        return tuple(candidates)

    def scalar_index_candidates(
        self,
        scope_node_id: SourceNodeId,
    ) -> tuple[SourceIndexCandidate, ...]:
        """Return in-scope scalar expressions that structurally denote outer indexes."""
        source_info = self.source_program.source_map.get(scope_node_id)
        if source_info is None:
            return ()
        in_scope = set(_in_scope_names(self.source_program, scope_node_id))
        if not in_scope:
            return ()

        candidates: list[SourceIndexCandidate] = []
        seen: set[str] = set()

        def add(name: str) -> None:
            if name not in in_scope:
                return
            expr = py_ast.Name(id=name, ctx=py_ast.Load())
            key = py_ast.dump(expr, include_attributes=False)
            if key in seen:
                return
            seen.add(key)
            candidates.append(SourceIndexCandidate(expr=expr))

        for name in _assignment_program_id_names(self.source_program, source_info.function_name):
            add(name)
        for loop in _enclosing_tl_range_loops(self.source_program, scope_node_id):
            add(loop.target_name)
        return tuple(candidates)


def build_source_binding_context(source_program: SourceProgram, capture: ValueCapture) -> SourceBindingContext:
    return SourceBindingContext(source_program, capture)


def _runtime_vector_bindings(
    capture: ValueCapture,
    assignment_extents: dict[str, tuple[str, ...]],
) -> tuple[_VectorBinding, ...]:
    vectors: list[_VectorBinding] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for snapshot in capture.snapshots:
        if len(snapshot.shape) != 1:
            continue
        name = snapshot.assigned_name or snapshot.name
        key = (name, snapshot.shape)
        if key in seen:
            continue
        seen.add(key)
        vectors.append(
            _VectorBinding(
                name=name,
                shape=snapshot.shape,
                extent_symbols=assignment_extents.get(name, ()),
            )
        )
    return tuple(vectors)


def _assignment_arange_extents(source_program: SourceProgram) -> dict[str, tuple[str, ...]]:
    extents: dict[str, list[str]] = {}
    for function in source_program.functions.values():
        for stmt in py_ast.walk(function.node):
            if not isinstance(stmt, (py_ast.Assign, py_ast.AnnAssign)):
                continue
            names = _assigned_names(stmt)
            if not names:
                continue
            value = stmt.value if isinstance(stmt, py_ast.AnnAssign) else stmt.value
            if value is None:
                continue
            extent_symbols = tuple(_tl_arange_stop_symbols(value))
            if not extent_symbols:
                continue
            for name in names:
                stored = extents.setdefault(name, [])
                stored.extend(symbol for symbol in extent_symbols if symbol not in stored)
    return {name: tuple(symbols) for name, symbols in extents.items()}


def _assignment_program_id_names(source_program: SourceProgram, function_name: str) -> tuple[str, ...]:
    function = source_program.functions.get(function_name)
    if function is None:
        return ()
    names: list[str] = []
    seen: set[str] = set()
    for stmt in py_ast.walk(function.node):
        if not isinstance(stmt, (py_ast.Assign, py_ast.AnnAssign)):
            continue
        value = stmt.value if isinstance(stmt, py_ast.AnnAssign) else stmt.value
        if value is None or not _contains_tl_program_id(value):
            continue
        for name in _assigned_names(stmt):
            if name in seen:
                continue
            seen.add(name)
            names.append(name)
    return tuple(names)


def _contains_tl_program_id(expr: py_ast.AST) -> bool:
    return any(
        isinstance(node, py_ast.Call) and _call_name(node.func) == "tl.program_id"
        for node in py_ast.walk(expr)
    )


def _tl_arange_stop_symbols(expr: py_ast.AST) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()
    for node in py_ast.walk(expr):
        if not isinstance(node, py_ast.Call) or _call_name(node.func) != "tl.arange":
            continue
        stop = _call_positional_or_keyword(node, 1, "end")
        if stop is None:
            stop = _call_positional_or_keyword(node, 1, "stop")
        if stop is None:
            continue
        symbol = _symbol_key(stop)
        if symbol is None or symbol in seen:
            continue
        seen.add(symbol)
        symbols.append(symbol)
    return symbols


def _enclosing_tl_range_loops(
    source_program: SourceProgram,
    source_node_id: SourceNodeId,
) -> tuple[_LoopBinding, ...]:
    source_info = source_program.source_map.get(source_node_id)
    if source_info is None:
        return ()
    function = source_program.functions.get(source_info.function_name)
    if function is None:
        return ()
    return _find_enclosing_loops(function.node.body, source_node_id, ())


def _find_enclosing_loops(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    incoming: tuple[_LoopBinding, ...],
) -> tuple[_LoopBinding, ...]:
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return incoming

        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            loop = _tl_range_loop_binding(stmt)
            body_incoming = incoming + ((loop,) if loop is not None else ())
            found = _find_enclosing_loops(stmt.body, source_node_id, body_incoming)
            if found:
                return found
            found = _find_enclosing_loops(stmt.orelse, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, (py_ast.While, py_ast.If)):
            found = _find_enclosing_loops(stmt.body, source_node_id, incoming)
            if found:
                return found
            found = _find_enclosing_loops(stmt.orelse, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            found = _find_enclosing_loops(stmt.body, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, py_ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                found = _find_enclosing_loops(body, source_node_id, incoming)
                if found:
                    return found
    return ()


def _tl_range_loop_binding(stmt: py_ast.For | py_ast.AsyncFor) -> _LoopBinding | None:
    if not isinstance(stmt.target, py_ast.Name):
        return None
    if not isinstance(stmt.iter, py_ast.Call) or _call_name(stmt.iter.func) not in {"tl.range", "range"}:
        return None
    step = _call_positional_or_keyword(stmt.iter, 2, "step")
    step_symbol = _symbol_key(step) if step is not None else "1"
    return _LoopBinding(target_name=stmt.target.id, step_symbol=step_symbol)


def _loop_step_matches_vector(
    loop: _LoopBinding,
    vector: _VectorBinding,
    slot_snapshot: ValueSnapshot,
    dim: int,
) -> bool:
    if loop.step_symbol is None:
        return False
    if vector.extent_symbols:
        if loop.step_symbol not in vector.extent_symbols:
            return False
        return _symbol_runtime_matches_dim(loop.step_symbol, slot_snapshot, dim)
    return False


def _symbol_runtime_matches_dim(symbol: str, slot_snapshot: ValueSnapshot, dim: int) -> bool:
    literal = _int_literal(symbol)
    if literal is not None:
        return literal == dim
    value = slot_snapshot.loop_vars.get(symbol)
    if value is None:
        return True
    try:
        return int(value) == dim
    except (TypeError, ValueError):
        return True


def _int_literal(symbol: str) -> int | None:
    try:
        return int(symbol)
    except ValueError:
        return None


def _broadcast_axis_expr(name: str, axis: int, rank: int) -> py_ast.expr:
    if rank == 1:
        return py_ast.Name(id=name, ctx=py_ast.Load())
    slices: list[py_ast.expr | None] = [None] * rank
    slices[axis] = py_ast.Slice(lower=None, upper=None, step=None)
    return py_ast.Subscript(
        value=py_ast.Name(id=name, ctx=py_ast.Load()),
        slice=py_ast.Tuple(elts=[_slice_to_ast(item) for item in slices], ctx=py_ast.Load()),
        ctx=py_ast.Load(),
    )


def _slice_to_ast(value: py_ast.expr | None) -> py_ast.expr:
    if value is None:
        return py_ast.Constant(value=None)
    return value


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


def _append_unique(names: list[str], additions: list[str]) -> None:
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


def _call_positional_or_keyword(call: py_ast.Call, index: int, keyword_name: str) -> py_ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    return next((keyword.value for keyword in call.keywords if keyword.arg == keyword_name), None)


def _call_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Name):
        return node.id
    if isinstance(node, py_ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _symbol_key(node: py_ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, py_ast.Name):
        return node.id
    if isinstance(node, py_ast.Constant) and isinstance(node.value, (int, str)):
        return str(node.value)
    return py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(node)))
