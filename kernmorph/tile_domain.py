from __future__ import annotations

import ast as py_ast
import copy
from dataclasses import dataclass
from typing import Iterable

from kernmorph.source_ir import (
    LoopDomainInterval,
    LoopDomainRefinement,
    SourceNodeId,
    SourceProgram,
    get_source_node_id,
)


class UnsupportedTileDomainRefinementError(RuntimeError):
    pass


@dataclass(frozen=True)
class _RangeLoop:
    node_id: SourceNodeId
    target_name: str
    lo: py_ast.expr
    hi: py_ast.expr
    step: py_ast.expr


@dataclass(frozen=True)
class _TileInterval:
    lo: py_ast.expr
    hi: py_ast.expr
    is_vector: bool = False


@dataclass(frozen=True)
class _Comparison:
    left: py_ast.expr
    op: py_ast.cmpop
    right: py_ast.expr


@dataclass(frozen=True)
class _BoundComparison:
    constrained: py_ast.expr
    bound: py_ast.expr
    strict: bool = False


def infer_loop_domain_refinements(
    source_program: SourceProgram,
    scope_node_id: SourceNodeId,
    pass_predicate: py_ast.expr,
    extra_scope_names: set[str] | frozenset[str] = frozenset(),
) -> tuple[LoopDomainRefinement, ...]:
    """Infer range-bound refinements from a source-level tile validity predicate."""

    source_info = source_program.source_map.get(scope_node_id)
    if source_info is None:
        return ()
    function = source_program.functions.get(source_info.function_name)
    if function is None:
        return ()

    loops = _enclosing_range_loops(function.node.body, scope_node_id, ())
    if not loops:
        return ()
    clauses = tuple(_predicate_comparison_clauses(pass_predicate))
    if not clauses:
        return ()
    scope_names = _scope_names_until(function.node, scope_node_id) | set(extra_scope_names)
    refinements_by_loop: dict[SourceNodeId, LoopDomainRefinement] = {}

    for env in _candidate_environments(source_program, source_info.function_name, function.node.body, scope_node_id):
        for loop in reversed(loops):
            refinement = _refinement_for_predicate_clauses(loop, env, clauses)
            if refinement is None or not _refinement_is_in_scope(refinement, scope_names):
                continue
            existing = refinements_by_loop.get(refinement.loop_node_id)
            refinements_by_loop[refinement.loop_node_id] = (
                refinement if existing is None else _merge_refinements(existing, refinement)
            )

    return tuple(refinements_by_loop.values())


def merge_loop_domain_refinements(
    lhs: LoopDomainRefinement,
    rhs: LoopDomainRefinement,
) -> LoopDomainRefinement:
    """Merge two partial bound refinements for the same source loop."""

    return _merge_refinements(lhs, rhs)


def _refinement_for_comparison(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    for variant in _comparison_refinement_variants(comparison):
        try:
            refinement = _refinement_for_atomic_comparison(loop, env, variant)
        except UnsupportedTileDomainRefinementError:
            continue
        if refinement is not None:
            return refinement
    return None


def _refinement_for_atomic_comparison(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    loop_env = {name: value for name, value in env.items() if name != loop.target_name}
    floor_div_equality = _floor_div_equality_refinement(loop, loop_env, comparison)
    if floor_div_equality is not None:
        return floor_div_equality
    upper = _upper_bound_refinement(loop, loop_env, comparison)
    if upper is not None:
        return upper
    return _lower_bound_refinement(loop, loop_env, comparison)


def _refinement_for_predicate_clauses(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    clauses: tuple[tuple[_Comparison, ...], ...],
) -> LoopDomainRefinement | None:
    clause_refinements: list[LoopDomainRefinement] = []
    for clause in clauses:
        refinement = _refinement_for_predicate_clause(loop, env, clause)
        if refinement is None:
            return None
        clause_refinements.append(refinement)
    if len(clause_refinements) == 1:
        return clause_refinements[0]
    return _union_refinements(loop, clause_refinements)


def _refinement_for_predicate_clause(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparisons: tuple[_Comparison, ...],
) -> LoopDomainRefinement | None:
    merged: LoopDomainRefinement | None = None
    for comparison in comparisons:
        try:
            refinement = _refinement_for_comparison(loop, env, comparison)
        except UnsupportedTileDomainRefinementError:
            continue
        if refinement is None:
            continue
        merged = refinement if merged is None else _merge_refinements(merged, refinement)
    return merged


def _upper_bound_refinement(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    normalized = _normalize_upper_bound_comparison(comparison)
    if normalized is None:
        return None
    constrained_interval = _expr_interval(normalized.constrained, env, ())
    bound_interval = _expr_interval(normalized.bound, env, ())
    loop_offset = _loop_offset(constrained_interval.lo, loop.target_name)
    if loop_offset is None:
        return None

    new_hi = copy.deepcopy(bound_interval.hi)
    if normalized.strict:
        new_hi = py_ast.BinOp(left=new_hi, op=py_ast.Sub(), right=py_ast.Constant(value=1))
    if not _is_zero(loop_offset):
        new_hi = py_ast.BinOp(left=new_hi, op=py_ast.Sub(), right=loop_offset)
    return LoopDomainRefinement(
        loop_node_id=loop.node_id,
        new_hi=_minimum_expr(loop.hi, new_hi),
        metadata=_refinement_metadata("tile_domain_upper_bound", loop, comparison),
    )


def _lower_bound_refinement(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    normalized = _normalize_lower_bound_comparison(comparison)
    if normalized is None:
        return None
    constrained_interval = _expr_interval(normalized.constrained, env, ())
    bound_interval = _expr_interval(normalized.bound, env, ())
    loop_offset = _loop_offset(constrained_interval.hi, loop.target_name)
    if loop_offset is None:
        return None

    new_lo = py_ast.BinOp(left=copy.deepcopy(bound_interval.lo), op=py_ast.Sub(), right=loop_offset)
    correction = 2 if normalized.strict else 1
    new_lo = py_ast.BinOp(left=new_lo, op=py_ast.Add(), right=py_ast.Constant(value=correction))
    return LoopDomainRefinement(
        loop_node_id=loop.node_id,
        new_lo=_maximum_expr(loop.lo, new_lo),
        metadata=_refinement_metadata("tile_domain_lower_bound", loop, comparison),
    )


def _floor_div_equality_refinement(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    if not isinstance(comparison.op, py_ast.Eq):
        return None
    left = _floor_div_parts(comparison.left)
    right = _floor_div_parts(comparison.right)
    if left is None or right is None:
        return None
    left_numerator, left_divisor = left
    right_numerator, right_divisor = right
    if not _expr_structurally_equal(left_divisor, right_divisor):
        return None
    if _contains_tile_vector(left_divisor, env, ()) or loop.target_name in _loaded_names(left_divisor):
        return None

    for constrained, bound in ((left_numerator, right_numerator), (right_numerator, left_numerator)):
        refinement = _floor_div_equality_refinement_for_orientation(
            loop,
            env,
            constrained,
            bound,
            left_divisor,
            comparison,
        )
        if refinement is not None:
            return refinement
    return None


def _floor_div_equality_refinement_for_orientation(
    loop: _RangeLoop,
    env: dict[str, py_ast.expr],
    constrained: py_ast.expr,
    bound: py_ast.expr,
    divisor: py_ast.expr,
    comparison: _Comparison,
) -> LoopDomainRefinement | None:
    constrained_interval = _expr_interval(constrained, env, ())
    bound_interval = _expr_interval(bound, env, ())
    constrained_lo_offset = _loop_offset(constrained_interval.lo, loop.target_name)
    constrained_hi_offset = _loop_offset(constrained_interval.hi, loop.target_name)
    if constrained_lo_offset is None or constrained_hi_offset is None:
        return None
    if loop.target_name in (_loaded_names(bound_interval.lo) | _loaded_names(bound_interval.hi)):
        return None

    block_lo = _floor_div_expr(bound_interval.lo, divisor)
    block_lo = py_ast.BinOp(left=block_lo, op=py_ast.Mult(), right=copy.deepcopy(divisor))
    block_hi = _floor_div_expr(
        py_ast.BinOp(left=copy.deepcopy(bound_interval.hi), op=py_ast.Sub(), right=py_ast.Constant(value=1)),
        divisor,
    )
    block_hi = py_ast.BinOp(
        left=py_ast.BinOp(left=block_hi, op=py_ast.Add(), right=py_ast.Constant(value=1)),
        op=py_ast.Mult(),
        right=copy.deepcopy(divisor),
    )

    lower_candidate = py_ast.BinOp(
        left=copy.deepcopy(block_lo),
        op=py_ast.Sub(),
        right=copy.deepcopy(constrained_hi_offset),
    )
    lower_candidate = py_ast.BinOp(
        left=lower_candidate,
        op=py_ast.Add(),
        right=py_ast.Constant(value=1),
    )
    new_lo = _align_lower_bound_to_loop_step(lower_candidate, loop)

    new_hi = copy.deepcopy(block_hi)
    if not _is_zero(constrained_lo_offset):
        new_hi = py_ast.BinOp(left=new_hi, op=py_ast.Sub(), right=copy.deepcopy(constrained_lo_offset))

    return LoopDomainRefinement(
        loop_node_id=loop.node_id,
        new_lo=_maximum_expr(loop.lo, new_lo),
        new_hi=_minimum_expr(loop.hi, new_hi),
        metadata=_refinement_metadata("tile_domain_floor_div_equality", loop, comparison),
    )


def _merge_refinements(
    lhs: LoopDomainRefinement,
    rhs: LoopDomainRefinement,
) -> LoopDomainRefinement:
    if lhs.loop_node_id != rhs.loop_node_id:
        raise ValueError("cannot merge loop refinements for different loops")
    new_lo = _merge_lo(lhs.new_lo, rhs.new_lo)
    new_hi = _merge_hi(lhs.new_hi, rhs.new_hi)
    metadata = dict(lhs.metadata)
    metadata["merged"] = True
    metadata.setdefault("components", [])
    if isinstance(metadata["components"], list):
        metadata["components"] = [dict(lhs.metadata), dict(rhs.metadata)]
    return LoopDomainRefinement(
        loop_node_id=lhs.loop_node_id,
        new_lo=new_lo,
        new_hi=new_hi,
        new_step=rhs.new_step or lhs.new_step,
        intervals=(),
        metadata=metadata,
    )


def _union_refinements(
    loop: _RangeLoop,
    refinements: list[LoopDomainRefinement],
) -> LoopDomainRefinement | None:
    if not refinements:
        return None
    first = refinements[0]
    if first.loop_node_id != loop.node_id:
        raise ValueError("cannot union loop refinements for different loops")
    if first.new_lo is None and first.new_hi is None:
        return None
    new_lo = copy.deepcopy(first.new_lo)
    new_hi = copy.deepcopy(first.new_hi)
    for refinement in refinements[1:]:
        if refinement.loop_node_id != loop.node_id:
            raise ValueError("cannot union loop refinements for different loops")
        if refinement.new_lo is None and refinement.new_hi is None:
            return None
        new_lo = _union_lo(new_lo, refinement.new_lo)
        new_hi = _union_hi(new_hi, refinement.new_hi)
    metadata = {
        "kind": "tile_domain_union",
        "loop": loop.target_name,
        "components": [dict(refinement.metadata) for refinement in refinements],
    }
    return LoopDomainRefinement(
        loop_node_id=loop.node_id,
        new_lo=new_lo,
        new_hi=new_hi,
        new_step=refinements[-1].new_step,
        intervals=tuple(_refinement_interval(refinement) for refinement in refinements),
        metadata=metadata,
    )


def _refinement_interval(refinement: LoopDomainRefinement) -> LoopDomainInterval:
    return LoopDomainInterval(
        lo=copy.deepcopy(refinement.new_lo),
        hi=copy.deepcopy(refinement.new_hi),
    )


def _merge_lo(lhs: py_ast.expr | None, rhs: py_ast.expr | None) -> py_ast.expr | None:
    if lhs is None:
        return copy.deepcopy(rhs)
    if rhs is None:
        return copy.deepcopy(lhs)
    return _maximum_expr(lhs, rhs)


def _merge_hi(lhs: py_ast.expr | None, rhs: py_ast.expr | None) -> py_ast.expr | None:
    if lhs is None:
        return copy.deepcopy(rhs)
    if rhs is None:
        return copy.deepcopy(lhs)
    return _minimum_expr(lhs, rhs)


def _union_lo(lhs: py_ast.expr | None, rhs: py_ast.expr | None) -> py_ast.expr | None:
    if lhs is None or rhs is None:
        return None
    return _minimum_expr(lhs, rhs)


def _union_hi(lhs: py_ast.expr | None, rhs: py_ast.expr | None) -> py_ast.expr | None:
    if lhs is None or rhs is None:
        return None
    return _maximum_expr(lhs, rhs)


def _refinement_metadata(kind: str, loop: _RangeLoop, comparison: _Comparison) -> dict[str, str]:
    return {
        "kind": kind,
        "loop": loop.target_name,
        "predicate": _unparse(_comparison_expr(comparison)),
    }


def _comparison_expr(comparison: _Comparison) -> py_ast.expr:
    return py_ast.Compare(
        left=copy.deepcopy(comparison.left),
        ops=[copy.deepcopy(comparison.op)],
        comparators=[copy.deepcopy(comparison.right)],
    )


def _normalize_upper_bound_comparison(comparison: _Comparison) -> _BoundComparison | None:
    if isinstance(comparison.op, py_ast.LtE):
        return _BoundComparison(comparison.left, comparison.right)
    if isinstance(comparison.op, py_ast.Lt):
        return _BoundComparison(comparison.left, comparison.right, strict=True)
    if isinstance(comparison.op, py_ast.GtE):
        return _BoundComparison(comparison.right, comparison.left)
    if isinstance(comparison.op, py_ast.Gt):
        return _BoundComparison(comparison.right, comparison.left, strict=True)
    return None


def _normalize_lower_bound_comparison(comparison: _Comparison) -> _BoundComparison | None:
    if isinstance(comparison.op, py_ast.GtE):
        return _BoundComparison(comparison.left, comparison.right)
    if isinstance(comparison.op, py_ast.Gt):
        return _BoundComparison(comparison.left, comparison.right, strict=True)
    if isinstance(comparison.op, py_ast.LtE):
        return _BoundComparison(comparison.right, comparison.left)
    if isinstance(comparison.op, py_ast.Lt):
        return _BoundComparison(comparison.right, comparison.left, strict=True)
    return None


def _floor_div_parts(expr: py_ast.expr) -> tuple[py_ast.expr, py_ast.expr] | None:
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.FloorDiv):
        return expr.left, expr.right
    return None


def _predicate_comparison_clauses(expr: py_ast.expr) -> Iterable[tuple[_Comparison, ...]]:
    clauses = _predicate_comparison_clause_set(expr)
    if clauses is not None:
        yield from clauses


def _predicate_comparison_clause_set(expr: py_ast.expr) -> tuple[tuple[_Comparison, ...], ...] | None:
    if isinstance(expr, py_ast.BoolOp):
        if isinstance(expr.op, py_ast.And):
            clauses: tuple[tuple[_Comparison, ...], ...] = ((),)
            for value in expr.values:
                value_clauses = _predicate_comparison_clause_set(value)
                if value_clauses is None:
                    continue
                clauses = _and_clause_sets(clauses, value_clauses)
            return clauses if clauses != ((),) else None
        if isinstance(expr.op, py_ast.Or):
            clauses: list[tuple[_Comparison, ...]] = []
            for value in expr.values:
                value_clauses = _predicate_comparison_clause_set(value)
                if value_clauses is None:
                    return None
                clauses.extend(value_clauses)
            return tuple(clauses) if clauses else None
    if isinstance(expr, py_ast.BinOp):
        if isinstance(expr.op, py_ast.BitAnd):
            lhs = _predicate_comparison_clause_set(expr.left)
            rhs = _predicate_comparison_clause_set(expr.right)
            if lhs is None:
                return rhs
            if rhs is None:
                return lhs
            return _and_clause_sets(lhs, rhs)
        if isinstance(expr.op, py_ast.BitOr):
            lhs = _predicate_comparison_clause_set(expr.left)
            rhs = _predicate_comparison_clause_set(expr.right)
            if lhs is None or rhs is None:
                return None
            return (*lhs, *rhs)
    comparisons = tuple(_predicate_comparisons(expr))
    if comparisons:
        return (comparisons,)
    return None


def _and_clause_sets(
    lhs: tuple[tuple[_Comparison, ...], ...],
    rhs: tuple[tuple[_Comparison, ...], ...],
) -> tuple[tuple[_Comparison, ...], ...]:
    if not lhs or not rhs:
        return ()
    return tuple(left + right for left in lhs for right in rhs)


def _predicate_comparisons(expr: py_ast.expr) -> Iterable[_Comparison]:
    if isinstance(expr, py_ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        yield _Comparison(expr.left, expr.ops[0], expr.comparators[0])
        return
    if isinstance(expr, py_ast.BoolOp) and isinstance(expr.op, py_ast.And):
        for value in expr.values:
            yield from _predicate_comparisons(value)
        return
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.BitAnd):
        yield from _predicate_comparisons(expr.left)
        yield from _predicate_comparisons(expr.right)


def _comparison_refinement_variants(comparison: _Comparison) -> Iterable[_Comparison]:
    yield comparison
    shifted = _shift_sub_comparison(comparison)
    if shifted is not None:
        yield shifted


def _shift_sub_comparison(comparison: _Comparison) -> _Comparison | None:
    if isinstance(comparison.left, py_ast.BinOp) and isinstance(comparison.left.op, py_ast.Sub):
        subtrahend_op = _invert_subtrahend_compare_op(comparison.op)
        if subtrahend_op is not None:
            return _Comparison(
                comparison.left.right,
                subtrahend_op,
                py_ast.BinOp(
                    left=copy.deepcopy(comparison.left.left),
                    op=py_ast.Sub(),
                    right=copy.deepcopy(comparison.right),
                ),
            )
        return _Comparison(
            comparison.left.left,
            copy.deepcopy(comparison.op),
            py_ast.BinOp(
                left=copy.deepcopy(comparison.right),
                op=py_ast.Add(),
                right=copy.deepcopy(comparison.left.right),
            ),
        )
    if isinstance(comparison.right, py_ast.BinOp) and isinstance(comparison.right.op, py_ast.Sub):
        return _Comparison(
            py_ast.BinOp(
                left=copy.deepcopy(comparison.left),
                op=py_ast.Add(),
                right=copy.deepcopy(comparison.right.right),
            ),
            copy.deepcopy(comparison.op),
            comparison.right.left,
        )
    return None


def _invert_subtrahend_compare_op(op: py_ast.cmpop) -> py_ast.cmpop | None:
    if isinstance(op, py_ast.Lt):
        return py_ast.Gt()
    if isinstance(op, py_ast.LtE):
        return py_ast.GtE()
    if isinstance(op, py_ast.Gt):
        return py_ast.Lt()
    if isinstance(op, py_ast.GtE):
        return py_ast.LtE()
    return None


def _expr_interval(
    expr: py_ast.expr,
    env: dict[str, py_ast.expr],
    resolving: tuple[str, ...],
) -> _TileInterval:
    if isinstance(expr, py_ast.Subscript):
        if isinstance(expr.value, py_ast.Name) and expr.value.id not in env:
            raise UnsupportedTileDomainRefinementError(
                f"unresolved vector tile expression: {expr.value.id}"
            )
        return _expr_interval(expr.value, env, resolving)

    if isinstance(expr, py_ast.Name):
        if expr.id in env and expr.id not in resolving:
            return _expr_interval(env[expr.id], env, (*resolving, expr.id))
        return _scalar_interval(copy.deepcopy(expr))

    if isinstance(expr, py_ast.Call) and _call_name(expr.func) == "tl.arange":
        lo = _call_arg(expr, 0, "start") or py_ast.Constant(value=0)
        hi = _call_arg(expr, 1, "end") or _call_arg(expr, 1, "stop")
        if hi is None:
            raise UnsupportedTileDomainRefinementError("tl.arange without a static stop expression")
        return _TileInterval(copy.deepcopy(lo), copy.deepcopy(hi), is_vector=True)

    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Add):
        left = _expr_interval(expr.left, env, resolving)
        right = _expr_interval(expr.right, env, resolving)
        return _add_intervals(left, right)

    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Sub):
        left = _expr_interval(expr.left, env, resolving)
        right = _expr_interval(expr.right, env, resolving)
        if right.is_vector:
            raise UnsupportedTileDomainRefinementError("subtraction by vector tile interval is unsupported")
        return _TileInterval(
            py_ast.BinOp(left=copy.deepcopy(left.lo), op=py_ast.Sub(), right=copy.deepcopy(right.lo)),
            py_ast.BinOp(left=copy.deepcopy(left.hi), op=py_ast.Sub(), right=copy.deepcopy(right.lo)),
            is_vector=left.is_vector,
        )

    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Mult):
        if _contains_tile_vector(expr, env, resolving):
            raise UnsupportedTileDomainRefinementError("multiplication of vector tile intervals is unsupported")
        return _scalar_interval(copy.deepcopy(expr))

    return _scalar_interval(copy.deepcopy(expr))


def _add_intervals(left: _TileInterval, right: _TileInterval) -> _TileInterval:
    lo = py_ast.BinOp(left=copy.deepcopy(left.lo), op=py_ast.Add(), right=copy.deepcopy(right.lo))
    if left.is_vector and right.is_vector:
        hi = py_ast.BinOp(
            left=py_ast.BinOp(left=copy.deepcopy(left.hi), op=py_ast.Add(), right=copy.deepcopy(right.hi)),
            op=py_ast.Sub(),
            right=py_ast.Constant(value=1),
        )
    elif left.is_vector:
        hi = py_ast.BinOp(left=copy.deepcopy(left.hi), op=py_ast.Add(), right=copy.deepcopy(right.lo))
    elif right.is_vector:
        hi = py_ast.BinOp(left=copy.deepcopy(left.lo), op=py_ast.Add(), right=copy.deepcopy(right.hi))
    else:
        hi = py_ast.BinOp(left=lo, op=py_ast.Add(), right=py_ast.Constant(value=1))
    return _TileInterval(lo, hi, is_vector=left.is_vector or right.is_vector)


def _scalar_interval(expr: py_ast.expr) -> _TileInterval:
    return _TileInterval(
        lo=copy.deepcopy(expr),
        hi=py_ast.BinOp(left=copy.deepcopy(expr), op=py_ast.Add(), right=py_ast.Constant(value=1)),
        is_vector=False,
    )


def _loop_offset(expr: py_ast.expr, loop_target: str) -> py_ast.expr | None:
    if isinstance(expr, py_ast.Name) and expr.id == loop_target:
        return py_ast.Constant(value=0)
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Add):
        left_offset = _loop_offset(expr.left, loop_target)
        if left_offset is not None and loop_target not in _loaded_names(expr.right):
            return _add_expr(left_offset, expr.right)
        right_offset = _loop_offset(expr.right, loop_target)
        if right_offset is not None and loop_target not in _loaded_names(expr.left):
            return _add_expr(expr.left, right_offset)
    if isinstance(expr, py_ast.BinOp) and isinstance(expr.op, py_ast.Sub):
        left_offset = _loop_offset(expr.left, loop_target)
        if left_offset is not None and loop_target not in _loaded_names(expr.right):
            return _sub_expr(left_offset, expr.right)
    return None


def _floor_div_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    return py_ast.BinOp(left=copy.deepcopy(lhs), op=py_ast.FloorDiv(), right=copy.deepcopy(rhs))


def _add_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    if _is_zero(lhs):
        return copy.deepcopy(rhs)
    if _is_zero(rhs):
        return copy.deepcopy(lhs)
    return py_ast.BinOp(left=copy.deepcopy(lhs), op=py_ast.Add(), right=copy.deepcopy(rhs))


def _sub_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    if _is_zero(rhs):
        return copy.deepcopy(lhs)
    return py_ast.BinOp(left=copy.deepcopy(lhs), op=py_ast.Sub(), right=copy.deepcopy(rhs))


def _align_lower_bound_to_loop_step(candidate: py_ast.expr, loop: _RangeLoop) -> py_ast.expr:
    if _is_one(loop.step):
        return copy.deepcopy(candidate)
    relative_candidate = copy.deepcopy(candidate)
    if not _is_zero(loop.lo):
        relative_candidate = py_ast.BinOp(
            left=relative_candidate,
            op=py_ast.Sub(),
            right=copy.deepcopy(loop.lo),
        )
    numerator = py_ast.BinOp(
        left=relative_candidate,
        op=py_ast.Add(),
        right=py_ast.BinOp(
            left=copy.deepcopy(loop.step),
            op=py_ast.Sub(),
            right=py_ast.Constant(value=1),
        ),
    )
    rounded = py_ast.BinOp(
        left=_floor_div_expr(numerator, loop.step),
        op=py_ast.Mult(),
        right=copy.deepcopy(loop.step),
    )
    if _is_zero(loop.lo):
        return rounded
    return py_ast.BinOp(left=copy.deepcopy(loop.lo), op=py_ast.Add(), right=rounded)


def _minimum_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    return py_ast.Call(
        func=_parse_expr("tl.minimum"),
        args=[copy.deepcopy(lhs), copy.deepcopy(rhs)],
        keywords=[],
    )


def _maximum_expr(lhs: py_ast.expr, rhs: py_ast.expr) -> py_ast.expr:
    return py_ast.Call(
        func=_parse_expr("tl.maximum"),
        args=[copy.deepcopy(lhs), copy.deepcopy(rhs)],
        keywords=[],
    )


def _assignment_env_until(statements: list[py_ast.stmt], source_node_id: SourceNodeId) -> dict[str, py_ast.expr]:
    env: dict[str, py_ast.expr] = {}
    found = _collect_assignments_until(statements, source_node_id, env)
    if not found:
        return {}
    return env


def _candidate_environments(
    source_program: SourceProgram,
    function_name: str,
    function_body: list[py_ast.stmt],
    source_node_id: SourceNodeId,
) -> tuple[dict[str, py_ast.expr], ...]:
    local_env = _assignment_env_until(function_body, source_node_id)
    envs = [local_env]
    for parameter_env in _parameter_alias_environments(source_program, function_name):
        envs.append({**parameter_env, **local_env})
    return tuple(envs)


def _parameter_alias_environments(
    source_program: SourceProgram,
    callee_name: str,
) -> tuple[dict[str, py_ast.expr], ...]:
    callee = source_program.functions.get(callee_name)
    if callee is None:
        return ()
    parameter_names = [arg.arg for arg in callee.node.args.args]
    if not parameter_names:
        return ()

    envs: list[dict[str, py_ast.expr]] = []
    seen: set[str] = set()
    for function in source_program.functions.values():
        for env in _collect_call_parameter_envs(function.node.body, callee_name, parameter_names, {}):
            key = "|".join(f"{name}={_unparse(expr)}" for name, expr in sorted(env.items()))
            if key in seen:
                continue
            seen.add(key)
            envs.append(env)
    return tuple(envs)


def _collect_call_parameter_envs(
    statements: list[py_ast.stmt],
    callee_name: str,
    parameter_names: list[str],
    incoming_env: dict[str, py_ast.expr],
) -> Iterable[dict[str, py_ast.expr]]:
    env = dict(incoming_env)
    for stmt in statements:
        for call in (node for node in py_ast.walk(stmt) if isinstance(node, py_ast.Call)):
            if _call_name(call.func) != callee_name:
                continue
            parameter_env: dict[str, py_ast.expr] = {}
            for index, actual in enumerate(call.args):
                if index >= len(parameter_names):
                    continue
                parameter_env[parameter_names[index]] = _expand_tile_aliases(actual, env)
            for keyword in call.keywords:
                if keyword.arg in parameter_names:
                    parameter_env[keyword.arg] = _expand_tile_aliases(keyword.value, env)
            if parameter_env:
                yield parameter_env

        for child_body in _child_statement_bodies(stmt):
            yield from _collect_call_parameter_envs(child_body, callee_name, parameter_names, env)
        _record_assignment(stmt, env)


def _expand_tile_aliases(expr: py_ast.expr, env: dict[str, py_ast.expr]) -> py_ast.expr:
    class Rewriter(py_ast.NodeTransformer):
        def visit_Name(self, node: py_ast.Name):
            if isinstance(node.ctx, py_ast.Load):
                replacement = env.get(node.id)
                if replacement is not None and _contains_tl_arange(replacement):
                    return copy.deepcopy(replacement)
            return node

    result = Rewriter().visit(copy.deepcopy(expr))
    if not isinstance(result, py_ast.expr):
        raise UnsupportedTileDomainRefinementError("tile alias expansion did not produce an expression")
    return result


def _contains_tl_arange(expr: py_ast.AST) -> bool:
    return any(
        isinstance(node, py_ast.Call) and _call_name(node.func) == "tl.arange"
        for node in py_ast.walk(expr)
    )


def _child_statement_bodies(stmt: py_ast.stmt) -> Iterable[list[py_ast.stmt]]:
    if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
        yield stmt.body
        yield stmt.orelse
    elif isinstance(stmt, (py_ast.While, py_ast.If)):
        yield stmt.body
        yield stmt.orelse
    elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
        yield stmt.body
    elif isinstance(stmt, py_ast.Try):
        yield stmt.body
        yield stmt.orelse
        yield stmt.finalbody
        for handler in stmt.handlers:
            yield handler.body


def _scope_names_until(function: py_ast.FunctionDef | py_ast.AsyncFunctionDef, source_node_id: SourceNodeId) -> set[str]:
    names = {arg.arg for arg in function.args.args}
    _collect_scope_names_until(function.body, source_node_id, names)
    names.add("tl")
    return names


def _collect_scope_names_until(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    names: set[str],
) -> bool:
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return True
        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            for name in _target_names(stmt.target):
                names.add(name)
            if _collect_scope_names_until(stmt.body, source_node_id, names):
                return True
            if _collect_scope_names_until(stmt.orelse, source_node_id, names):
                return True
        elif isinstance(stmt, (py_ast.While, py_ast.If)):
            if _collect_scope_names_until(stmt.body, source_node_id, names):
                return True
            if _collect_scope_names_until(stmt.orelse, source_node_id, names):
                return True
        elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            if _collect_scope_names_until(stmt.body, source_node_id, names):
                return True
        elif isinstance(stmt, py_ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                if _collect_scope_names_until(body, source_node_id, names):
                    return True
        for name in _assigned_names(stmt):
            names.add(name)
    return False


def _refinement_is_in_scope(refinement: LoopDomainRefinement, scope_names: set[str]) -> bool:
    expressions = [refinement.new_lo, refinement.new_hi, refinement.new_step]
    expressions.extend(expr for interval in refinement.intervals for expr in (interval.lo, interval.hi))
    for expr in expressions:
        if expr is not None and not _loaded_names(expr) <= scope_names:
            return False
    return True


def _assigned_names(stmt: py_ast.stmt) -> list[str]:
    if isinstance(stmt, py_ast.Assign):
        return [name for target in stmt.targets for name in _target_names(target)]
    if isinstance(stmt, py_ast.AnnAssign):
        return _target_names(stmt.target)
    if isinstance(stmt, py_ast.AugAssign):
        return _target_names(stmt.target)
    return []


def _collect_assignments_until(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    env: dict[str, py_ast.expr],
) -> bool:
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return True
        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            if _collect_child_assignments_until(stmt.body, source_node_id, env):
                return True
            if _collect_child_assignments_until(stmt.orelse, source_node_id, env):
                return True
        elif isinstance(stmt, (py_ast.While, py_ast.If)):
            if _collect_child_assignments_until(stmt.body, source_node_id, env):
                return True
            if _collect_child_assignments_until(stmt.orelse, source_node_id, env):
                return True
        elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            if _collect_child_assignments_until(stmt.body, source_node_id, env):
                return True
        elif isinstance(stmt, py_ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                if _collect_child_assignments_until(body, source_node_id, env):
                    return True
        _record_assignment(stmt, env)
    return False


def _collect_child_assignments_until(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    env: dict[str, py_ast.expr],
) -> bool:
    child_env = dict(env)
    if not _collect_assignments_until(statements, source_node_id, child_env):
        return False
    env.clear()
    env.update(child_env)
    return True


def _record_assignment(stmt: py_ast.stmt, env: dict[str, py_ast.expr]) -> None:
    if isinstance(stmt, py_ast.Assign):
        value = stmt.value
        targets = stmt.targets
    elif isinstance(stmt, py_ast.AnnAssign) and stmt.value is not None:
        value = stmt.value
        targets = [stmt.target]
    else:
        return
    for target in targets:
        for name in _target_names(target):
            env[name] = copy.deepcopy(value)


def _enclosing_range_loops(
    statements: list[py_ast.stmt],
    source_node_id: SourceNodeId,
    incoming: tuple[_RangeLoop, ...],
) -> tuple[_RangeLoop, ...]:
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return incoming
        if isinstance(stmt, (py_ast.For, py_ast.AsyncFor)):
            loop = _range_loop(stmt)
            body_incoming = incoming + ((loop,) if loop is not None else ())
            found = _enclosing_range_loops(stmt.body, source_node_id, body_incoming)
            if found:
                return found
            found = _enclosing_range_loops(stmt.orelse, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, (py_ast.While, py_ast.If)):
            found = _enclosing_range_loops(stmt.body, source_node_id, incoming)
            if found:
                return found
            found = _enclosing_range_loops(stmt.orelse, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, (py_ast.With, py_ast.AsyncWith)):
            found = _enclosing_range_loops(stmt.body, source_node_id, incoming)
            if found:
                return found
        elif isinstance(stmt, py_ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                found = _enclosing_range_loops(body, source_node_id, incoming)
                if found:
                    return found
    return ()


def _range_loop(stmt: py_ast.For | py_ast.AsyncFor) -> _RangeLoop | None:
    node_id = get_source_node_id(stmt)
    if node_id is None:
        return None
    if not isinstance(stmt.target, py_ast.Name):
        return None
    if not isinstance(stmt.iter, py_ast.Call) or _call_name(stmt.iter.func) not in {"tl.range", "range"}:
        return None
    args = list(stmt.iter.args)
    if not args:
        return None
    if len(args) == 1:
        lo = py_ast.Constant(value=0)
        hi = args[0]
    else:
        lo = args[0]
        hi = args[1]
    step = args[2] if len(args) >= 3 else _call_arg(stmt.iter, 2, "step") or py_ast.Constant(value=1)
    return _RangeLoop(
        node_id=node_id,
        target_name=stmt.target.id,
        lo=copy.deepcopy(lo),
        hi=copy.deepcopy(hi),
        step=copy.deepcopy(step),
    )


def _contains_tile_vector(
    expr: py_ast.expr,
    env: dict[str, py_ast.expr],
    resolving: tuple[str, ...],
) -> bool:
    for node in py_ast.walk(expr):
        if isinstance(node, py_ast.Call) and _call_name(node.func) == "tl.arange":
            return True
        if isinstance(node, py_ast.Name) and node.id in env and node.id not in resolving:
            try:
                if _expr_interval(env[node.id], env, (*resolving, node.id)).is_vector:
                    return True
            except UnsupportedTileDomainRefinementError:
                return True
    return False


def _call_arg(call: py_ast.Call, position: int, keyword_name: str) -> py_ast.expr | None:
    if len(call.args) > position:
        return call.args[position]
    for keyword in call.keywords:
        if keyword.arg == keyword_name:
            return keyword.value
    return None


def _target_names(target: py_ast.AST) -> list[str]:
    if isinstance(target, py_ast.Name):
        return [target.id]
    if isinstance(target, (py_ast.Tuple, py_ast.List)):
        return [name for item in target.elts for name in _target_names(item)]
    return []


def _loaded_names(expr: py_ast.AST) -> set[str]:
    return {node.id for node in py_ast.walk(expr) if isinstance(node, py_ast.Name) and isinstance(node.ctx, py_ast.Load)}


def _is_name(expr: py_ast.expr, name: str) -> bool:
    return isinstance(expr, py_ast.Name) and expr.id == name


def _is_zero(expr: py_ast.expr) -> bool:
    return isinstance(expr, py_ast.Constant) and expr.value == 0


def _is_one(expr: py_ast.expr) -> bool:
    return isinstance(expr, py_ast.Constant) and expr.value == 1


def _expr_structurally_equal(lhs: py_ast.expr, rhs: py_ast.expr) -> bool:
    return py_ast.dump(lhs, include_attributes=False) == py_ast.dump(rhs, include_attributes=False)


def _call_name(node: py_ast.AST) -> str | None:
    if isinstance(node, py_ast.Name):
        return node.id
    if isinstance(node, py_ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _parse_expr(source: str) -> py_ast.expr:
    return py_ast.parse(source, mode="eval").body


def _unparse(node: py_ast.AST) -> str:
    return py_ast.unparse(py_ast.fix_missing_locations(copy.deepcopy(node)))
