"""Support analysis over LoopBody-derived delta expressions."""
from __future__ import annotations

import math

from kernmorph.delta_semantics import DeltaExpr


def _and(a, b):
    if _complements(a, b):
        return False
    if a is False or b is False:
        return False
    if a is True:
        return b
    if b is True or a == b:
        return a
    return DeltaExpr("logical_and", (a, b))


def _or(a, b):
    if _complements(a, b):
        return True
    if a is True or b is True:
        return True
    if a is False:
        return b
    if b is False or a == b:
        return a
    return DeltaExpr("logical_or", (a, b))


def _complements(a, b):
    return (isinstance(a, DeltaExpr) and a.op == "logical_not" and a.args == (b,)) or (
        isinstance(b, DeltaExpr) and b.op == "logical_not" and b.args == (a,)
    )


def _not(a):
    if isinstance(a, bool):
        return not a
    if isinstance(a, DeltaExpr) and a.op == "logical_not":
        return a.args[0]
    return DeltaExpr("logical_not", (a,))


def nonzero_support(value: DeltaExpr | object, *, finite_math: bool) -> DeltaExpr | bool:
    """Necessary predicate for a nonzero result; True means no restriction.

    Finite arithmetic (including intermediate results) and unobservable signed
    zero are explicit preconditions. A finite witness does not prove them.
    Passing finite_math=False disables this analysis; it does not establish
    strict IEEE guarantees for the rest of the compiler.
    """
    if not finite_math:
        return True
    if isinstance(value, (int, float)):
        return value != 0
    if not isinstance(value, DeltaExpr):
        return True
    op, args = value.op, value.args
    if op == "where":
        p, yes, no = args
        return _or(_and(p, nonzero_support(yes, finite_math=True)),
                   _and(_not(p), nonzero_support(no, finite_math=True)))
    if op in {"neg", "abs", "relu", "tanh", "erf", "to_dtype"}:
        return nonzero_support(args[0], finite_math=True)
    if op in {"add", "sub", "maximum", "minimum"}:
        return _or(*(nonzero_support(a, finite_math=True) for a in args))
    if op == "mul":
        if any(isinstance(a, float) and not math.isfinite(a) for a in args):
            return True
        return _and(*(nonzero_support(a, finite_math=True) for a in args))
    if op == "truediv" and isinstance(args[1], (int, float)):
        if math.isfinite(args[1]) and args[1] != 0:
            return nonzero_support(args[0], finite_math=True)
    # exp/sigmoid/nonzero bias/unknown denominators must not inherit a mask.
    return True
