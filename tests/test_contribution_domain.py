import math
import pytest

from kernmorph.contribution_domain import nonzero_support
from kernmorph.delta_semantics import DeltaExpr as E

P = E("le", (E("index", ("j",)), E("index", ("i",))))
Q = E("lt", (E("index", ("j",)), E("scalar", ("limit",))))
X = E("load", ("data", E("index", ("j",))))


def mask(p=P, value=X):
    return E("where", (p, value, 0.0))


@pytest.mark.parametrize("transform", ["relu", "sigmoid", "tanh", "exp"])
def test_outer_mask_support_ignores_transform_identity(transform):
    value = E("mul", (mask(value=E(transform, (X,))), E("scalar", ("scale",))))
    assert nonzero_support(value, finite_math=True) == P


def test_union_condition_and_addition_union_are_preserved():
    union = E("logical_or", (Q, P))
    assert nonzero_support(mask(union), finite_math=True) == union
    assert nonzero_support(E("add", (mask(P), mask(Q))), finite_math=True) == E("logical_or", (P, Q))


def test_multiplication_intersects_support():
    assert nonzero_support(E("mul", (mask(P), mask(Q))), finite_math=True) == E("logical_and", (P, Q))


def test_nonzero_branches_and_complementary_support_do_not_add_domains():
    assert nonzero_support(E("where", (P, X, -float("inf"))), finite_math=True) is True
    assert nonzero_support(E("add", (mask(P), mask(E("logical_not", (P,))))), finite_math=True) is True


@pytest.mark.parametrize("op", ["sigmoid", "exp", "unknown"])
def test_nonzero_transform_does_not_inherit_inner_mask(op):
    assert nonzero_support(E(op, (mask(),)), finite_math=True) is True


def test_nonzero_bias_and_unknown_divisor_cannot_shrink():
    assert nonzero_support(E("add", (mask(), 1.0)), finite_math=True) is True
    assert nonzero_support(E("truediv", (mask(), X)), finite_math=True) is True
    assert nonzero_support(E("truediv", (mask(), 0.0)), finite_math=True) is True
    assert nonzero_support(E("truediv", (mask(), 4.0)), finite_math=True) == P


def test_nonfinite_and_strict_ieee_do_not_use_zero_annihilator():
    assert nonzero_support(mask(), finite_math=False) is True
    for scalar in [float("inf"), float("nan"), -float("inf")]:
        assert nonzero_support(E("mul", (mask(), scalar)), finite_math=True) is True


def _eval(v, env):
    if not isinstance(v, E):
        return v
    if v.op in {"index", "scalar"}:
        return env[v.args[0]]
    if v.op == "load":
        return env["x"]
    args = [_eval(a, env) for a in v.args]
    ops = {
        "where": lambda p,a,b: a if p else b,
        "logical_and": lambda a,b: a and b,
        "logical_or": lambda a,b: a or b,
        "logical_not": lambda a: not a,
        "le": lambda a,b: a <= b,
        "lt": lambda a,b: a < b,
        "add": lambda a,b: a+b,
        "sub": lambda a,b: a-b,
        "mul": lambda a,b: a*b,
        "truediv": lambda a,b: a/b,
        "sigmoid": lambda a: 1/(1+math.exp(-a)),
        "relu": lambda a: max(0,a),
        "tanh": math.tanh,
        "exp": math.exp,
        "maximum": max,
        "minimum": min,
    }
    return ops[v.op](*args)


def test_support_implication_exhaustively_for_composed_finite_expressions():
    expressions = [mask(), mask(Q), mask(E("logical_or", (P,Q))), E("sigmoid", (mask(),))]
    for op in ["add", "sub", "mul", "maximum", "minimum"]:
        expressions.append(E(op, (mask(), mask(Q))))
    expressions.extend([E("mul", (mask(), E("scalar", ("scale",)))), E("truediv", (mask(), 4.0))])
    for value in expressions:
        support=nonzero_support(value, finite_math=True)
        for i in range(7):
            for j in range(7):
                for x in [-3.0, 0.0, 2.0]:
                    env=dict(i=i,j=j,x=x,limit=3,scale=0.25)
                    if not _eval(support,env):
                        assert _eval(value,env)==0.0
