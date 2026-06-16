import pytest

from kernmorph.delta_semantics import UnsupportedDeltaSemanticsError, compile_loop_body_delta
from kernmorph.inductor_bridge import InductorExpr, InductorLoopBody


def test_compile_loop_body_delta_preserves_generic_expression_tree():
    loop_body = _causal_loop_body()

    delta = compile_loop_body_delta(loop_body)

    assert delta.store_buffer == "buf0"
    assert delta.value.op == "where"
    assert delta.value.args[0].op == "logical_not"
    assert delta.value.args[0].args[0].op == "le"
    assert delta.value.args[1] == float("-inf")
    assert delta.value.args[2].op == "load"
    assert delta.value.args[2].args[0] == "arg0_1"


def test_compile_loop_body_delta_raises_for_unimplemented_op():
    loop_body = InductorLoopBody(
        var_ranges={"p0": "4"},
        index_defs={"index0": "p0"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("p0",)),
        store_value=InductorExpr("unsupported_op", ()),
    )

    with pytest.raises(UnsupportedDeltaSemanticsError, match="unsupported Inductor delta op"):
        compile_loop_body_delta(loop_body)


def _causal_loop_body() -> InductorLoopBody:
    key = InductorExpr("index", ("p2",))
    query = InductorExpr("index", ("p1",))
    valid = InductorExpr("le", (key, query))
    masked = InductorExpr(
        "where",
        (
            InductorExpr("logical_not", (valid,)),
            InductorExpr("constant", (float("-inf"),)),
            InductorExpr("load", ("arg0_1", InductorExpr("index", ("256*p0 + 16*p1 + p2",)))),
        ),
    )
    return InductorLoopBody(
        var_ranges={"p0": "2", "p1": "16", "p2": "16"},
        index_defs={"index0": "p2", "index1": "p1", "index2": "256*p0 + 16*p1 + p2"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("256*p0 + 16*p1 + p2",)),
        store_value=masked,
    )
