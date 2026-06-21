import ast

import pytest

from kernmorph.delta_semantics import UnsupportedDeltaSemanticsError, compile_loop_body_delta
from kernmorph.inductor_bridge import InductorExpr, InductorLoopBody
from kernmorph.scalars import ScalarBinding, ScalarEnvironment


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


def test_compile_loop_body_delta_accepts_inductor_bitwise_boolean_ops():
    p0 = InductorExpr("index", ("p0",))
    p1 = InductorExpr("index", ("p1",))
    left = InductorExpr("le", (p0, p1))
    right = InductorExpr("lt", (p1, InductorExpr("constant", (4,))))
    loop_body = InductorLoopBody(
        var_ranges={"p0": "8", "p1": "8"},
        index_defs={"index0": "p0", "index1": "p1"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("8*p0 + p1",)),
        store_value=InductorExpr(
            "where",
            (
                InductorExpr("bitwise_or", (InductorExpr("bitwise_and", (left, right)), left)),
                InductorExpr("load", ("arg0_1", InductorExpr("index", ("8*p0 + p1",)))),
                InductorExpr("constant", (float("-inf"),)),
            ),
        ),
    )

    delta = compile_loop_body_delta(loop_body)

    assert delta.value.op == "where"
    assert delta.value.args[0].op == "bitwise_or"
    assert delta.value.args[0].args[0].op == "bitwise_and"


def test_compile_loop_body_delta_reifies_known_scalar_constants():
    env = ScalarEnvironment(
        (
            ScalarBinding(
                name="__km_scalar_params_mask_prefix_length",
                value=4,
                source_expr=ast.parse("params['mask']['prefix_length']", mode="eval").body,
                source="params.mask.prefix_length",
            ),
        )
    )
    loop_body = InductorLoopBody(
        var_ranges={"p0": "8"},
        index_defs={"index0": "p0"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("p0",)),
        store_value=InductorExpr(
            "lt",
            (
                InductorExpr("index", ("p0",)),
                InductorExpr("constant", (4,)),
            ),
        ),
    )

    delta = compile_loop_body_delta(loop_body, env)

    assert delta.value.op == "lt"
    assert delta.value.args[1].op == "scalar"
    assert delta.value.args[1].args == ("__km_scalar_params_mask_prefix_length",)


def test_compile_loop_body_delta_prefers_task_parameter_over_equal_shape_constant():
    env = ScalarEnvironment(
        (
            ScalarBinding(
                name="__km_scalar_seq_len",
                value=128,
                source_expr=ast.parse("int(q.shape[2])", mode="eval").body,
                source="shape.seq_len",
            ),
            ScalarBinding(
                name="__km_scalar_params_seq_len",
                value=128,
                source_expr=ast.parse("params['seq_len']", mode="eval").body,
                source="params.seq_len",
            ),
            ScalarBinding(
                name="__km_scalar_params_mask_block_size",
                value=128,
                source_expr=ast.parse("params['mask']['block_size']", mode="eval").body,
                source="params.mask.block_size",
            ),
        )
    )
    loop_body = InductorLoopBody(
        var_ranges={"p0": "8"},
        index_defs={"index0": "p0"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("p0",)),
        store_value=InductorExpr("constant", (128,)),
    )

    delta = compile_loop_body_delta(loop_body, env)

    assert delta.value.op == "scalar"
    assert delta.value.args == ("__km_scalar_params_mask_block_size",)


def test_compile_loop_body_delta_uses_named_shape_when_only_bookkeeping_params_match():
    env = ScalarEnvironment(
        (
            ScalarBinding(
                name="__km_scalar_seq_len",
                value=128,
                source_expr=ast.parse("int(q.shape[2])", mode="eval").body,
                source="shape.seq_len",
            ),
            ScalarBinding(
                name="__km_scalar_q_dim_2",
                value=128,
                source_expr=ast.parse("int(q.shape[2])", mode="eval").body,
                source="shape.q.2",
            ),
            ScalarBinding(
                name="__km_scalar_params_seq_len",
                value=128,
                source_expr=ast.parse("params['seq_len']", mode="eval").body,
                source="params.seq_len",
            ),
        )
    )
    loop_body = InductorLoopBody(
        var_ranges={"p0": "8"},
        index_defs={"index0": "p0"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("p0",)),
        store_value=InductorExpr("constant", (128,)),
    )

    delta = compile_loop_body_delta(loop_body, env)

    assert delta.value.op == "scalar"
    assert delta.value.args == ("__km_scalar_seq_len",)


def test_compile_loop_body_delta_parses_composite_index_expressions():
    loop_body = InductorLoopBody(
        var_ranges={"p0": "8", "p1": "8"},
        index_defs={"index0": "p0", "index1": "p1"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("8*p0 + p1",)),
        store_value=InductorExpr(
            "lt",
            (
                InductorExpr("index", ("p0 - p1",)),
                InductorExpr("constant", (4,)),
            ),
        ),
    )

    delta = compile_loop_body_delta(loop_body)

    assert delta.value.op == "lt"
    assert delta.value.args[0].op == "sub"
    assert delta.value.args[0].args[0].op == "index"
    assert delta.value.args[0].args[0].args == ("p0",)
    assert delta.value.args[0].args[1].op == "index"
    assert delta.value.args[0].args[1].args == ("p1",)


def test_compile_loop_body_delta_accepts_unary_math_ops():
    for op in ("tanh", "sigmoid", "exp", "relu"):
        loop_body = InductorLoopBody(
            var_ranges={"p0": "8"},
            index_defs={"index0": "p0"},
            store_buffer="buf0",
            store_index=InductorExpr("index", ("p0",)),
            store_value=InductorExpr(
                op,
                (
                    InductorExpr("mul", (InductorExpr("load", ("arg0_1", InductorExpr("index", ("p0",)))), InductorExpr("constant", (0.5,)))),
                ),
            ),
        )

        delta = compile_loop_body_delta(loop_body)

        assert delta.value.op == op
        assert delta.value.args[0].op == "mul"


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
