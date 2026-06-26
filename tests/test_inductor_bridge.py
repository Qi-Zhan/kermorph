from unittest.mock import patch

import pytest
import torch
from torch._inductor import config
from torch._inductor.loop_body import LoopBody
from torch._inductor.virtualized import V

from kernmorph import inductor_bridge
from kernmorph.inductor_bridge import InductorBridgeError, InductorLoopBody, loop_body_from_inductor_object


class _SizeVars:
    def simplify_with_ranges(self, expr, var_ranges):
        return expr


class _Graph:
    sizevars = _SizeVars()


def test_loop_body_object_capture():
    def body(index):
        p0, p1 = index
        keep = V.ops.index_expr(p1, torch.int64) <= V.ops.index_expr(p0, torch.int64)
        value = V.ops.load("arg0_1", 8 * p0 + p1)
        masked = V.ops.where(~keep, V.ops.constant(float("-inf"), torch.float32), value)
        return V.ops.store("buf0", 8 * p0 + p1, masked)

    # Build the same object shape Inductor produces without parsing generated source.
    import sympy

    p0, p1 = sympy.symbols("p0 p1")
    with patch.object(config, "constant_and_index_propagation", False):
        with V.set_graph_handler(_Graph()):
            loop = LoopBody(body, ((p0, p1),), {p0: 8, p1: 8}, (p0, p1), ())
    captured = loop_body_from_inductor_object(loop)

    assert captured.var_ranges == {"p0": "8", "p1": "8"}
    assert captured.index_defs["index0"] == "p1"
    assert captured.index_defs["index1"] == "p0"
    assert captured.store_buffer == "buf0"
    assert captured.store_value.op == "where"


def test_multiple_loop_bodies_select_final_pointwise_store():
    first = _minimal_loop_body("buf0")
    second = _minimal_loop_body("buf1")

    selected = inductor_bridge._select_final_pointwise_loop_body((first, second))

    assert selected is second


def test_loop_body_selection_requires_pointwise_store():
    reduction = _minimal_loop_body("buf0", store_kind="store_reduction")

    with pytest.raises(InductorBridgeError, match="pointwise LoopBody"):
        inductor_bridge._select_final_pointwise_loop_body((reduction,))


def _minimal_loop_body(store_buffer: str, store_kind: str = "store") -> InductorLoopBody:
    return InductorLoopBody(
        var_ranges={},
        index_defs={},
        store_buffer=store_buffer,
        store_index=0,
        store_value=0,
        store_kind=store_kind,
    )
