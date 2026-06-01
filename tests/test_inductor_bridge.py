import torch
from unittest.mock import patch

from torch._inductor import config
from torch._inductor.loop_body import LoopBody
from torch._inductor.virtualized import V

from kernmorph.inductor_bridge import loop_body_from_inductor_object
from kernmorph.patch_synthesis import retarget_score_tile_patch


class _SizeVars:
    def simplify_with_ranges(self, expr, var_ranges):
        return expr


class _Graph:
    sizevars = _SizeVars()


def test_loop_body_object_and_retarget_causal_patch():
    def body(index):
        p0, p1 = index
        keep = V.ops.index_expr(p1, torch.int64) <= V.ops.index_expr(p0, torch.int64)
        value = V.ops.load("arg0_1", 8 * p0 + p1)
        masked = V.ops.where(~keep, V.ops.constant(float("-inf"), torch.float32), value)
        return V.ops.store("buf0", 8 * p0 + p1, masked)

    # Build the same object shape Inductor produces without parsing its debug text.
    import sympy

    p0, p1 = sympy.symbols("p0 p1")
    with patch.object(config, "constant_and_index_propagation", False):
        with V.set_graph_handler(_Graph()):
            loop = LoopBody(body, ((p0, p1),), {p0: 8, p1: 8}, (p0, p1), ())
    captured = loop_body_from_inductor_object(loop)

    assert captured.var_ranges == {"p0": "8", "p1": "8"}
    assert captured.index_defs["index0"] == "p1"
    assert captured.index_defs["index1"] == "p0"

    triton_patch = retarget_score_tile_patch(captured, target_variable="qk")

    assert triton_patch == (
        "qk = tl.where(start_n + offs_n[None, :] <= offs_m[:, None], qk, -float(\"inf\"))"
    )
