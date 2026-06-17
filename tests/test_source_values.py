from __future__ import annotations

import ast

from kernmorph.source_ir import parse_source_program
from kernmorph.source_values import build_source_value_graph


def test_source_value_graph_records_caller_parameter_versions(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _inner(q, k, qk_scale, BLOCK: tl.constexpr):
    qk = tl.dot(q, k)
    tmp = qk * qk_scale
    return tmp


@triton.jit
def _outer(q, k, sm_scale, BLOCK: tl.constexpr):
    qk_scale = sm_scale
    qk_scale *= 1.44269504
    return _inner(q, k, qk_scale, BLOCK)
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    graph = build_source_value_graph(source_program)

    values = graph.argument_values_for_function("_inner")["qk_scale"]
    rendered = {
        ast.unparse(ast.fix_missing_locations(value.caller_expr))
        for value in values
    }

    assert "sm_scale" in rendered
    assert "sm_scale * 1.44269504" in rendered


def test_source_value_graph_records_direct_call_actual(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _inner(q, k, qk_scale, BLOCK: tl.constexpr):
    qk = tl.dot(q, k)
    tmp = qk * qk_scale
    return tmp


@triton.jit
def _outer(q, k, sm_scale, BLOCK: tl.constexpr):
    return _inner(q, k, sm_scale, BLOCK)
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    graph = build_source_value_graph(source_program)

    values = graph.argument_values_for_function("_inner")["qk_scale"]
    rendered = {
        ast.unparse(ast.fix_missing_locations(value.caller_expr))
        for value in values
    }

    assert "sm_scale" in rendered
