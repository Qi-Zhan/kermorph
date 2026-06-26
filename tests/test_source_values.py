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


def test_source_value_graph_enumerates_kernel_expression_slots(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    valid = offsets < n
    left_offsets = offsets - 1
    left = tl.load(x + left_offsets, mask=valid, other=0.0)
    tl.store(out + offsets, left, mask=valid)
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    graph = build_source_value_graph(source_program)

    rendered = {
        ast.unparse(ast.fix_missing_locations(slot.value_expr))
        for slot in graph.expression_slots_for_function("_kernel")
        if slot.value_expr is not None
    }

    assert "offsets - 1" in rendered
    assert "x + left_offsets" in rendered
    assert "out + offsets" in rendered
    assert "left" in rendered
    assert "tl.store(out + offsets, left, mask=valid)" not in rendered


def test_source_value_graph_enumerates_loop_value_flow_edges(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, b, out, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start_k in range(0, K, BLOCK_K):
        k_idx = start_k + offs_k
        lhs = tl.load(a + offs_m[:, None] * K + k_idx[None, :])
        rhs = tl.load(b + k_idx[:, None] * N + offs_n[None, :])
        acc += tl.dot(lhs, rhs)
    tl.store(out + offs_m[:, None] * N + offs_n[None, :], acc)


def run_kernmorph_source(a, b, params):
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    _kernel[(1, 1)](a, b, out, M, K, N, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
    return out
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    graph = build_source_value_graph(source_program)

    flows = tuple(graph.kernel_loop_value_flows())

    assert len(flows) == 1
    rendered_inputs = {
        ast.unparse(ast.fix_missing_locations(edge.slot.value_expr))
        for edge in flows[0].input_edges
    }
    rendered_output_axes = {
        ast.unparse(ast.fix_missing_locations(expr))
        for expr in flows[0].output_edge.axis_exprs
    }
    assert rendered_inputs == {"lhs", "rhs"}
    assert "offs_m[:, None]" in rendered_output_axes
    assert "offs_n[None, :]" in rendered_output_axes
    assert flows[0].output_edge.placement == "before_consumer"


def test_source_value_graph_enumerates_assign_form_tiled_gemm_flow(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, b, scale, out, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start_k in range(0, K, BLOCK_K):
        k_idx = start_k + offs_k
        lhs = tl.load(a_ptrs, mask=k_idx[None, :] < K, other=0.0)
        rhs = tl.load(b_ptrs, mask=k_idx[:, None] < K, other=0.0)
        acc = tl.dot(lhs, rhs, acc=acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    acc = acc * scale[None, :]
    out_ptrs = out + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc, mask=out_mask)


def run_kernmorph_source(a, b, scale, params):
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    _kernel[(1, 1)](a, b, scale, out, M, K, N, BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
    return out
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    graph = build_source_value_graph(source_program)

    flows = tuple(graph.kernel_loop_value_flows())

    assert len(flows) == 1
    rendered_inputs = {
        ast.unparse(ast.fix_missing_locations(edge.slot.value_expr))
        for edge in flows[0].input_edges
    }
    rendered_output_axes = {
        ast.unparse(ast.fix_missing_locations(expr))
        for expr in flows[0].output_edge.axis_exprs
    }
    rendered_output_masks = {
        ast.unparse(ast.fix_missing_locations(expr))
        for expr in flows[0].output_edge.axis_masks
    }
    assert rendered_inputs == {"lhs", "rhs"}
    assert "offs_m[:, None]" in rendered_output_axes
    assert "offs_n[None, :]" in rendered_output_axes
    assert "(offs_m[:, None] < M) & (offs_n[None, :] < N)" in rendered_output_masks
    assert all(edge.slot.consumer_node_id is not None for edge in flows[0].input_edges)
