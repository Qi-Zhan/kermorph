import ast

from kernmorph.source_ir import parse_source_program
from kernmorph.tile_domain import infer_loop_domain_refinements


def test_tile_domain_infers_upper_bound_from_vector_comparison(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse("block_start + col_offsets[None, :] <= row_offsets[:, None]", mode="eval").body,
    )

    assert len(refinements) == 1
    assert refinements[0].new_lo is None
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.minimum(64, start_m * BLOCK_M + BLOCK_M)"
    )


def test_tile_domain_merges_lower_and_upper_bounds_for_same_loop(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "(block_start + col_offsets[None, :] <= row_offsets[:, None]) "
            "& (block_start + col_offsets[None, :] >= row_offsets[:, None] - WINDOW)",
            mode="eval",
        ).body,
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_lo)) == (
        "tl.maximum(0, start_m * BLOCK_M + 0 - WINDOW - BLOCK_N + 1)"
    )
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.minimum(64, start_m * BLOCK_M + BLOCK_M)"
    )


def test_tile_domain_infers_lower_bound_from_shifted_difference(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "row_offsets[:, None] - (block_start + col_offsets[None, :]) < WINDOW",
            mode="eval",
        ).body,
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_lo)) == (
        "tl.maximum(0, start_m * BLOCK_M + 0 - WINDOW - BLOCK_N + 2)"
    )
    assert refinements[0].new_hi is None


def test_tile_domain_unions_or_branch_bounds(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "((block_start + col_offsets[None, :] <= row_offsets[:, None]) "
            "& (row_offsets[:, None] - (block_start + col_offsets[None, :]) < WINDOW)) "
            "| (block_start + col_offsets[None, :] < GLOBAL)",
            mode="eval",
        ).body,
        extra_scope_names={"GLOBAL"},
    )

    assert len(refinements) == 1
    assert refinements[0].new_lo is None
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.maximum(tl.minimum(64, start_m * BLOCK_M + BLOCK_M), "
        "tl.minimum(64, GLOBAL + 1 - 1))"
    )
    assert len(refinements[0].intervals) == 2
    assert ast.unparse(ast.fix_missing_locations(refinements[0].intervals[0].hi)) == (
        "tl.minimum(64, start_m * BLOCK_M + BLOCK_M)"
    )
    assert ast.unparse(ast.fix_missing_locations(refinements[0].intervals[1].hi)) == (
        "tl.minimum(64, GLOBAL + 1 - 1)"
    )


def test_tile_domain_does_not_shrink_or_with_unknown_branch(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "(block_start + col_offsets[None, :] <= row_offsets[:, None]) | UNKNOWN_MASK",
            mode="eval",
        ).body,
    )

    assert refinements == ()


def test_tile_domain_infers_floor_div_equality_bounds(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "(block_start + col_offsets[None, :]) // BLOCK_SIZE "
            "== row_offsets[:, None] // BLOCK_SIZE",
            mode="eval",
        ).body,
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_lo)) == (
        "tl.maximum(0, ((start_m * BLOCK_M + 0) // BLOCK_SIZE * BLOCK_SIZE - BLOCK_N + 1 "
        "+ (BLOCK_N - 1)) // BLOCK_N * BLOCK_N)"
    )
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.minimum(64, ((start_m * BLOCK_M + BLOCK_M - 1) // BLOCK_SIZE + 1) * BLOCK_SIZE)"
    )


def test_tile_domain_accepts_extra_scope_names_for_forwarded_kernel_args(tmp_path):
    source_program, qk_id = _make_tiled_source_without_block_size_param(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "(block_start + col_offsets[None, :]) // BLOCK_SIZE "
            "== row_offsets[:, None] // BLOCK_SIZE",
            mode="eval",
        ).body,
        extra_scope_names={"BLOCK_SIZE"},
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_lo)) == (
        "tl.maximum(0, ((start_m * BLOCK_M + 0) // BLOCK_SIZE * BLOCK_SIZE - BLOCK_N + 1 "
        "+ (BLOCK_N - 1)) // BLOCK_N * BLOCK_N)"
    )


def test_tile_domain_merges_floor_div_equality_with_causal_upper_bound(tmp_path):
    source_program, qk_id = _make_tiled_source(tmp_path)

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse(
            "((block_start + col_offsets[None, :]) // BLOCK_SIZE "
            "== row_offsets[:, None] // BLOCK_SIZE) "
            "& (block_start + col_offsets[None, :] <= row_offsets[:, None])",
            mode="eval",
        ).body,
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_lo)) == (
        "tl.maximum(0, ((start_m * BLOCK_M + 0) // BLOCK_SIZE * BLOCK_SIZE - BLOCK_N + 1 "
        "+ (BLOCK_N - 1)) // BLOCK_N * BLOCK_N)"
    )
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.minimum(tl.minimum(64, ((start_m * BLOCK_M + BLOCK_M - 1) // BLOCK_SIZE + 1) "
        "* BLOCK_SIZE), tl.minimum(64, start_m * BLOCK_M + BLOCK_M))"
    )


def test_tile_domain_follows_tile_vector_arguments_from_caller(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _inner(q, k, start_m, offs_m, offs_n, N_CTX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in tl.range(0, N_CTX, BLOCK_N, warp_specialize=False):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        qk = tl.dot(q, k)
        m_ij = tl.max(qk, 1)
    return m_ij


@triton.jit
def _outer(q, k, N_CTX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    return _inner(q, k, start_m, offs_m, offs_n, N_CTX, BLOCK_M, BLOCK_N)


def run_kernmorph_source(q, k, params):
    return q
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    qk_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_inner" and info.kind == "assignment" and info.name == "qk"
    )

    refinements = infer_loop_domain_refinements(
        source_program,
        qk_id,
        ast.parse("start_n + offs_n[None, :] <= offs_m[:, None]", mode="eval").body,
    )

    assert len(refinements) == 1
    assert ast.unparse(ast.fix_missing_locations(refinements[0].new_hi)) == (
        "tl.minimum(N_CTX, start_m * BLOCK_M + BLOCK_M)"
    )


def _make_tiled_source(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WINDOW: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_offsets = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    for block_start in tl.range(0, 64, BLOCK_N):
        qk = tl.dot(q, k)
        m_ij = tl.max(qk, 1)
    return m_ij


def run_kernmorph_source(q, k, params):
    return q
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    qk_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "qk"
    )
    return source_program, qk_id


def _make_tiled_source_without_block_size_param(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_offsets = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    for block_start in tl.range(0, 64, BLOCK_N):
        qk = tl.dot(q, k)
        m_ij = tl.max(qk, 1)
    return m_ij


def run_kernmorph_source(q, k, params):
    return q
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    qk_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "qk"
    )
    return source_program, qk_id
