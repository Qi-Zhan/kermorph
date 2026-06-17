from __future__ import annotations

from pathlib import Path

from kernmorph.source_bindings import build_source_binding_context
from kernmorph.source_ir import parse_source_program
from kernmorph.triton.values import ValueCapture, ValueSnapshot


def test_source_index_binding_uses_arange_and_loop_structure_without_name_suffix(tmp_path: Path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    for tile_start in tl.range(0, 64, BLOCK_N):
        qk = tl.dot(q, k)
    return qk
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    qk_id = _single_node(source_program, "_kernel", "assignment", "qk")
    rows_id = _single_node(source_program, "_kernel", "assignment", "rows")
    cols_id = _single_node(source_program, "_kernel", "assignment", "cols")
    capture = ValueCapture(
        snapshots=[
            _snapshot("rows", rows_id, (8,)),
            _snapshot("cols", cols_id, (8,)),
            _snapshot(
                "qk",
                qk_id,
                (8, 8),
                loop_vars={"tile_start": 0, "BLOCK_M": 8, "BLOCK_N": 8},
            ),
        ]
    )

    context = build_source_binding_context(source_program, capture)
    qk_snapshot = capture.snapshots[-1]

    axis0 = {candidate.display() for candidate in context.index_candidates_for_slot_axis(qk_snapshot, 0)}
    axis1 = {candidate.display() for candidate in context.index_candidates_for_slot_axis(qk_snapshot, 1)}

    assert "rows[:, None]" in axis0
    assert "cols[None, :]" in axis1
    assert "tile_start + cols[None, :]" in axis1
    assert "tile_start + rows[None, :]" not in axis1


def _single_node(source_program, function_name: str, kind: str, name: str) -> str:
    matches = [
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == function_name and info.kind == kind and info.name == name
    ]
    assert len(matches) == 1
    return matches[0]


def _snapshot(
    name: str,
    source_node_id: str,
    shape: tuple[int, ...],
    loop_vars: dict | None = None,
) -> ValueSnapshot:
    return ValueSnapshot(
        source_node_id=source_node_id,
        source_expr_id=None,
        assigned_name=name,
        fn_name="_kernel",
        filename=None,
        line=None,
        name=name,
        program_id=None,
        grid=None,
        loop_vars=loop_vars or {},
        shape=shape,
        dtype="float32",
        value=None,
    )
