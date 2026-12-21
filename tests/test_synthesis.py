from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import kernmorph.synthesis as synthesis
from kernmorph.correspondence import ExecutionCorrespondence, ExecutionMatch
from kernmorph.delta_region import DeltaLowering, DeltaRegion
from kernmorph.inductor_bridge import InductorExpr, InductorInputBuffer, InductorLoopBody
from kernmorph.source_ir import (
    DeltaFragment,
    DeltaSplice,
    SourceCut,
    SourceValueHole,
    SourceValueSlot,
    SynthesisPatch,
    parse_source_program,
    render_candidate_source,
)
from kernmorph.synthesis import (
    CandidateVerifier,
    ProgramCandidate,
    SynthesisConfig,
    SynthesisInputs,
    UnsupportedSynthesisError,
    enumerate_synthesis_patches,
    synthesize_patch,
    synthesize_candidate_for_task,
)
from kernmorph.pipeline import collect_synthesis_inputs_for_task
from kernmorph.source_runtime import SourceRuntimeCaptureResult
from kernmorph.triton.values import ValueCapture, ValueSnapshot


class _StaticGenerator:
    def __init__(self, *sources: str) -> None:
        self.sources = sources

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        for index, source in enumerate(self.sources):
            yield ProgramCandidate(name=f"static_{index}", source=source)


def test_synthesis_loop_reports_missing_default_candidate(tmp_path):
    synthesis_inputs = _make_simple_task(tmp_path)

    result = synthesize_candidate_for_task(synthesis_inputs)

    assert result.status == "unavailable"
    assert "no source binding candidates for compiled delta" in result.reason
    assert not result.attempts


def test_synthesis_loop_accepts_first_correct_candidate(tmp_path):
    synthesis_inputs = _make_simple_task(tmp_path)
    candidate_source = """
def generated_kernel(x, params):
    return x + float(params["offset"])
"""

    synthesis = synthesize_candidate_for_task(
        synthesis_inputs,
        generator=_StaticGenerator(candidate_source),
    )

    assert synthesis.status == "available"
    assert synthesis.candidate_source == candidate_source
    assert synthesis.verification is not None
    assert synthesis.verification["status"] == "passed"
    assert len(synthesis.attempts) == 1
    assert len(synthesis.verification["cases"]) == 1
    assert synthesis.verification["cases"][0]["label"] == "witness"


def test_default_generator_emits_no_delta_candidate(tmp_path):
    synthesis_inputs = _make_no_delta_task(tmp_path)

    result = synthesize_candidate_for_task(synthesis_inputs)

    assert result.status == "available"
    assert result.candidate_source is not None
    assert "def generated_kernel" in result.candidate_source
    assert result.verification is not None
    assert result.verification["status"] == "passed"
    assert result.attempts[0]["candidate"]["metadata"]["strategy"] == "no_delta"


def test_triton_load_binding_supports_positive_affine_constant_offsets():
    context = synthesis._TritonStageContext(
        stage=InductorLoopBody(
            var_ranges={"p0": "4", "p1": "6"},
            index_defs={},
            store_buffer="buf0",
            store_index=0,
            store_value=0,
        ),
        symbols={
            "p0": synthesis._StageSymbol(ast.parse("batch_id", mode="eval").body, None, "batch"),
            "p1": synthesis._StageSymbol(
                ast.parse("offs_d", mode="eval").body,
                ast.parse("valid_d", mode="eval").body,
                "inner",
            ),
        },
        input_buffer_args={"arg0_1": "x"},
        input_buffer_shapes={"arg0_1": (4, 8)},
        source_producer=None,
        accumulator_names={},
    )

    pointer, mask = synthesis._triton_load_pointer_and_mask(
        "arg0_1",
        InductorExpr("index", ("8*p0 + p1 + 2",)),
        context,
    )

    assert ast.unparse(ast.fix_missing_locations(pointer)) == "x + (batch_id * output_dim + (offs_d + 2))"
    assert ast.unparse(ast.fix_missing_locations(mask)) == "valid_d"


def test_triton_load_binding_rejects_affine_offsets_that_may_carry_axes():
    context = synthesis._TritonStageContext(
        stage=InductorLoopBody(
            var_ranges={"p0": "4", "p1": "8"},
            index_defs={},
            store_buffer="buf0",
            store_index=0,
            store_value=0,
        ),
        symbols={
            "p0": synthesis._StageSymbol(ast.parse("batch_id", mode="eval").body, None, "batch"),
            "p1": synthesis._StageSymbol(
                ast.parse("offs_d", mode="eval").body,
                ast.parse("valid_d", mode="eval").body,
                "inner",
            ),
        },
        input_buffer_args={"arg0_1": "x"},
        input_buffer_shapes={"arg0_1": (4, 8)},
        source_producer=None,
        accumulator_names={},
    )

    with pytest.raises(UnsupportedSynthesisError, match="may carry across tensor axes"):
        synthesis._triton_load_pointer_and_mask(
            "arg0_1",
            InductorExpr("index", ("8*p0 + p1 + 2",)),
            context,
        )


def test_triton_load_binding_supports_negative_affine_constant_offsets():
    context = synthesis._TritonStageContext(
        stage=InductorLoopBody(
            var_ranges={"p0": "4", "p1": "8"},
            index_defs={},
            store_buffer="buf0",
            store_index=0,
            store_value=0,
        ),
        symbols={
            "p0": synthesis._StageSymbol(ast.parse("batch_id", mode="eval").body, None, "batch"),
            "p1": synthesis._StageSymbol(
                ast.parse("offs_d", mode="eval").body,
                ast.parse("valid_d", mode="eval").body,
                "inner",
            ),
        },
        input_buffer_args={"arg0_1": "x"},
        input_buffer_shapes={"arg0_1": (4, 8)},
        source_producer=None,
        accumulator_names={},
    )

    pointer, mask = synthesis._triton_load_pointer_and_mask(
        "arg0_1",
        InductorExpr("index", ("8*p0 + p1 - 2",)),
        context,
    )

    assert ast.unparse(ast.fix_missing_locations(pointer)) == "x + (batch_id * output_dim + (offs_d - 2))"
    assert ast.unparse(ast.fix_missing_locations(mask)) == "valid_d & (offs_d - 2 >= 0)"


def test_triton_load_binding_rejects_negative_affine_offsets_that_may_carry_axes():
    context = synthesis._TritonStageContext(
        stage=InductorLoopBody(
            var_ranges={"p0": "4", "p1": "8"},
            index_defs={},
            store_buffer="buf0",
            store_index=0,
            store_value=0,
        ),
        symbols={
            "p0": synthesis._StageSymbol(ast.parse("batch_id", mode="eval").body, None, "batch"),
            "p1": synthesis._StageSymbol(
                ast.parse("offs_d", mode="eval").body,
                ast.parse("valid_d", mode="eval").body,
                "inner",
            ),
        },
        input_buffer_args={"arg0_1": "x"},
        input_buffer_shapes={"arg0_1": (4, 8)},
        source_producer=None,
        accumulator_names={},
    )

    with pytest.raises(UnsupportedSynthesisError, match="may carry across tensor axes"):
        synthesis._triton_load_pointer_and_mask(
            "arg0_1",
            InductorExpr("index", ("8*p0 + p1 - 10",)),
            context,
        )


def test_default_generator_uses_synthesis_patch_hook(tmp_path, monkeypatch):
    synthesis_inputs = _make_simple_task(tmp_path)
    seen = {}

    def fake_enumerate_synthesis_patches(inputs: SynthesisInputs, function_name: str, config=None, stats=None, diagnostics=None):
        seen["inputs"] = inputs
        seen["function_name"] = function_name
        seen["source_program"] = inputs.source_program
        assign_id = _single_source_node(inputs, kind="assignment", function_name="run_kernmorph_source", name="y")
        return_id = _single_source_node(inputs, kind="return", function_name="run_kernmorph_source")
        yield SynthesisPatch(
            splices=(
                DeltaSplice(
                    cut=SourceCut(
                        slot=SourceValueSlot(
                            producer_node_id=assign_id,
                            consumer_node_id=return_id,
                            value_name="y",
                        ),
                        input_holes=(SourceValueHole("value", source_node_id=assign_id, value_name="y"),),
                    ),
                    fragment=DeltaFragment(
                        statements=(ast.parse('y = y + float(params["offset"])').body[0],),
                        output_name="y",
                    ),
                ),
            ),
            metadata={"test": "patch_hook"},
        )

    monkeypatch.setattr(synthesis, "enumerate_synthesis_patches", fake_enumerate_synthesis_patches)

    result = synthesis.synthesize_candidate_for_task(synthesis_inputs, config=SynthesisConfig())

    assert result.status == "available"
    assert seen["inputs"] is synthesis_inputs
    assert seen["function_name"] == "generated_kernel"
    assert "run_kernmorph_source" in seen["source_program"].functions


def test_synthesize_patch_compiles_generic_loop_body_expression(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    return y
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    assign_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="anchor",
                    source_node_id=assign_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                )
            ]
        ),
        delta_lowerings=(_add_one_delta_lowering(),),
    )

    patch = synthesize_patch(inputs, function_name="generated_kernel")

    assert patch is not None
    assert patch.splices[0].cut.slot.value_name == "y"
    rendered = render_candidate_source(source_program, patch, function_name="generated_kernel")
    assert "def generated_kernel" in rendered
    assert "@triton.jit\ndef _kernmorph_delta_0(__load_arg0_1, source_delta_scale):" in rendered
    assert "return __load_arg0_1 + 1.0 * source_delta_scale" in rendered
    assert "y = _kernmorph_delta_0(y, 1.0)" in rendered
    assert rendered.index("y = _kernmorph_delta_0(y, 1.0)") < rendered.index("return y")


def test_synthesize_patch_uses_fresh_helper_name(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton


def _kernmorph_delta_0(x):
    return x


def run_kernmorph_source(x, params):
    y = x
    return y
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    assign_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="anchor",
                    source_node_id=assign_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                )
            ]
        ),
        delta_lowerings=(_add_one_delta_lowering(),),
    )

    patch = synthesize_patch(inputs, function_name="generated_kernel")

    assert patch is not None
    rendered = render_candidate_source(source_program, patch, function_name="generated_kernel")
    assert "def _kernmorph_delta_0(x):" in rendered
    assert "@triton.jit\ndef _kernmorph_delta_1(__load_arg0_1, source_delta_scale):" in rendered
    assert "y = _kernmorph_delta_1(y, 1.0)" in rendered


def test_synthesize_patch_raises_unsupported_for_unbound_delta_index(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    return y
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    assign_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="mul",
                    source_node_id=assign_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                )
            ]
        ),
        delta_lowerings=(_causal_delta_lowering(),),
    )

    with pytest.raises(UnsupportedSynthesisError, match="no runtime snapshot"):
        synthesize_patch(inputs, function_name="generated_kernel")


def test_enumerate_patches_binds_delta_indexes_from_source_scope_candidates(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_offsets = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    acc = tl.zeros([8, 16], dtype=tl.float32)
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
    acc_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "acc"
    )
    row_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "row_offsets"
    )
    col_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "col_offsets"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("row_offsets", row_offsets_id, "_kernel", (8,)),
            _snapshot("col_offsets", col_offsets_id, "_kernel", (8,)),
            _snapshot("acc", acc_id, "_kernel", (8, 16)),
            _snapshot(
                "qk",
                qk_id,
                "_kernel",
                (8, 8),
                loop_vars={"block_start": 0, "BLOCK_M": 8, "BLOCK_N": 8},
            ),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="mul",
                    source_node_id=acc_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "acc"},
                )
            ]
        ),
        delta_lowerings=(_causal_delta_lowering(),),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "_kernmorph_delta_0(qk, row_offsets[:, None], block_start + col_offsets[None, :])" in rendered
        for rendered in rendered_candidates
    )
    assert any(
        "for block_start in tl.range(0, tl.minimum(64, start_m * BLOCK_M + BLOCK_M), BLOCK_N):" in rendered
        for rendered in rendered_candidates
    )


def test_loop_domain_uses_where_predicate_for_transformed_load(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_offsets = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    acc = tl.zeros([8, 16], dtype=tl.float32)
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
    acc_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "acc"
    )
    row_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "row_offsets"
    )
    col_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "col_offsets"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("row_offsets", row_offsets_id, "_kernel", (8,)),
            _snapshot("col_offsets", col_offsets_id, "_kernel", (8,)),
            _snapshot("acc", acc_id, "_kernel", (8, 16)),
            _snapshot(
                "qk",
                qk_id,
                "_kernel",
                (8, 8),
                loop_vars={"block_start": 0, "BLOCK_M": 8, "BLOCK_N": 8},
            ),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="mul",
                    source_node_id=acc_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "acc"},
                )
            ]
        ),
        delta_lowerings=(_causal_scaled_load_delta_lowering(),),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "for block_start in tl.range(0, tl.minimum(64, start_m * BLOCK_M + BLOCK_M), BLOCK_N):" in rendered
        for rendered in rendered_candidates
    )



def test_loop_domain_splits_or_predicate_into_multiple_ranges(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, start_m, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_offsets = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    lo, hi = (0, 64)
    offset_y = lo
    acc = tl.zeros([8, 16], dtype=tl.float32)
    for block_start in tl.range(lo, hi, BLOCK_N):
        qk = tl.dot(q, k)
        m_ij = tl.max(qk + offset_y, 1)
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
    acc_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "acc"
    )
    row_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "row_offsets"
    )
    col_offsets_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "col_offsets"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("row_offsets", row_offsets_id, "_kernel", (8,)),
            _snapshot("col_offsets", col_offsets_id, "_kernel", (8,)),
            _snapshot("acc", acc_id, "_kernel", (8, 16)),
            _snapshot(
                "qk",
                qk_id,
                "_kernel",
                (8, 8),
                loop_vars={"block_start": 0, "BLOCK_M": 8, "BLOCK_N": 8},
            ),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="mul",
                    source_node_id=acc_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "acc"},
                )
            ]
        ),
        delta_lowerings=(_global_sliding_delta_lowering(),),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "for block_start in tl.range(lo, tl.minimum(hi, 4 + 1 - 1), BLOCK_N):" in rendered
        and "lo, hi = (tl.maximum(tl.maximum(lo, start_m * BLOCK_M + 0 - 8 - BLOCK_N + 2), "
        "(tl.minimum(hi, 4 + 1 - 1) + (BLOCK_N - 1)) // BLOCK_N * BLOCK_N), 64)"
        in rendered
        and rendered.count("offset_y = lo") == 2
        and "offset_y = lo" in rendered[rendered.index("lo, hi = (tl.maximum") :]
        and "for block_start in tl.range(lo, tl.minimum(hi, start_m * BLOCK_M + BLOCK_M), BLOCK_N):"
        in rendered
        for rendered in rendered_candidates
    )


def test_elementwise_delta_can_bind_higher_rank_source_slot_without_semantic_indexes(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k):
    qk = tl.dot(q, k)
    return qk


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
    capture = ValueCapture(snapshots=[_snapshot("qk", qk_id, "_kernel", (8, 8))])
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(),
        delta_lowerings=(_add_one_delta_lowering(),),
    )

    rendered = render_candidate_source(
        source_program,
        synthesize_patch(inputs, function_name="generated_kernel"),
        function_name="generated_kernel",
    )

    assert "qk = _kernmorph_delta_0(qk, 1.0)" in rendered


def test_replacement_can_bind_source_expression_slot(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(q, k, v, scale):
    qk = tl.dot(q, k)
    tmp = qk * scale
    p = tl.math.exp2(tmp)
    acc = tl.dot(p, v)
    return acc


def run_kernmorph_source(q, k, v, params):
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
    capture = ValueCapture(snapshots=[_snapshot("qk", qk_id, "_kernel", (8, 8))])
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(),
        delta_lowerings=(_replacement_add_one_delta_lowering(),),
    )

    rendered = render_candidate_source(
        source_program,
        synthesize_patch(inputs, function_name="generated_kernel"),
        function_name="generated_kernel",
    )

    assert "p = _kernmorph_delta_0(qk * scale, 1.0)" in rendered
    assert "tmp = qk * scale" not in rendered
    assert "p = tl.math.exp2(tmp)" not in rendered


def test_output_tail_splice_binds_source_value_and_external_tensor_load(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, out, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = out + offs_cm[:, None] * BLOCK_N + offs_cn[None, :]
    c = accumulator.to(tl.float16)
    tl.store(c_ptrs, c)


def run_kernmorph_source(a, bias, params):
    out = torch.empty((16, 16), device=a.device, dtype=a.dtype)
    _kernel[(1, 1)](a, out, BLOCK_M=16, BLOCK_N=16)
    return out
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    accumulator_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "accumulator"
    )
    offs_cm_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "offs_cm"
    )
    offs_cn_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "offs_cn"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("accumulator", accumulator_id, "_kernel", (16, 16)),
            _snapshot("offs_cm", offs_cm_id, "_kernel", (16,)),
            _snapshot("offs_cn", offs_cn_id, "_kernel", (16,)),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(torch.empty(16, 16), torch.empty(16), {}),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="matmul",
                    source_node_id=accumulator_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "accumulator"},
                )
            ]
        ),
        delta_lowerings=(_output_tail_delta_lowering(),),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "def _kernel(a, out, bias, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):" in rendered
        and "_kernel[1, 1](a, out, bias, BLOCK_M=16, BLOCK_N=16)" in rendered
        and "c = _kernmorph_delta_0(accumulator, tl.load(bias + offs_cn[None, :]), 1.0)" in rendered
        and rendered.index("c = _kernmorph_delta_0") < rendered.index("tl.store(c_ptrs, c)")
        for rendered in rendered_candidates
    )


def test_output_tail_external_rank2_load_uses_dynamic_shape_stride(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, ids, out, BLOCK_N: tl.constexpr):
    token = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    tl.store(out + token * BLOCK_N + offs_n, acc, mask=offs_n < BLOCK_N)


def run_kernmorph_source(a, bias, ids, params):
    out = torch.empty((16, 16), device=a.device, dtype=a.dtype)
    _kernel[(16,)](a, ids, out, BLOCK_N=16)
    return out
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    acc_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "acc"
    )
    offs_n_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "offs_n"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("acc", acc_id, "_kernel", (16,)),
            _snapshot("offs_n", offs_n_id, "_kernel", (16,)),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(torch.empty(16, 16), torch.empty(4, 16), torch.empty(16, dtype=torch.int64), {}),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="matmul",
                    source_node_id=acc_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "acc"},
                )
            ]
        ),
        delta_lowerings=(_output_tail_rank2_delta_lowering(),),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "__km_shape_bias_dim_1" in rendered
        and "int(bias.shape[1])" in rendered
        and "__km_shape_bias_dim_1 * tl.load(ids + token) + offs_n" in rendered
        and "16 * tl.load(ids + token) + offs_n" not in rendered
        for rendered in rendered_candidates
    )


def test_output_tail_allows_masked_tile_larger_than_witness_tensor(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, out, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = out + offs_cm[:, None] * 8 + offs_cn[None, :]
    c_mask = (offs_cm[:, None] < 4) & (offs_cn[None, :] < 8)
    c = accumulator.to(tl.float16)
    tl.store(c_ptrs, c, mask=c_mask)


def run_kernmorph_source(a, bias, params):
    out = torch.empty((4, 8), device=a.device, dtype=a.dtype)
    _kernel[(1, 1)](a, out, BLOCK_M=16, BLOCK_N=16)
    return out
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    accumulator_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "accumulator"
    )
    offs_cm_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "offs_cm"
    )
    offs_cn_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "assignment" and info.name == "offs_cn"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("accumulator", accumulator_id, "_kernel", (16, 16)),
            _snapshot("offs_cm", offs_cm_id, "_kernel", (16,)),
            _snapshot("offs_cn", offs_cn_id, "_kernel", (16,)),
        ]
    )
    lowering = DeltaLowering(
        region=DeltaRegion(
            kind="output",
            source_anchor="matmul",
            target_anchor="matmul",
            source_consumer="output",
            target_consumer="output",
            target_output="add",
            target_consumer_role="arg:0",
            target_consumer_op="output",
            target_nodes=("mul", "add"),
        ),
        subgraph=SimpleNamespace(placeholders=("matmul", "tensor_args_1"), output="add"),
        placeholder_inputs=(torch.empty(4, 8), torch.empty(8)),
        loop_body=InductorLoopBody(
            var_ranges={"p0": "4", "p1": "8"},
            index_defs={"index0": "8*p0 + p1", "index1": "p1"},
            store_buffer="buf0",
            store_index=InductorExpr("index", ("8*p0 + p1",)),
            store_value=InductorExpr(
                "add",
                (
                    InductorExpr("load", ("arg0_1", InductorExpr("index", ("8*p0 + p1",)))),
                    InductorExpr("load", ("arg1_1", InductorExpr("index", ("p1",)))),
                ),
            ),
            input_buffers=(
                InductorInputBuffer(buffer_name="arg0_1", graph_arg_index=0, shape=("4", "8")),
                InductorInputBuffer(buffer_name="arg1_1", graph_arg_index=1, shape=("8",)),
            ),
        ),
        status="available",
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(torch.empty(4, 8), torch.empty(8), {}),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(),
        delta_lowerings=(lowering,),
    )

    rendered_candidates = [
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in enumerate_synthesis_patches(inputs, function_name="generated_kernel")
    ]

    assert any(
        "c = _kernmorph_delta_0(accumulator, tl.load(bias + offs_cn[None, :]))" in rendered
        for rendered in rendered_candidates
    )


def test_value_flow_option_can_materialize_and_rewrite_multiple_ssa_uses(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    a = y
    b = y
    return a + b
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    y_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="anchor",
                    source_node_id=y_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                )
            ]
        ),
        delta_lowerings=(_add_one_delta_lowering(),),
    )

    patches = list(enumerate_synthesis_patches(inputs, function_name="generated_kernel"))
    assert patches
    assert patches[0].metadata["strategy"] == "delta_helper_compiler"
    assert any(
        len(patch.splices) > 1 and patch.metadata["strategy"] == "delta_helper_compiler"
        for patch in patches
    )

    rendered = next(
        render_candidate_source(source_program, patch, function_name="generated_kernel")
        for patch in patches
        if len(patch.splices) > 1
    )
    assert "__km_value_" in rendered
    assert "a = __km_value_" in rendered
    assert "b = __km_value_" in rendered


def test_enumerate_patches_composes_independent_splices(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    z = x
    return y + z
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    y_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    z_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "z"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("y", y_id, "run_kernmorph_source", (4,)),
            _snapshot("z", z_id, "run_kernmorph_source", (4,)),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="anchor0",
                    source_node_id=y_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                ),
                ExecutionMatch(
                    fx_node_id="anchor1",
                    source_node_id=z_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "z"},
                ),
            ]
        ),
        delta_lowerings=(
            _add_one_delta_lowering("anchor0", "consumer0", target_output="add_y"),
            _add_one_delta_lowering("anchor1", "consumer1", target_output="add_z"),
        ),
    )

    patches = list(enumerate_synthesis_patches(inputs, function_name="generated_kernel"))

    composed = [patch for patch in patches if patch.metadata["strategy"] == "delta_helper_composer"]
    assert composed
    assert any(len(patch.splices) == 2 for patch in composed)


def test_enumerate_patches_does_not_compose_duplicate_target_outputs(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    z = x
    return y + z
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(source_path)
    y_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    z_id = next(
        node_id
        for node_id, info in source_program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "z"
    )
    capture = ValueCapture(
        snapshots=[
            _snapshot("y", y_id, "run_kernmorph_source", (4,)),
            _snapshot("z", z_id, "run_kernmorph_source", (4,)),
        ]
    )
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(),
        source_runtime=SourceRuntimeCaptureResult(capture=capture, source_program=source_program),
        correspondence=ExecutionCorrespondence(
            matches=[
                ExecutionMatch(
                    fx_node_id="anchor0",
                    source_node_id=y_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "y"},
                ),
                ExecutionMatch(
                    fx_node_id="anchor1",
                    source_node_id=z_id,
                    value_error=0.0,
                    match_kind="test",
                    program_id=None,
                    loop_vars={},
                    debug={"source_name": "z"},
                ),
            ]
        ),
        delta_lowerings=(
            _add_one_delta_lowering("anchor0", "consumer0", target_output="same_delta"),
            _add_one_delta_lowering("anchor1", "consumer1", target_output="same_delta"),
        ),
    )

    patches = list(enumerate_synthesis_patches(inputs, function_name="generated_kernel"))

    assert patches
    assert not any(patch.metadata["strategy"] == "delta_helper_composer" for patch in patches)


def test_verifier_uses_source_output_dtype_for_tolerance(tmp_path):
    (tmp_path / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    return x.float()
""",
        encoding="utf-8",
    )
    (tmp_path / "reference.py").write_text(
        """
def reference(x, params):
    return x.float()
""",
        encoding="utf-8",
    )
    (tmp_path / "metrics.py").write_text(
        """
import torch


def compare(actual, expected, dtype):
    tolerances = {
        "fp16": {"atol": 0.03, "rtol": 0.03},
        "bf16": {"atol": 0.05, "rtol": 0.05},
        "fp32": {"atol": 0.0005, "rtol": 0.0005},
    }
    tolerance = tolerances[dtype]
    return {
        "passed": bool(torch.allclose(actual, expected, **tolerance)),
        "dtype": dtype,
    }
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(tmp_path / "source.py")
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(torch.tensor([1.0]), {}),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(),
        delta_lowerings=(),
    )
    candidate = ProgramCandidate(
        name="bad_precision",
        source="""
def generated_kernel(x, params):
    return (x.float() + 0.01).half()
""",
    )

    verification = CandidateVerifier().verify(candidate, inputs, "generated_kernel")

    assert verification.status == "failed"
    assert verification.cases[0].comparison["dtype"] == "fp32"


def test_verifier_fails_when_artifact_source_errors(tmp_path):
    (tmp_path / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    return x
""",
        encoding="utf-8",
    )
    (tmp_path / "reference.py").write_text(
        """
def reference(x, params):
    return x
""",
        encoding="utf-8",
    )
    (tmp_path / "metrics.py").write_text(
        """
import torch


def compare(actual, expected, dtype):
    return {"passed": bool(torch.allclose(actual, expected)), "dtype": dtype}
""",
        encoding="utf-8",
    )
    source_program = parse_source_program(tmp_path / "source.py")
    inputs = SynthesisInputs(
        task_dir=tmp_path,
        source_program=source_program,
        example_inputs=(torch.tensor([1.0]), {}),
        source_runtime=SourceRuntimeCaptureResult(capture=ValueCapture(), source_program=source_program),
        correspondence=ExecutionCorrespondence(),
        delta_lowerings=(),
    )
    candidate = ProgramCandidate(
        name="broken_artifact",
        source="""
def generated_kernel(x, params):
    return x
""",
        artifact_source="""
def generated_kernel(x, params):
    raise RuntimeError("artifact broke")
""",
    )

    verification = CandidateVerifier().verify(candidate, inputs, "generated_kernel")

    assert verification.status == "failed"
    assert [case.label for case in verification.cases] == ["witness", "artifact:witness"]
    assert verification.cases[1].status == "error"
    assert "artifact broke" in verification.cases[1].reason


def _make_simple_task(task_dir: Path) -> SynthesisInputs:
    (task_dir / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    return y
""",
        encoding="utf-8",
    )
    (task_dir / "source_reference.py").write_text(
        """
def source_reference(x, params):
    return x
""",
        encoding="utf-8",
    )
    (task_dir / "reference.py").write_text(
        """
def reference(x, params):
    return x + float(params["offset"])
""",
        encoding="utf-8",
    )
    (task_dir / "inputs.py").write_text(
        """
import torch


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0, **kwargs):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {"offset": 1.0})
""",
        encoding="utf-8",
    )
    (task_dir / "metrics.py").write_text(
        """
import torch


def compare(actual, expected, dtype):
    diff = (actual - expected).abs()
    return {
        "passed": bool(torch.allclose(actual, expected)),
        "max_abs_err": float(diff.max().item()),
    }
""",
        encoding="utf-8",
    )
    return collect_synthesis_inputs_for_task(task_dir)


def _make_no_delta_task(task_dir: Path) -> SynthesisInputs:
    (task_dir / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    y = x + 1
    return y
""",
        encoding="utf-8",
    )
    (task_dir / "source_reference.py").write_text(
        """
def source_reference(x, params):
    return x + 1
""",
        encoding="utf-8",
    )
    (task_dir / "reference.py").write_text(
        """
def reference(x, params):
    return x + 1
""",
        encoding="utf-8",
    )
    (task_dir / "inputs.py").write_text(
        """
import torch


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0, **kwargs):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {})
""",
        encoding="utf-8",
    )
    (task_dir / "metrics.py").write_text(
        """
import torch


def compare(actual, expected, dtype):
    diff = (actual - expected).abs()
    return {
        "passed": bool(torch.allclose(actual, expected)),
        "max_abs_err": float(diff.max().item()),
    }
""",
        encoding="utf-8",
    )
    return collect_synthesis_inputs_for_task(task_dir)


def _causal_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="insertion",
            source_anchor="mul",
            target_anchor="mul",
            source_consumer="softmax",
            target_consumer="softmax",
            target_output="masked_fill",
            target_consumer_role="arg:0",
            target_consumer_op="aten::softmax",
            target_nodes=("le", "bitwise_not", "masked_fill"),
        ),
        subgraph=SimpleNamespace(placeholders=("mul",), output="masked_fill"),
        loop_body=_causal_loop_body(),
        status="available",
    )



def _global_sliding_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="insertion",
            source_anchor="mul",
            target_anchor="mul",
            source_consumer="softmax",
            target_consumer="softmax",
            target_output="masked_fill",
            target_consumer_role="arg:0",
            target_consumer_op="aten::softmax",
            target_nodes=("le", "sub", "lt", "logical_and", "lt", "logical_or", "bitwise_not", "masked_fill"),
        ),
        subgraph=SimpleNamespace(placeholders=("mul",), output="masked_fill"),
        loop_body=_global_sliding_loop_body(),
        status="available",
    )


def _causal_scaled_load_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="insertion",
            source_anchor="mul",
            target_anchor="mul",
            source_consumer="softmax",
            target_consumer="softmax",
            target_output="masked_fill",
            target_consumer_role="arg:0",
            target_consumer_op="aten::softmax",
            target_nodes=("le", "bitwise_not", "masked_fill"),
        ),
        subgraph=SimpleNamespace(placeholders=("mul",), output="masked_fill"),
        loop_body=_causal_scaled_load_loop_body(),
        status="available",
    )


def _add_one_delta_lowering(
    source_anchor: str = "anchor",
    source_consumer: str = "consumer",
    target_output: str = "add",
) -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="insertion",
            source_anchor=source_anchor,
            target_anchor=source_anchor,
            source_consumer=source_consumer,
            target_consumer=source_consumer,
            target_output=target_output,
            target_consumer_role="arg:0",
            target_consumer_op="aten::add",
            target_nodes=("add",),
        ),
        subgraph=SimpleNamespace(placeholders=("anchor",), output="add"),
        loop_body=_add_one_loop_body(),
        status="available",
    )


def _replacement_add_one_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="replacement",
            source_anchor="anchor",
            target_anchor="anchor",
            source_consumer="consumer",
            target_consumer="consumer",
            target_output="add",
            target_consumer_role="arg:0",
            target_consumer_op="aten::matmul",
            target_nodes=("add",),
        ),
        subgraph=SimpleNamespace(placeholders=("anchor",), output="add"),
        loop_body=_add_one_no_index_loop_body(),
        status="available",
    )


def _output_tail_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="output",
            source_anchor="matmul",
            target_anchor="matmul",
            source_consumer="output",
            target_consumer="output",
            target_output="add",
            target_consumer_role="arg:0",
            target_consumer_op="output",
            target_nodes=("mul", "add"),
        ),
        subgraph=SimpleNamespace(placeholders=("matmul", "tensor_args_1"), output="add"),
        loop_body=_output_tail_loop_body(),
        status="available",
    )


def _output_tail_rank2_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="output",
            source_anchor="matmul",
            target_anchor="matmul",
            source_consumer="output",
            target_consumer="output",
            target_output="add",
            target_consumer_role="arg:0",
            target_consumer_op="output",
            target_nodes=("index", "add"),
        ),
        subgraph=SimpleNamespace(placeholders=("matmul", "tensor_args_1", "tensor_args_2"), output="add"),
        placeholder_inputs=(
            torch.empty(16, 16),
            torch.empty(4, 16),
            torch.empty(16, dtype=torch.int64),
        ),
        loop_body=_output_tail_rank2_loop_body(),
        status="available",
    )


def _add_one_no_index_loop_body() -> InductorLoopBody:
    value = InductorExpr(
        "add",
        (
            InductorExpr("load", ("arg0_1", InductorExpr("constant", (0,)))),
            InductorExpr("constant", (1.0,)),
        ),
    )
    return InductorLoopBody(
        var_ranges={},
        index_defs={},
        store_buffer="buf0",
        store_index=InductorExpr("constant", (0,)),
        store_value=value,
    )


def _output_tail_rank2_loop_body() -> InductorLoopBody:
    bias_index = InductorExpr(
        "add",
        (
            InductorExpr(
                "mul",
                (
                    InductorExpr("constant", (16,)),
                    InductorExpr("load", ("arg2_1", InductorExpr("index", ("p0",)))),
                ),
            ),
            InductorExpr("index", ("p1",)),
        ),
    )
    value = InductorExpr(
        "add",
        (
            InductorExpr("load", ("arg0_1", InductorExpr("index", ("16*p0 + p1",)))),
            InductorExpr("load", ("arg1_1", bias_index)),
        ),
    )
    return InductorLoopBody(
        var_ranges={"p0": "16", "p1": "16"},
        index_defs={"index0": "16*p0 + p1", "index1": "p0", "index2": "16*indirect0 + p1"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("16*p0 + p1",)),
        store_value=value,
        input_buffers=(
            InductorInputBuffer(buffer_name="arg0_1", graph_arg_index=0, shape=("16", "16")),
            InductorInputBuffer(buffer_name="arg1_1", graph_arg_index=1, shape=("4", "16")),
            InductorInputBuffer(buffer_name="arg2_1", graph_arg_index=2, shape=("16",)),
        ),
    )


def _output_tail_loop_body() -> InductorLoopBody:
    value = InductorExpr(
        "add",
        (
            InductorExpr(
                "mul",
                (
                    InductorExpr("load", ("arg0_1", InductorExpr("index", ("16*p0 + p1",)))),
                    InductorExpr("constant", (0.125,)),
                ),
            ),
            InductorExpr("load", ("arg1_1", InductorExpr("index", ("p1",)))),
        ),
    )
    return InductorLoopBody(
        var_ranges={"p0": "16", "p1": "16"},
        index_defs={"index0": "16*p0 + p1", "index1": "p1"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("16*p0 + p1",)),
        store_value=value,
        input_buffers=(
            InductorInputBuffer(buffer_name="arg0_1", graph_arg_index=0),
            InductorInputBuffer(buffer_name="arg1_1", graph_arg_index=1),
        ),
    )


def _add_one_loop_body() -> InductorLoopBody:
    value = InductorExpr(
        "add",
        (
            InductorExpr("load", ("arg0_1", InductorExpr("index", ("p0",)))),
            InductorExpr("constant", (1.0,)),
        ),
    )
    return InductorLoopBody(
        var_ranges={"p0": "4"},
        index_defs={"index0": "p0"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("p0",)),
        store_value=value,
    )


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



def _global_sliding_loop_body() -> InductorLoopBody:
    key = InductorExpr("index", ("p2",))
    query = InductorExpr("index", ("p1",))
    causal = InductorExpr("le", (key, query))
    within_window = InductorExpr("lt", (InductorExpr("sub", (query, key)), InductorExpr("constant", (8,))))
    global_prefix = InductorExpr("lt", (key, InductorExpr("constant", (4,))))
    valid = InductorExpr("logical_or", (InductorExpr("logical_and", (causal, within_window)), global_prefix))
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


def _causal_scaled_load_loop_body() -> InductorLoopBody:
    key = InductorExpr("index", ("p2",))
    query = InductorExpr("index", ("p1",))
    valid = InductorExpr("le", (key, query))
    load = InductorExpr("load", ("arg0_1", InductorExpr("index", ("256*p0 + 16*p1 + p2",))))
    accepted = InductorExpr("add", (load, InductorExpr("constant", (1.0,))))
    masked = InductorExpr(
        "where",
        (
            InductorExpr("logical_not", (valid,)),
            InductorExpr("constant", (float("-inf"),)),
            accepted,
        ),
    )
    return InductorLoopBody(
        var_ranges={"p0": "2", "p1": "16", "p2": "16"},
        index_defs={"index0": "p2", "index1": "p1", "index2": "256*p0 + 16*p1 + p2"},
        store_buffer="buf0",
        store_index=InductorExpr("index", ("256*p0 + 16*p1 + p2",)),
        store_value=masked,
    )


def _snapshot(
    name: str,
    source_node_id: str | None,
    fn_name: str,
    shape: tuple[int, ...],
    loop_vars: dict | None = None,
) -> ValueSnapshot:
    return ValueSnapshot(
        source_node_id=source_node_id,
        source_expr_id=None,
        assigned_name=name,
        fn_name=fn_name,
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


def _single_source_node(
    inputs: SynthesisInputs,
    kind: str,
    function_name: str,
    name: str | None = None,
) -> str:
    matches = [
        node_id
        for node_id, info in inputs.source_program.source_map.items()
        if info.kind == kind and info.function_name == function_name and (name is None or info.name == name)
    ]
    assert len(matches) == 1
    return matches[0]
