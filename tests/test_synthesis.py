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
from kernmorph.inductor_bridge import InductorExpr, InductorLoopBody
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

    with pytest.raises(UnsupportedSynthesisError, match="no source binding candidates"):
        synthesize_candidate_for_task(synthesis_inputs)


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


def test_default_generator_uses_synthesis_patch_hook(tmp_path, monkeypatch):
    synthesis_inputs = _make_simple_task(tmp_path)
    seen = {}

    def fake_enumerate_synthesis_patches(inputs: SynthesisInputs, function_name: str):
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
    assert "@triton.jit\ndef _kernmorph_delta_0(__load_arg0_1):" in rendered
    assert "return __load_arg0_1 + 1.0" in rendered
    assert "y = _kernmorph_delta_0(y)" in rendered
    assert rendered.index("y = _kernmorph_delta_0(y)") < rendered.index("return y")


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
    assert "@triton.jit\ndef _kernmorph_delta_1(__load_arg0_1):" in rendered
    assert "y = _kernmorph_delta_1(y)" in rendered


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
def _kernel(q, k, offs_m, offs_n, start_n):
    acc = tl.zeros([8, 16], dtype=tl.float32)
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
    capture = ValueCapture(
        snapshots=[
            _snapshot("offs_m", None, "_kernel", (8,)),
            _snapshot("offs_n", None, "_kernel", (8,)),
            _snapshot("acc", acc_id, "_kernel", (8, 16)),
            _snapshot(
                "qk",
                qk_id,
                "_kernel",
                (8, 8),
                loop_vars={"start_n": 0, "BLOCK_M": 8, "BLOCK_N": 8},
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
        "_kernmorph_delta_0(qk, offs_m[:, None], start_n + offs_n[None, :])" in rendered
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

    assert "qk = _kernmorph_delta_0(qk)" in rendered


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


def _add_one_delta_lowering() -> DeltaLowering:
    return DeltaLowering(
        region=DeltaRegion(
            kind="insertion",
            source_anchor="anchor",
            target_anchor="anchor",
            source_consumer="consumer",
            target_consumer="consumer",
            target_output="add",
            target_consumer_role="arg:0",
            target_consumer_op="aten::add",
            target_nodes=("add",),
        ),
        subgraph=SimpleNamespace(placeholders=("anchor",), output="add"),
        loop_body=_add_one_loop_body(),
        status="available",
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
