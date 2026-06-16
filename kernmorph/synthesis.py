from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import linecache
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from types import ModuleType
from typing import Any
from typing import Protocol

import numpy as np
import torch

from kernmorph.delta_region import DeltaLowering
from kernmorph.delta_semantics import (
    DeltaComputation,
    DeltaExpr,
    UnsupportedDeltaSemanticsError,
    compile_loop_body_delta,
)
from kernmorph.correspondence import ExecutionCorrespondence
from kernmorph.source_ir import (
    DeltaFragment,
    DeltaSplice,
    SourceCut,
    SourceNodeId,
    SourceProgram,
    SourceValueHole,
    SourceValueSlot,
    SynthesisPatch,
    NoPublicArtifactEntrypointError,
    UnsupportedArtifactEntrypointError,
    get_source_node_id,
    render_candidate_artifact_source,
    render_candidate_source,
)
from kernmorph.source_runtime import SourceRuntimeCaptureResult
from kernmorph.triton import interpret_callable
from kernmorph.triton.values import ValueSnapshot


class UnsupportedSynthesisError(RuntimeError):
    pass


@dataclass(frozen=True)
class SynthesisInputs:
    """Inputs consumed by patch synthesis."""

    task_dir: Path
    source_program: SourceProgram
    example_inputs: tuple[Any, ...]
    # Runtime witness from source.py's interpreted Triton program.
    source_runtime: SourceRuntimeCaptureResult
    # Numeric evidence linking source-reference FX nodes to source.py Triton vars.
    correspondence: ExecutionCorrespondence
    delta_lowerings: tuple[DeltaLowering, ...]

    def summary(self) -> dict:
        return {
            "source": summarize_source(self.source_program),
            "source_triton_value_capture": self.source_runtime.summary(),
            "execution_correspondence": self.correspondence.summary(),
            "delta_lowerings": [lowering.summary() for lowering in self.delta_lowerings],
        }


def summarize_source(source_program: SourceProgram) -> dict:
    return source_program.summary()


@dataclass(frozen=True)
class ProgramCandidate:
    """One concrete program proposed by a synthesis strategy."""

    name: str
    source: str
    artifact_source: str | None = None
    # Strategy-specific evidence, e.g. region id, grammar rule, or patch text.
    metadata: dict[str, Any] | None = None

    def summary(self) -> dict:
        result: dict[str, Any] = {"name": self.name}
        if self.artifact_source is not None:
            result["artifact_source"] = True
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass(frozen=True)
class VerificationCaseResult:
    """Correctness result for one generated input sample."""

    label: str
    status: str
    comparison: dict[str, Any] | None = None
    reason: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def summary(self) -> dict:
        result: dict[str, Any] = {"label": self.label, "status": self.status}
        if self.comparison:
            result["comparison"] = self.comparison
        if self.reason:
            result["reason"] = self.reason
        return result


@dataclass(frozen=True)
class CandidateVerification:
    """Aggregate correctness result for one candidate program."""

    status: str
    cases: tuple[VerificationCaseResult, ...] = ()
    reason: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def summary(self) -> dict:
        result: dict[str, Any] = {
            "status": self.status,
            "cases": [case.summary() for case in self.cases],
        }
        if self.reason:
            result["reason"] = self.reason
        return result


@dataclass(frozen=True)
class SynthesisConfig:
    """Controls the outer enumerate-and-check synthesis loop."""

    max_candidates: int = 64


@dataclass(frozen=True)
class _ReplacementSite:
    input_slot: SourceValueSlot
    output_name: str
    consumer_node_id: SourceNodeId
    dropped_node_ids: tuple[SourceNodeId, ...]


class CandidateGenerator(Protocol):
    """Enumerates candidate programs from synthesis inputs."""

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        ...


class SourcePatchCandidateGenerator:
    """Default synthesis strategy: turn collected evidence into value-flow splices."""

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        for index, patch in enumerate(enumerate_synthesis_patches(inputs, function_name=function_name)):
            candidate_source = render_candidate_source(inputs.source_program, patch, function_name=function_name)
            artifact_source = _render_artifact_source(inputs, patch, function_name=function_name)
            yield ProgramCandidate(
                name=f"delta_splice_{index}",
                source=candidate_source,
                artifact_source=artifact_source,
                metadata={"strategy": "delta_splice", "patch": patch.summary()},
            )


class CandidateVerifier:
    """Runs generated candidates against the task reference on the witness input."""

    def __init__(self) -> None:
        self._source_dtype_cache: dict[Path, str] = {}

    def verify(
        self,
        candidate: ProgramCandidate,
        inputs: SynthesisInputs,
        function_name: str,
    ) -> CandidateVerification:
        reference_fn = _load_callable_from_file(inputs.task_dir / "reference.py", "reference")
        metrics = _load_module_from_file(inputs.task_dir / "metrics.py")
        try:
            candidate_fn = _load_candidate_function(candidate.source, function_name, candidate.name)
        except Exception as exc:  # noqa: BLE001 - verification setup errors are search results.
            return CandidateVerification(status="error", reason=str(exc))

        label = "witness"
        try:
            result = self._verify_case(candidate_fn, reference_fn, metrics, inputs, label)
        except Exception as exc:  # noqa: BLE001 - keep candidate failure local.
            result = VerificationCaseResult(status="error", label=label, reason=str(exc))

        cases = (result,)
        passed = result.passed
        return CandidateVerification(status="passed" if passed else "failed", cases=tuple(cases))

    def _verify_case(self, candidate_fn, reference_fn, metrics, inputs: SynthesisInputs, label: str):
        task_inputs = inputs.example_inputs
        reference_inputs = _clone_task_inputs(task_inputs)
        candidate_inputs = _clone_task_inputs(task_inputs)
        with torch.no_grad():
            expected = reference_fn(*reference_inputs)
            actual = interpret_callable(candidate_fn, *candidate_inputs)
        dtype_label = self._source_dtype_label(inputs, task_inputs)
        actual_for_compare, expected_for_compare = _align_outputs_for_compare(actual, expected, dtype_label)
        comparison = metrics.compare(actual_for_compare, expected_for_compare, dtype_label)
        status = "passed" if bool(comparison.get("passed")) else "failed"
        return VerificationCaseResult(label=label, status=status, comparison=comparison)

    def _source_dtype_label(self, inputs: SynthesisInputs, task_inputs: tuple[Any, ...]) -> str:
        task_dir = inputs.task_dir.resolve()
        cached = self._source_dtype_cache.get(task_dir)
        if cached is not None:
            return cached

        source_fn = _load_callable_from_file(task_dir / "source.py", "run_kernmorph_source")
        source_inputs = _clone_task_inputs(task_inputs)
        with torch.no_grad():
            source_output = interpret_callable(source_fn, *source_inputs)
        dtype = _first_tensor_dtype(source_output)
        label = _torch_dtype_label(dtype) if dtype in {torch.float16, torch.bfloat16, torch.float32} else _example_dtype_label(task_inputs)
        self._source_dtype_cache[task_dir] = label
        return label


class ProgramSynthesisLoop:
    """Classic enumerate-and-check synthesis loop."""

    def __init__(
        self,
        generator: CandidateGenerator | None = None,
        verifier: CandidateVerifier | None = None,
        config: SynthesisConfig | None = None,
    ) -> None:
        self.config = config or SynthesisConfig()
        self.generator = generator or SourcePatchCandidateGenerator()
        self.verifier = verifier or CandidateVerifier()

    def run(self, inputs: SynthesisInputs, function_name: str) -> "CandidateSynthesis":
        attempts: list[dict[str, Any]] = []
        candidates = self.generator.generate(inputs, function_name)
        for index, candidate in enumerate(candidates):
            if index >= self.config.max_candidates:
                return CandidateSynthesis(
                    status="unavailable",
                    reason=f"candidate limit reached: {self.config.max_candidates}",
                    attempts=tuple(attempts),
                )
            verification = self.verifier.verify(candidate, inputs, function_name)
            attempts.append(
                {
                    "candidate": candidate.summary(),
                    "verification": verification.summary(),
                }
            )
            if verification.passed:
                return CandidateSynthesis(
                    status="available",
                    candidate_source=candidate.artifact_source or candidate.source,
                    verification=verification.summary(),
                    attempts=tuple(attempts),
                )

        reason = "candidate generator produced no candidates" if not attempts else "no candidate passed verification"
        return CandidateSynthesis(status="unavailable", reason=reason, attempts=tuple(attempts))


@dataclass(frozen=True)
class CandidateSynthesis:
    """Result of the source mutation stage."""

    status: str
    candidate_source: str | None = None
    # Explains unavailable/failed synthesis without raising through generate().
    reason: str | None = None
    verification: dict | None = None
    attempts: tuple[dict[str, Any], ...] = ()

    def summary(self) -> dict:
        result: dict[str, Any] = {"status": self.status}
        if self.reason:
            result["reason"] = self.reason
        if self.verification:
            result["verification"] = self.verification
        if self.attempts:
            result["attempts"] = list(self.attempts)
        return result


def synthesize_candidate_for_task(
    synthesis_inputs: SynthesisInputs,
    function_name: str = "generated_kernel",
    generator: CandidateGenerator | None = None,
    verifier: CandidateVerifier | None = None,
    config: SynthesisConfig | None = None,
) -> CandidateSynthesis:
    """Run the synthesis search framework over the collected evidence."""
    loop = ProgramSynthesisLoop(generator=generator, verifier=verifier, config=config)
    return loop.run(synthesis_inputs, function_name)


def synthesize_patch(
    inputs: SynthesisInputs,
    function_name: str,
) -> SynthesisPatch | None:
    """Synthesize semantic delta splices from collected evidence.

    This is the concrete synthesis hook. `inputs` contains the single witness
    input, parsed source.py, source Triton runtime values, execution
    correspondence, and lowered delta programs. Graph overlays and FX debug
    captures stay outside this boundary. A real strategy should return a
    value-flow splice patch; returning None means no candidate is available yet.
    """
    return next(iter(enumerate_synthesis_patches(inputs, function_name=function_name)), None)


def _render_artifact_source(inputs: SynthesisInputs, patch: SynthesisPatch, function_name: str) -> str:
    try:
        return render_candidate_artifact_source(
            inputs.source_program,
            patch,
            function_name=function_name,
        )
    except NoPublicArtifactEntrypointError:
        return render_candidate_source(inputs.source_program, patch, function_name=function_name)
    except UnsupportedArtifactEntrypointError as exc:
        raise UnsupportedSynthesisError(str(exc)) from exc


def enumerate_synthesis_patches(
    inputs: SynthesisInputs,
    function_name: str,
) -> Iterable[SynthesisPatch]:
    """Enumerate source value-flow splice candidates from compiled delta programs."""
    del function_name
    for lowering_index, lowering in enumerate(inputs.delta_lowerings):
        if lowering.loop_body is None:
            continue
        try:
            computation = compile_loop_body_delta(lowering.loop_body)
            helper_name = _fresh_helper_name(inputs.source_program, lowering_index)
            helper_function = _compile_delta_helper_function(helper_name, computation)
        except UnsupportedDeltaSemanticsError as exc:
            raise UnsupportedSynthesisError(str(exc)) from exc
        yielded = False
        for splice in _enumerate_replacement_delta_splices(inputs, computation, lowering, helper_name):
            yielded = True
            yield SynthesisPatch(
                splices=(splice,),
                helper_functions=(helper_function,),
                metadata={
                    "strategy": "delta_helper_compiler",
                    "delta_region": lowering.region.summary(),
                    "delta_computation": computation.summary(),
                },
            )
        for splice in _enumerate_delta_splices(inputs, computation, lowering, helper_name):
            yielded = True
            yield SynthesisPatch(
                splices=(splice,),
                helper_functions=(helper_function,),
                metadata={
                    "strategy": "delta_helper_compiler",
                    "delta_region": lowering.region.summary(),
                    "delta_computation": computation.summary(),
                },
            )
        if not yielded:
            raise UnsupportedSynthesisError("no source binding candidates for compiled delta")


def _enumerate_delta_splices(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
) -> Iterable[DeltaSplice]:
    failures: list[str] = []
    yielded = False
    for slot in _source_slot_candidates(inputs, computation, lowering):
        try:
            load_bindings = _load_bindings_for_slot(computation, slot)
            for index_bindings in _index_binding_candidates(inputs, computation, lowering, slot):
                bindings = {**load_bindings, **index_bindings}
                yielded = True
                yield _build_delta_splice(computation, lowering, helper_name, slot, bindings)
        except UnsupportedSynthesisError as exc:
            failures.append(f"{slot.value_name}@{slot.producer_node_id}: {exc}")
            continue
    if not yielded and failures:
        raise UnsupportedSynthesisError(
            "no source binding candidates for compiled delta; " + "; ".join(failures[:5])
        )


def _enumerate_replacement_delta_splices(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
) -> Iterable[DeltaSplice]:
    if lowering.region.kind != "replacement":
        return
    consumer_arg_index = _arg_index_from_role(lowering.region.target_consumer_role)
    if consumer_arg_index is None:
        return

    for input_slot in _source_slot_candidates(inputs, computation, lowering):
        try:
            site = _replacement_site_for_slot(inputs.source_program, input_slot, lowering, consumer_arg_index)
            if site is None:
                continue
            for load_bindings in _ranked_load_bindings_for_replacement(inputs, computation, lowering, input_slot):
                for index_bindings in _index_binding_candidates(inputs, computation, lowering, input_slot):
                    yield _build_replacement_delta_splice(
                        computation,
                        lowering,
                        helper_name,
                        site,
                        {**load_bindings, **index_bindings},
                    )
        except UnsupportedSynthesisError:
            continue


def _build_replacement_delta_splice(
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    site: _ReplacementSite,
    bindings: dict[str, ast.expr],
) -> DeltaSplice:
    helper_args = [
        ast.Name(id=placeholder, ctx=ast.Load())
        for placeholder in _helper_parameter_names(computation)
    ]
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=ast.Call(
            func=ast.Name(id=helper_name, ctx=ast.Load()),
            args=helper_args,
            keywords=[],
        ),
    )
    fragment = DeltaFragment(statements=(statement,), output_name=site.output_name)
    return DeltaSplice(
        cut=SourceCut(
            slot=SourceValueSlot(
                producer_node_id=site.input_slot.producer_node_id,
                consumer_node_id=site.consumer_node_id,
                value_name=site.output_name,
            ),
            input_holes=tuple(_source_holes_for_bindings(site.input_slot, computation)),
            dropped_node_ids=site.dropped_node_ids,
        ),
        fragment=fragment,
        bindings={
            "__slot_output": ast.Name(id=site.output_name, ctx=ast.Store()),
            **bindings,
        },
        metadata={
            "kind": "compiled_delta_replacement",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "target_consumer_role": lowering.region.target_consumer_role,
            "helper": helper_name,
        },
    )


def _replacement_site_for_slot(
    source_program: SourceProgram,
    input_slot: SourceValueSlot,
    lowering: DeltaLowering,
    consumer_arg_index: int,
) -> _ReplacementSite | None:
    block_info = _statement_block_for_node(source_program, input_slot.producer_node_id)
    if block_info is None:
        return None
    block, producer_index = block_info
    source_call_names = _source_call_names_for_target(lowering.region.target_consumer_op)
    if not source_call_names:
        return None

    for consumer_index in range(producer_index + 1, len(block)):
        call = _first_matching_call(block[consumer_index], source_call_names)
        if call is None or consumer_arg_index >= len(call.args):
            continue
        output_name = _argument_value_name(call.args[consumer_arg_index])
        if output_name is None:
            continue
        consumer_node_id = get_source_node_id(block[consumer_index])
        if consumer_node_id is None:
            continue
        boundary_index = _output_continuation_index(block, producer_index, consumer_index, output_name)
        dropped_node_ids = _replacement_dropped_nodes(
            source_program,
            block,
            producer_index,
            boundary_index,
            output_name,
            input_slot.value_name,
            input_slot.producer_node_id,
        )
        if dropped_node_ids:
            return _ReplacementSite(
                input_slot=input_slot,
                output_name=output_name,
                consumer_node_id=consumer_node_id,
                dropped_node_ids=dropped_node_ids,
            )
    return None


def _build_delta_splice(
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    slot: SourceValueSlot,
    bindings: dict[str, ast.expr],
) -> DeltaSplice:
    helper_args = [
        ast.Name(id=placeholder, ctx=ast.Load())
        for placeholder in _helper_parameter_names(computation)
    ]

    value_name = slot.value_name
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=ast.Call(
            func=ast.Name(id=helper_name, ctx=ast.Load()),
            args=helper_args,
            keywords=[],
        ),
    )
    fragment = DeltaFragment(statements=(statement,), output_name=value_name)
    return DeltaSplice(
        cut=SourceCut(
            slot=slot,
            input_holes=tuple(_source_holes_for_bindings(slot, computation)),
        ),
        fragment=fragment,
        bindings={
            "__slot_output": ast.Name(id=value_name, ctx=ast.Store()),
            **bindings,
        },
        metadata={
            "kind": "compiled_delta_expression",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "helper": helper_name,
        },
    )


def _compile_delta_helper_function(helper_name: str, computation: DeltaComputation) -> ast.FunctionDef:
    parameter_names = _helper_parameter_names(computation)
    bindings = {name: ast.Name(id=name, ctx=ast.Load()) for name in parameter_names}
    return ast.FunctionDef(
        name=helper_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in parameter_names],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[ast.Return(value=_delta_expr_to_ast(computation.value, bindings))],
        decorator_list=[_parse_expr("triton.jit")],
        returns=None,
        type_comment=None,
    )


def _helper_parameter_names(computation: DeltaComputation) -> list[str]:
    return [
        *(_load_placeholder(buffer) for buffer in sorted(_collect_load_buffers(computation.value))),
        *(_index_placeholder(symbol) for symbol in sorted(_collect_index_symbols(computation.value))),
    ]


def _source_slot_candidates(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> Iterable[SourceValueSlot]:
    seen: set[SourceNodeId] = set()
    correspondence_slot = _source_slot_from_correspondence(inputs, lowering)
    if correspondence_slot is not None:
        seen.add(correspondence_slot.producer_node_id)
        yield correspondence_slot

    for snapshot in inputs.source_runtime.capture.snapshots:
        if snapshot.source_node_id is None or snapshot.source_node_id in seen:
            continue
        if not _slot_rank_is_compatible(snapshot, computation, lowering):
            continue
        source_info = inputs.source_program.source_map.get(snapshot.source_node_id)
        if source_info is None or source_info.kind != "assignment":
            continue
        value_name = snapshot.assigned_name or source_info.name
        if value_name is None:
            continue
        seen.add(snapshot.source_node_id)
        yield SourceValueSlot(
            producer_node_id=snapshot.source_node_id,
            consumer_node_id=_next_statement_after_node(inputs.source_program, snapshot.source_node_id),
            value_name=str(value_name),
        )


def _source_slot_from_correspondence(inputs: SynthesisInputs, lowering: DeltaLowering) -> SourceValueSlot | None:
    match = next(
        (candidate for candidate in inputs.correspondence.matches if candidate.fx_node_id == lowering.region.source_anchor),
        None,
    )
    if match is None:
        return None
    source_info = inputs.source_program.source_map.get(match.source_node_id)
    if source_info is not None and source_info.kind != "assignment":
        return None
    value_name = match.debug.get("source_name") or (source_info.name if source_info is not None else None)
    if value_name is None:
        return None
    consumer_id = _next_statement_after_node(inputs.source_program, match.source_node_id)
    return SourceValueSlot(
        producer_node_id=match.source_node_id,
        consumer_node_id=consumer_id,
        value_name=str(value_name),
    )


def _load_bindings_for_slot(computation: DeltaComputation, slot: SourceValueSlot) -> dict[str, ast.expr]:
    load_buffers = sorted(_collect_load_buffers(computation.value))
    if not load_buffers:
        return {}
    if len(load_buffers) > 1:
        raise UnsupportedSynthesisError(f"multiple delta input buffers are not bound yet: {load_buffers}")
    return {
        _load_placeholder(load_buffers[0]): ast.Name(id=slot.value_name, ctx=ast.Load()),
    }


def _ranked_load_bindings_for_replacement(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    slot: SourceValueSlot,
) -> Iterable[dict[str, ast.expr]]:
    load_buffers = sorted(_collect_load_buffers(computation.value))
    if not load_buffers:
        yield {}
        return
    if len(load_buffers) > 1:
        raise UnsupportedSynthesisError(f"multiple delta input buffers are not bound yet: {load_buffers}")

    placeholder = _load_placeholder(load_buffers[0])
    for expr in _ranked_source_value_exprs(inputs, lowering, slot):
        yield {placeholder: expr}


def _ranked_source_value_exprs(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    slot: SourceValueSlot,
) -> list[ast.expr]:
    slot_snapshot = _snapshot_for_source_node(inputs.source_runtime.capture.snapshots, slot.producer_node_id)
    if slot_snapshot is None:
        return [ast.Name(id=slot.value_name, ctx=ast.Load())]

    candidates = _source_value_expr_candidates(inputs, slot, slot_snapshot)
    target = _target_anchor_array(lowering)
    if target is None:
        return [expr for expr, _value in candidates]

    scored = [
        (_best_tile_error(value, target), index, expr)
        for index, (expr, value) in enumerate(candidates)
    ]
    scored.sort(key=lambda item: (item[0], item[1]))
    return [expr for _score, _index, expr in scored]


def _source_value_expr_candidates(
    inputs: SynthesisInputs,
    slot: SourceValueSlot,
    slot_snapshot: ValueSnapshot,
) -> list[tuple[ast.expr, np.ndarray]]:
    base_value = _as_float_array(slot_snapshot.value)
    if base_value is None:
        return [(ast.Name(id=slot.value_name, ctx=ast.Load()), np.asarray(0.0))]

    candidates: list[tuple[ast.expr, np.ndarray]] = []
    seen: set[str] = set()

    def add(expr: ast.expr, value: np.ndarray) -> None:
        key = ast.unparse(ast.fix_missing_locations(copy.deepcopy(expr)))
        if key in seen:
            return
        seen.add(key)
        candidates.append((expr, value))

    base_expr = ast.Name(id=slot.value_name, ctx=ast.Load())
    add(base_expr, base_value)

    in_scope = set(_in_scope_names(inputs.source_program, slot.producer_node_id))
    constants = _source_float_constants(inputs.source_program)
    for scalar_name in _runtime_float_scalar_names(slot_snapshot, in_scope):
        scalar_value = float(slot_snapshot.loop_vars[scalar_name])
        scaled_expr = ast.BinOp(
            left=ast.Name(id=slot.value_name, ctx=ast.Load()),
            op=ast.Mult(),
            right=ast.Name(id=scalar_name, ctx=ast.Load()),
        )
        scaled_value = base_value * scalar_value
        add(scaled_expr, scaled_value)
        for constant in constants:
            constant_expr = ast.Constant(value=constant)
            add(
                ast.BinOp(left=copy.deepcopy(scaled_expr), op=ast.Mult(), right=copy.deepcopy(constant_expr)),
                scaled_value * constant,
            )
            add(
                ast.BinOp(left=copy.deepcopy(scaled_expr), op=ast.Div(), right=copy.deepcopy(constant_expr)),
                scaled_value / constant,
            )
    return candidates


def _runtime_float_scalar_names(snapshot: ValueSnapshot, in_scope: set[str]) -> list[str]:
    names: list[str] = []
    for name, value in snapshot.loop_vars.items():
        if name not in in_scope or name in names or isinstance(value, bool):
            continue
        if isinstance(value, float):
            names.append(name)
    return names


def _source_float_constants(source_program: SourceProgram) -> list[float]:
    constants: list[float] = []
    seen: set[float] = set()
    for node in ast.walk(source_program.ast):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, float):
            continue
        value = float(node.value)
        if not np.isfinite(value) or value == 0.0 or value == 1.0:
            continue
        if abs(value) > 1000:
            continue
        if value in seen:
            continue
        seen.add(value)
        constants.append(value)
    return constants


def _target_anchor_array(lowering: DeltaLowering) -> np.ndarray | None:
    if not lowering.placeholder_inputs:
        return None
    return _as_float_array(lowering.placeholder_inputs[0])


def _as_float_array(value: Any) -> np.ndarray | None:
    if torch.is_tensor(value):
        return value.detach().cpu().float().numpy()
    if isinstance(value, np.ndarray):
        return value.astype(np.float64, copy=False)
    if isinstance(value, np.generic):
        return np.asarray(value.item(), dtype=np.float64)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return np.asarray(value, dtype=np.float64)
    return None


def _best_tile_error(candidate: np.ndarray, target: np.ndarray) -> float:
    candidate = np.asarray(candidate, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if candidate.shape == target.shape:
        return _array_error(candidate, target)
    if candidate.ndim > target.ndim:
        return float("inf")
    if candidate.ndim == 0:
        return _array_error(candidate, target)

    best = float("inf")
    for axes in combinations(range(target.ndim), candidate.ndim):
        if any(target.shape[axis] < candidate.shape[index] for index, axis in enumerate(axes)):
            continue
        axis_positions = {axis: index for index, axis in enumerate(axes)}
        ranges = []
        for axis, size in enumerate(target.shape):
            candidate_axis = axis_positions.get(axis)
            if candidate_axis is None:
                ranges.append(range(size))
            else:
                ranges.append(range(size - candidate.shape[candidate_axis] + 1))
        for positions in product(*ranges):
            slices: list[slice | int] = []
            for axis, position in enumerate(positions):
                candidate_axis = axis_positions.get(axis)
                if candidate_axis is None:
                    slices.append(position)
                else:
                    slices.append(slice(position, position + candidate.shape[candidate_axis]))
            best = min(best, _array_error(candidate, target[tuple(slices)]))
    return best


def _array_error(actual: np.ndarray, expected: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    finite = np.isfinite(actual) & np.isfinite(expected)
    if not np.any(finite):
        return float("inf")
    diff = np.max(np.abs(actual[finite] - expected[finite]))
    scale = max(1e-12, float(np.max(np.abs(expected[finite]))))
    return float(diff / scale)


def _slot_rank_is_compatible(
    snapshot: ValueSnapshot,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> bool:
    index_symbols = _semantic_index_symbols(computation, lowering)
    if not index_symbols:
        return True
    return len(snapshot.shape) == len(index_symbols)


def _index_bindings_for_source(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    slot: SourceValueSlot,
) -> dict[str, ast.expr]:
    return next(iter(_index_binding_candidates(inputs, computation, None, slot)), {})


def _index_binding_candidates(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering | None,
    slot: SourceValueSlot,
) -> Iterable[dict[str, ast.expr]]:
    index_symbols = _semantic_index_symbols(computation, lowering)
    if not index_symbols:
        yield {}
        return

    slot_snapshot = _snapshot_for_source_node(inputs.source_runtime.capture.snapshots, slot.producer_node_id)
    if slot_snapshot is None:
        raise UnsupportedSynthesisError(f"no runtime snapshot for source slot {slot.producer_node_id!r}")

    if len(slot_snapshot.shape) < len(index_symbols):
        raise UnsupportedSynthesisError(
            f"source slot rank {len(slot_snapshot.shape)} cannot bind {len(index_symbols)} delta indexes"
        )

    candidate_lists = [
        _coordinate_candidates_for_axis(inputs, slot_snapshot, slot, axis)
        for axis in range(len(index_symbols))
    ]
    missing = [symbol for symbol, candidates in zip(index_symbols, candidate_lists, strict=True) if not candidates]
    if missing:
        raise UnsupportedSynthesisError("no source coordinate candidates for delta indexes: " + ", ".join(missing))

    for candidate_tuple in product(*candidate_lists):
        yield {
            _index_placeholder(symbol): expr
            for symbol, expr in zip(index_symbols, candidate_tuple, strict=True)
        }


def _source_holes_for_bindings(slot: SourceValueSlot, computation: DeltaComputation):
    for buffer in sorted(_collect_load_buffers(computation.value)):
        yield SourceValueHole(_load_placeholder(buffer), source_node_id=slot.producer_node_id, value_name=slot.value_name)
    for symbol in sorted(_collect_index_symbols(computation.value)):
        yield SourceValueHole(_index_placeholder(symbol), value_name=symbol)


def _semantic_index_symbols(computation: DeltaComputation, lowering: DeltaLowering | None) -> list[str]:
    symbols = _collect_index_symbols(computation.value)
    if not symbols:
        return []
    if lowering is None or lowering.loop_body is None:
        return sorted(symbols)
    ordered_loop_symbols = sorted(lowering.loop_body.var_ranges, key=_loop_symbol_sort_key)
    ordered = [symbol for symbol in ordered_loop_symbols if symbol in symbols]
    ordered.extend(symbol for symbol in sorted(symbols) if symbol not in ordered)
    return ordered


def _loop_symbol_sort_key(symbol: str) -> tuple[int, str]:
    if len(symbol) > 1 and symbol[0] == "p" and symbol[1:].isdigit():
        return int(symbol[1:]), symbol
    return 10_000, symbol


def _snapshot_for_source_node(snapshots: list[ValueSnapshot], source_node_id: SourceNodeId) -> ValueSnapshot | None:
    return next((snapshot for snapshot in snapshots if snapshot.source_node_id == source_node_id), None)


def _coordinate_candidates_for_axis(
    inputs: SynthesisInputs,
    slot_snapshot: ValueSnapshot,
    slot: SourceValueSlot,
    axis: int,
) -> list[ast.expr]:
    del slot
    in_scope_names = _in_scope_names(inputs.source_program, slot_snapshot.source_node_id)
    if not in_scope_names:
        return []
    in_scope = set(in_scope_names)
    dim = slot_snapshot.shape[axis]
    vector_names = _runtime_vector_names(inputs.source_runtime.capture.snapshots, in_scope, dim)
    scalar_names = _runtime_scalar_names(slot_snapshot, in_scope)

    candidates: list[ast.expr] = []
    seen: set[str] = set()

    def add_expr(expr: ast.expr) -> None:
        key = ast.unparse(expr)
        if key in seen:
            return
        seen.add(key)
        candidates.append(expr)

    for vector_name in vector_names:
        vector_expr = _broadcast_axis_expr(vector_name, axis, len(slot_snapshot.shape))
        add_expr(vector_expr)

    for vector_name in vector_names:
        vector_suffix = _name_suffix(vector_name)
        vector_expr = _broadcast_axis_expr(vector_name, axis, len(slot_snapshot.shape))
        for scalar_name in scalar_names:
            if scalar_name == vector_name:
                continue
            if _name_suffix(scalar_name) != vector_suffix:
                continue
            add_expr(ast.BinOp(left=ast.Name(id=scalar_name, ctx=ast.Load()), op=ast.Add(), right=copy.deepcopy(vector_expr)))

    return candidates


def _runtime_vector_names(snapshots: list[ValueSnapshot], in_scope: set[str], dim: int) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for snapshot in snapshots:
        name = snapshot.assigned_name or snapshot.name
        if name in seen or name not in in_scope:
            continue
        if snapshot.shape != (dim,):
            continue
        seen.add(name)
        names.append(name)
    return names


def _runtime_scalar_names(slot_snapshot: ValueSnapshot, in_scope: set[str]) -> list[str]:
    names: list[str] = []
    for name in slot_snapshot.loop_vars:
        if name in in_scope and name not in names:
            names.append(name)
    return names


def _broadcast_axis_expr(name: str, axis: int, rank: int) -> ast.expr:
    if rank == 1:
        return ast.Name(id=name, ctx=ast.Load())
    slices: list[ast.expr | None] = [None] * rank
    slices[axis] = ast.Slice(lower=None, upper=None, step=None)
    return ast.Subscript(
        value=ast.Name(id=name, ctx=ast.Load()),
        slice=ast.Tuple(elts=[_slice_to_ast(item) for item in slices], ctx=ast.Load()),
        ctx=ast.Load(),
    )


def _slice_to_ast(value: ast.expr | None) -> ast.expr:
    if value is None:
        return ast.Constant(value=None)
    return value


def _name_suffix(name: str) -> str:
    return name.rsplit("_", 1)[-1]


def _in_scope_names(source_program: SourceProgram, source_node_id: SourceNodeId | None) -> list[str]:
    if source_node_id is None:
        return []
    source_info = source_program.source_map.get(source_node_id)
    if source_info is None:
        return []
    function = source_program.functions.get(source_info.function_name)
    if function is None:
        return []
    initial = [arg.arg for arg in function.node.args.args]
    names = _in_scope_names_from_statements(function.node.body, source_node_id, initial)
    return names or []


def _in_scope_names_from_statements(
    statements: list[ast.stmt],
    source_node_id: SourceNodeId,
    incoming: list[str],
) -> list[str] | None:
    names = list(incoming)
    for stmt in statements:
        if get_source_node_id(stmt) == source_node_id:
            return names

        nested_incoming = list(names)
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            _append_unique(nested_incoming, _target_names(stmt.target))
            found = _in_scope_names_from_statements(stmt.body, source_node_id, nested_incoming)
            if found is not None:
                return found
            found = _in_scope_names_from_statements(stmt.orelse, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, (ast.While, ast.If)):
            found = _in_scope_names_from_statements(stmt.body, source_node_id, names)
            if found is not None:
                return found
            found = _in_scope_names_from_statements(stmt.orelse, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            found = _in_scope_names_from_statements(stmt.body, source_node_id, names)
            if found is not None:
                return found
        elif isinstance(stmt, ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                found = _in_scope_names_from_statements(body, source_node_id, names)
                if found is not None:
                    return found

        _append_unique(names, _assigned_names(stmt))
    return None


def _append_unique(names: list[str], additions: Iterable[str]) -> None:
    for name in additions:
        if name not in names:
            names.append(name)


def _assigned_names(stmt: ast.stmt) -> list[str]:
    if isinstance(stmt, ast.Assign):
        return [name for target in stmt.targets for name in _target_names(target)]
    if isinstance(stmt, ast.AnnAssign):
        return _target_names(stmt.target)
    if isinstance(stmt, ast.AugAssign):
        return _target_names(stmt.target)
    return []


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for item in target.elts for name in _target_names(item)]
    return []


def _delta_expr_to_ast(expr: DeltaExpr | object, bindings: dict[str, ast.expr]) -> ast.expr:
    if not isinstance(expr, DeltaExpr):
        return _literal_expr(expr)

    if expr.op == "load" and len(expr.args) == 2:
        placeholder = _load_placeholder(str(expr.args[0]))
        if placeholder not in bindings:
            raise UnsupportedSynthesisError(f"no source binding for delta load buffer {expr.args[0]!r}")
        return copy.deepcopy(bindings[placeholder])

    if expr.op == "index" and len(expr.args) == 1:
        placeholder = _index_placeholder(str(expr.args[0]))
        if placeholder not in bindings:
            raise UnsupportedSynthesisError(f"no source binding for delta index {expr.args[0]!r}")
        return copy.deepcopy(bindings[placeholder])

    if expr.op == "where" and len(expr.args) == 3:
        return ast.Call(
            func=_parse_expr("tl.where"),
            args=[
                _delta_expr_to_ast(expr.args[0], bindings),
                _delta_expr_to_ast(expr.args[1], bindings),
                _delta_expr_to_ast(expr.args[2], bindings),
            ],
            keywords=[],
        )

    if expr.op == "logical_not" and len(expr.args) == 1:
        return ast.UnaryOp(op=ast.Invert(), operand=_delta_expr_to_ast(expr.args[0], bindings))

    if expr.op == "neg" and len(expr.args) == 1:
        return ast.UnaryOp(op=ast.USub(), operand=_delta_expr_to_ast(expr.args[0], bindings))

    if expr.op in {"tanh", "sigmoid", "exp", "relu"} and len(expr.args) == 1:
        return _unary_math_expr_to_ast(expr.op, _delta_expr_to_ast(expr.args[0], bindings))

    if expr.op in {"le", "lt", "ge", "gt", "eq"} and len(expr.args) == 2:
        return ast.Compare(
            left=_delta_expr_to_ast(expr.args[0], bindings),
            ops=[_compare_operator(expr.op)],
            comparators=[_delta_expr_to_ast(expr.args[1], bindings)],
        )

    if (
        expr.op
        in {"logical_and", "logical_or", "bitwise_and", "bitwise_or", "add", "sub", "mul", "truediv", "floordiv", "mod"}
        and len(expr.args) == 2
    ):
        return ast.BinOp(
            left=_delta_expr_to_ast(expr.args[0], bindings),
            op=_binary_operator(expr.op),
            right=_delta_expr_to_ast(expr.args[1], bindings),
        )

    raise UnsupportedSynthesisError(f"unsupported compiled delta expression op: {expr.op}")


def _collect_load_buffers(expr: DeltaExpr | object) -> set[str]:
    if not isinstance(expr, DeltaExpr):
        return set()
    buffers = {str(expr.args[0])} if expr.op == "load" and expr.args else set()
    for arg in expr.args:
        buffers.update(_collect_load_buffers(arg))
    return buffers


def _collect_index_symbols(expr: DeltaExpr | object) -> set[str]:
    if not isinstance(expr, DeltaExpr):
        return set()
    symbols = {str(expr.args[0])} if expr.op == "index" and expr.args else set()
    if expr.op == "load":
        return symbols
    for arg in expr.args:
        symbols.update(_collect_index_symbols(arg))
    return symbols


def _load_placeholder(buffer: str) -> str:
    return f"__load_{_identifier_suffix(buffer)}"


def _index_placeholder(symbol: str) -> str:
    return f"__index_{_identifier_suffix(symbol)}"


def _identifier_suffix(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)


def _arg_index_from_role(role: str) -> int | None:
    prefix = "arg:"
    if not role.startswith(prefix):
        return None
    suffix = role[len(prefix):]
    return int(suffix) if suffix.isdigit() else None


def _source_call_names_for_target(target_consumer_op: str) -> set[str]:
    if target_consumer_op in {"aten::matmul", "aten::mm", "aten::bmm"}:
        return {"tl.dot"}
    return set()


def _statement_block_for_node(
    source_program: SourceProgram,
    node_id: SourceNodeId,
) -> tuple[list[ast.stmt], int] | None:
    for function in source_program.functions.values():
        found = _statement_block_for_node_in_statements(function.node.body, node_id)
        if found is not None:
            return found
    return None


def _statement_block_for_node_in_statements(
    statements: list[ast.stmt],
    node_id: SourceNodeId,
) -> tuple[list[ast.stmt], int] | None:
    for index, stmt in enumerate(statements):
        if get_source_node_id(stmt) == node_id:
            return statements, index
        for body in _nested_statement_lists(stmt):
            found = _statement_block_for_node_in_statements(body, node_id)
            if found is not None:
                return found
    return None


def _first_matching_call(stmt: ast.stmt, call_names: set[str]) -> ast.Call | None:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call) and _ast_call_name(node.func) in call_names:
            return node
    return None


def _ast_call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _ast_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


def _argument_value_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return None


def _output_continuation_index(
    block: list[ast.stmt],
    producer_index: int,
    consumer_index: int,
    output_name: str,
) -> int:
    for index in range(producer_index + 1, consumer_index):
        stmt = block[index]
        if output_name in _assigned_names(stmt) and output_name in _used_names(stmt):
            return index
    return consumer_index


def _replacement_dropped_nodes(
    source_program: SourceProgram,
    block: list[ast.stmt],
    producer_index: int,
    boundary_index: int,
    output_name: str,
    input_name: str,
    producer_node_id: SourceNodeId,
) -> tuple[SourceNodeId, ...]:
    prior_names = set(_in_scope_names(source_program, producer_node_id))
    prior_names.add(input_name)
    drop_indices = _backward_replacement_slice(block, producer_index, boundary_index, output_name, input_name)
    removed_names = _new_names_from_dropped_statements(block, drop_indices, prior_names, {input_name, output_name})

    for index in range(producer_index + 1, len(block)):
        if index in drop_indices:
            continue
        if _used_names(block[index]) & removed_names:
            node_id = get_source_node_id(block[index])
            if node_id is None:
                continue
            drop_indices.add(index)
            removed_names.update(
                name
                for name in _assigned_names(block[index])
                if name not in prior_names and name not in {input_name, output_name}
            )

    return tuple(
        node_id
        for index, stmt in enumerate(block)
        if index in drop_indices and (node_id := get_source_node_id(stmt)) is not None
    )


def _backward_replacement_slice(
    block: list[ast.stmt],
    producer_index: int,
    boundary_index: int,
    output_name: str,
    input_name: str,
) -> set[int]:
    del input_name
    needed = {output_name}
    drop_indices: set[int] = set()
    for index in reversed(range(producer_index + 1, boundary_index)):
        stmt = block[index]
        assigned = set(_assigned_names(stmt))
        if not assigned & needed:
            continue
        if get_source_node_id(stmt) is None:
            continue
        drop_indices.add(index)
        needed.difference_update(assigned)
        needed.update(_used_names(stmt))
    return drop_indices


def _new_names_from_dropped_statements(
    block: list[ast.stmt],
    drop_indices: set[int],
    prior_names: set[str],
    preserved_names: set[str],
) -> set[str]:
    removed: set[str] = set()
    for index in drop_indices:
        for name in _assigned_names(block[index]):
            if name not in prior_names and name not in preserved_names:
                removed.add(name)
    return removed


def _used_names(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _next_statement_after_node(source_program: SourceProgram, node_id: SourceNodeId) -> SourceNodeId | None:
    for function in source_program.functions.values():
        next_id = _next_statement_after_node_in_statements(function.node.body, node_id)
        if next_id is not None:
            return next_id
    return None


def _next_statement_after_node_in_statements(statements: list[ast.stmt], node_id: SourceNodeId) -> SourceNodeId | None:
    for index, stmt in enumerate(statements):
        if get_source_node_id(stmt) == node_id:
            for candidate in statements[index + 1:]:
                candidate_id = get_source_node_id(candidate)
                if candidate_id is not None:
                    return candidate_id
            return None
        for body in _nested_statement_lists(stmt):
            next_id = _next_statement_after_node_in_statements(body, node_id)
            if next_id is not None:
                return next_id
    return None


def _nested_statement_lists(stmt: ast.stmt) -> tuple[list[ast.stmt], ...]:
    bodies: list[list[ast.stmt]] = []
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.If)):
        bodies.extend([stmt.body, stmt.orelse])
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        bodies.append(stmt.body)
    if isinstance(stmt, ast.Try):
        bodies.extend([stmt.body, stmt.orelse, stmt.finalbody])
        bodies.extend(handler.body for handler in stmt.handlers)
    return tuple(bodies)


def _compare_operator(op: str) -> ast.cmpop:
    mapping: dict[str, ast.cmpop] = {
        "le": ast.LtE(),
        "lt": ast.Lt(),
        "ge": ast.GtE(),
        "gt": ast.Gt(),
        "eq": ast.Eq(),
    }
    return mapping[op]


def _binary_operator(op: str) -> ast.operator:
    mapping: dict[str, ast.operator] = {
        "logical_and": ast.BitAnd(),
        "logical_or": ast.BitOr(),
        "bitwise_and": ast.BitAnd(),
        "bitwise_or": ast.BitOr(),
        "add": ast.Add(),
        "sub": ast.Sub(),
        "mul": ast.Mult(),
        "truediv": ast.Div(),
        "floordiv": ast.FloorDiv(),
        "mod": ast.Mod(),
    }
    return mapping[op]


def _unary_math_expr_to_ast(op: str, operand: ast.expr) -> ast.expr:
    if op == "tanh":
        doubled = ast.BinOp(left=ast.Constant(value=2.0), op=ast.Mult(), right=copy.deepcopy(operand))
        return ast.BinOp(
            left=ast.BinOp(
                left=ast.Constant(value=2.0),
                op=ast.Mult(),
                right=ast.Call(func=_parse_expr("tl.sigmoid"), args=[doubled], keywords=[]),
            ),
            op=ast.Sub(),
            right=ast.Constant(value=1.0),
        )
    if op == "relu":
        return ast.Call(func=_parse_expr("tl.maximum"), args=[operand, ast.Constant(value=0.0)], keywords=[])
    return ast.Call(func=_parse_expr(f"tl.{op}"), args=[operand], keywords=[])


def _literal_expr(value: object) -> ast.expr:
    if value == float("-inf"):
        return _parse_expr('-float("inf")')
    return ast.Constant(value=value)


def _parse_expr(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


def _fresh_helper_name(source_program: SourceProgram, preferred_index: int) -> str:
    taken = _top_level_defined_names(source_program.ast)
    index = max(0, preferred_index)
    while True:
        candidate = f"_kernmorph_delta_{index}"
        if candidate not in taken:
            return candidate
        index += 1


def _top_level_defined_names(module_ast: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in module_ast.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for target in targets:
                names.update(_target_names(target))
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
    return names


def _load_candidate_function(source: str, function_name: str, candidate_name: str):
    digest = hashlib.sha1(f"{candidate_name}\n{source}".encode("utf-8")).hexdigest()[:12]
    module_name = f"_kernmorph_candidate_{digest}"
    filename = f"<{module_name}.py>"
    module = ModuleType(module_name)
    module.__file__ = filename
    sys.modules[module_name] = module
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, "exec"), module.__dict__)
    try:
        candidate_fn = getattr(module, function_name)
    except AttributeError as exc:
        raise AttributeError(f"candidate {candidate_name!r} does not define {function_name}()") from exc
    if not callable(candidate_fn):
        raise TypeError(f"candidate {candidate_name!r}:{function_name} is not callable")
    return candidate_fn


def _load_callable_from_file(path: Path, function_name: str):
    module = _load_module_from_file(path)
    try:
        fn = getattr(module, function_name)
    except AttributeError as exc:
        raise AttributeError(f"{path} must define {function_name}()") from exc
    if not callable(fn):
        raise TypeError(f"{path}:{function_name} is not callable")
    return fn


def _load_module_from_file(path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"missing module file: {path}")
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_kernmorph_verify_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clone_task_inputs(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(_clone_value(value) for value in inputs)


def _clone_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(_clone_value(item) for item in value)
    if isinstance(value, list):
        return [_clone_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_value(item) for key, item in value.items()}
    return copy.deepcopy(value)


def _align_outputs_for_compare(actual: Any, expected: Any, dtype_label: str) -> tuple[Any, Any]:
    dtype = _dtype_for_label(dtype_label)
    return _cast_floating_tensors(actual, dtype), _cast_floating_tensors(expected, dtype)


def _cast_floating_tensors(value: Any, dtype: torch.dtype) -> Any:
    if torch.is_tensor(value):
        return value.to(dtype=dtype) if value.is_floating_point() else value
    if isinstance(value, tuple):
        return tuple(_cast_floating_tensors(item, dtype) for item in value)
    if isinstance(value, list):
        return [_cast_floating_tensors(item, dtype) for item in value]
    if isinstance(value, dict):
        return {key: _cast_floating_tensors(item, dtype) for key, item in value.items()}
    return value


def _dtype_for_label(dtype_label: str) -> torch.dtype:
    labels = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if dtype_label not in labels:
        raise ValueError(f"unsupported metrics dtype label: {dtype_label}")
    return labels[dtype_label]


def _example_dtype_label(task_inputs: tuple[Any, ...]) -> str:
    for value in task_inputs:
        dtype = _first_tensor_dtype(value)
        if dtype is not None:
            return _torch_dtype_label(dtype)
    raise ValueError("witness input does not contain a tensor dtype for metrics.compare")


def _first_tensor_dtype(value: Any) -> torch.dtype | None:
    if torch.is_tensor(value):
        return value.dtype
    if isinstance(value, (tuple, list)):
        for item in value:
            dtype = _first_tensor_dtype(item)
            if dtype is not None:
                return dtype
    if isinstance(value, dict):
        for item in value.values():
            dtype = _first_tensor_dtype(item)
            if dtype is not None:
                return dtype
    return None


def _torch_dtype_label(dtype: torch.dtype) -> str:
    labels = {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
    }
    if dtype not in labels:
        raise ValueError(f"unsupported witness dtype for metrics.compare: {dtype}")
    return labels[dtype]
