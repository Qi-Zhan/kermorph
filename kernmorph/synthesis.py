from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import linecache
import math
import sys
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any
from typing import Protocol

import torch

from benchmarks.lib.config import load_model_config, load_task_spec
from benchmarks.lib.tasks import load_inputs, load_metrics, load_reference
from kernmorph.artifacts import ArtifactAdapter
from kernmorph.delta_region import DeltaLowering
from kernmorph.delta_semantics import (
    DeltaComputation,
    DeltaExpr,
    UnsupportedDeltaSemanticsError,
    compile_loop_body_delta,
)
from kernmorph.correspondence import ExecutionCorrespondence
from kernmorph.contribution_domain import nonzero_support
from kernmorph.loop_neutrality import prove_zero_loop_continuation
from kernmorph.inductor_bridge import InductorExpr, InductorInputBuffer, InductorLoopBody, InductorProgram
from kernmorph.scalars import ScalarEnvironment
from kernmorph.source_ir import (
    DeltaFragment,
    DeltaSplice,
    KernelArgument,
    LoopDomainRefinement,
    SourceCut,
    SourceNodeId,
    SourceProgram,
    SourceValueHole,
    SourceValueSlot,
    SynthesisPatch,
    apply_patch_ast,
    NoPublicArtifactEntrypointError,
    UnsupportedArtifactEntrypointError,
    get_source_expr_id,
    get_source_node_id,
    render_candidate_artifact_source,
    render_candidate_source,
)
from kernmorph.source_bindings import SourceBindingContext, build_source_binding_context
from kernmorph.source_runtime import SourceRuntimeCaptureResult
from kernmorph.source_values import SourceValueEdge, SourceValueGraph, build_source_value_graph
from kernmorph.tile_domain import (
    UnsupportedTileDomainRefinementError,
    infer_loop_domain_refinements,
    merge_loop_domain_refinements,
)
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
    scalar_env: ScalarEnvironment = ScalarEnvironment()
    artifact_adapters: tuple[ArtifactAdapter, ...] = ()
    semantic_delta_present: bool = False

    def summary(self) -> dict:
        return {
            "source": summarize_source(self.source_program),
            "source_triton_value_capture": self.source_runtime.summary(),
            "execution_correspondence": self.correspondence.summary(),
            "scalar_environment": self.scalar_env.summary(),
            "delta_lowerings": [lowering.summary() for lowering in self.delta_lowerings],
            "artifact_adapters": [type(adapter).__name__ for adapter in self.artifact_adapters],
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
    ablation: str = "full"
    collect_stats: bool = False
    # Default algebraic contract, never inferred from finite witness samples.
    # False disables only the new zero-contribution analysis.
    assume_finite_math: bool = True


@dataclass
class SynthesisStats:
    """Lightweight counters for RQ3 synthesis-efficiency experiments."""

    ablation: str = "full"
    delta_groups: int = 0
    splice_options: int = 0
    rendered_candidates: int = 0
    verified_candidates: int = 0
    accepted_rank: int | None = None
    limit_reached: bool = False

    def summary(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ablation": self.ablation,
            "delta_groups": self.delta_groups,
            "splice_options": self.splice_options,
            "rendered_candidates": self.rendered_candidates,
            "verified_candidates": self.verified_candidates,
            "limit_reached": self.limit_reached,
        }
        if self.accepted_rank is not None:
            result["accepted_rank"] = self.accepted_rank
        return result


_COMPOSE_SPLICES_PER_LOWERING = 24
_MAX_SPLICES_PER_LOWERING = 64
_COMPOSE_MAX_SPLICES = 6
_COMPOSE_MAX_PATCHES = 128
_COMPOSE_BEAM_SIZE = 256
_MULTI_USE_FLOW_MAX_REWRITES = 4
_SOURCE_DELTA_SCALE_SYMBOL = "source_delta_scale"


@dataclass(frozen=True)
class _ReplacementSite:
    input_slot: SourceValueSlot
    output_name: str
    consumer_node_id: SourceNodeId
    dropped_node_ids: tuple[SourceNodeId, ...]


@dataclass(frozen=True)
class _OutputTailSite:
    input_slot: SourceValueSlot
    output_name: str
    consumer_node_id: SourceNodeId


@dataclass(frozen=True)
class _SpliceOption:
    splices: tuple[DeltaSplice, ...]


@dataclass(frozen=True)
class _LoweringSpliceGroup:
    group_key: tuple[int, int]
    lowering_index: int
    lowering: DeltaLowering
    computation: DeltaComputation | None
    helper_functions: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]
    options: tuple[_SpliceOption, ...]


@dataclass(frozen=True)
class _SelectedOption:
    group: _LoweringSpliceGroup
    option: _SpliceOption


@dataclass(frozen=True)
class _ConstantReplacementTarget:
    value: int
    expr: ast.expr
    label: str
    scalar_symbol: str | None = None


@dataclass(frozen=True)
class _ScaleBindingOption:
    bindings: dict[str, ast.expr]
    kernel_arguments: tuple[KernelArgument, ...] = ()


@dataclass(frozen=True)
class _ScaleExprOption:
    expr: ast.expr
    kernel_arguments: tuple[KernelArgument, ...] = ()


class CandidateGenerator(Protocol):
    """Enumerates candidate programs from synthesis inputs."""

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        ...


class SourcePatchCandidateGenerator:
    """Default synthesis strategy: turn collected evidence into value-flow splices."""

    def __init__(self, config: SynthesisConfig | None = None, stats: SynthesisStats | None = None) -> None:
        self.config = config or SynthesisConfig()
        self.stats = stats
        self.diagnostics: dict[str, Any] = {}

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        # A later run must not mutate a previous result's diagnostic record.
        self.diagnostics = {}
        if not inputs.delta_lowerings:
            if inputs.semantic_delta_present:
                raise UnsupportedSynthesisError("graph changes have no supported delta region; refusing no_delta candidate")
            patch = SynthesisPatch(splices=(), metadata={"strategy": "no_delta"})
            yield ProgramCandidate(
                name="no_delta_source",
                source=render_candidate_source(inputs.source_program, patch, function_name=function_name),
                artifact_source=_render_artifact_source(inputs, patch, function_name=function_name),
                metadata={"strategy": "no_delta", "patch": patch.summary()},
            )
            return

        for index, patch in enumerate(
            enumerate_synthesis_patches(inputs, function_name=function_name, config=self.config, stats=self.stats, diagnostics=self.diagnostics)
        ):
            if self.stats is not None:
                self.stats.rendered_candidates += 1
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
        if result.passed and candidate.artifact_source is not None:
            cases = (*cases, *self._verify_artifact_cases(candidate, inputs, function_name))
        passed = result.passed
        if passed and len(cases) > 1:
            passed = all(case.passed for case in cases)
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

    def _verify_artifact_cases(
        self,
        candidate: ProgramCandidate,
        inputs: SynthesisInputs,
        function_name: str,
    ) -> tuple[VerificationCaseResult, ...]:
        cases: list[VerificationCaseResult] = []
        with tempfile.TemporaryDirectory(prefix="kernmorph-artifact-verify-") as directory:
            candidate_path = Path(directory) / "candidate.py"
            candidate_path.write_text(candidate.artifact_source or candidate.source, encoding="utf-8")
            try:
                candidate_fn = _load_callable_from_file(candidate_path, function_name)
            except Exception as exc:  # noqa: BLE001 - verification setup errors are search results.
                return (VerificationCaseResult(status="error", label="artifact:load", reason=str(exc)),)

            cases.append(self._verify_artifact_witness_case(candidate_fn, inputs))
            if not cases[-1].passed:
                return tuple(cases)

            task_name = inputs.task_dir.name
            if (inputs.task_dir / "spec.py").exists():
                try:
                    task_spec = load_task_spec(task_name)
                    reference_fn = load_reference(task_name)
                    metrics = load_metrics(task_name)
                    make_inputs = load_inputs(task_name)
                except Exception as exc:  # noqa: BLE001 - official task setup must not be silently ignored.
                    setup_error = VerificationCaseResult(
                        status="error",
                        label="artifact:task_setup",
                        reason=str(exc),
                    )
                    return (*cases, setup_error)

                cases.extend(
                    self._verify_artifact_heldout_cases(
                        candidate_fn,
                        reference_fn,
                        metrics,
                        make_inputs,
                        task_spec,
                        task_name,
                    )
                )
        return tuple(cases)

    def _verify_artifact_witness_case(self, candidate_fn, inputs: SynthesisInputs) -> VerificationCaseResult:
        label = "artifact:witness"
        reference_fn = _load_callable_from_file(inputs.task_dir / "reference.py", "reference")
        metrics = _load_module_from_file(inputs.task_dir / "metrics.py")
        task_inputs = inputs.example_inputs
        reference_inputs = _clone_task_inputs(task_inputs)
        candidate_inputs = _clone_task_inputs(task_inputs)
        try:
            with torch.no_grad():
                expected = reference_fn(*reference_inputs)
                actual = candidate_fn(*candidate_inputs)
            dtype_label = self._source_dtype_label(inputs, task_inputs)
            actual_for_compare, expected_for_compare = _align_outputs_for_compare(actual, expected, dtype_label)
            comparison = metrics.compare(actual_for_compare, expected_for_compare, dtype_label)
            status = "passed" if bool(comparison.get("passed")) else "failed"
            return VerificationCaseResult(label=label, status=status, comparison=comparison)
        except Exception as exc:  # noqa: BLE001 - artifact execution errors are verification failures.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return VerificationCaseResult(label=label, status="error", reason=str(exc))

    def _verify_artifact_heldout_cases(
        self,
        candidate_fn,
        reference_fn,
        metrics,
        make_inputs,
        task_spec: dict[str, Any],
        task_name: str,
    ) -> tuple[VerificationCaseResult, ...]:
        cases: list[VerificationCaseResult] = []
        model_config = load_model_config("llama2_7b")
        for seq_len in _artifact_verification_seq_lens(task_name):
            label = f"artifact:seq_len={seq_len}"
            try:
                task_inputs = make_inputs(task_spec, model_config, seq_len, "fp16", "cuda", 17)
                reference_inputs = _clone_task_inputs(task_inputs)
                candidate_inputs = _clone_task_inputs(task_inputs)
                with torch.no_grad():
                    expected = reference_fn(*reference_inputs)
                    actual = candidate_fn(*candidate_inputs)
                actual_for_compare, expected_for_compare = _align_outputs_for_compare(actual, expected, "fp16")
                comparison = metrics.compare(actual_for_compare, expected_for_compare, "fp16")
                status = "passed" if bool(comparison.get("passed")) else "failed"
                cases.append(VerificationCaseResult(label=label, status=status, comparison=comparison))
            except Exception as exc:  # noqa: BLE001 - keep candidate failure local.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cases.append(VerificationCaseResult(label=label, status="error", reason=str(exc)))
        return tuple(cases)


class ProgramSynthesisLoop:
    """Classic enumerate-and-check synthesis loop."""

    def __init__(
        self,
        generator: CandidateGenerator | None = None,
        verifier: CandidateVerifier | None = None,
        config: SynthesisConfig | None = None,
    ) -> None:
        self.config = config or SynthesisConfig()
        self.stats = SynthesisStats(ablation=self.config.ablation) if self.config.collect_stats else None
        self.generator = generator or SourcePatchCandidateGenerator(config=self.config, stats=self.stats)
        self.verifier = verifier or CandidateVerifier()

    def run(self, inputs: SynthesisInputs, function_name: str) -> "CandidateSynthesis":
        attempts: list[dict[str, Any]] = []
        candidates = self.generator.generate(inputs, function_name)
        try:
            for index, candidate in enumerate(candidates):
                if index >= self.config.max_candidates:
                    if self.stats is not None:
                        self.stats.limit_reached = True
                    return CandidateSynthesis(
                        status="unavailable",
                        reason=f"candidate limit reached: {self.config.max_candidates}",
                        attempts=tuple(attempts),
                        stats=self.stats.summary() if self.stats is not None else None,
                        diagnostics=getattr(self.generator, "diagnostics", None),
                    )
                verification = self.verifier.verify(candidate, inputs, function_name)
                if self.stats is not None:
                    self.stats.verified_candidates += 1
                attempts.append(
                    {
                        "candidate": candidate.summary(),
                        "verification": verification.summary(),
                    }
                )
                if verification.passed:
                    if self.stats is not None:
                        self.stats.accepted_rank = index + 1
                    return CandidateSynthesis(
                        status="available",
                        candidate_source=candidate.artifact_source or candidate.source,
                        verification=verification.summary(),
                        attempts=tuple(attempts),
                        stats=self.stats.summary() if self.stats is not None else None,
                        diagnostics=getattr(self.generator, "diagnostics", None),
                    )
        except UnsupportedSynthesisError as exc:
            return CandidateSynthesis(
                status="unavailable",
                reason=str(exc),
                attempts=tuple(attempts),
                stats=self.stats.summary() if self.stats is not None else None,
                diagnostics=getattr(self.generator, "diagnostics", None),
            )

        reason = "candidate generator produced no candidates" if not attempts else "no candidate passed verification"
        return CandidateSynthesis(
            status="unavailable",
            reason=reason,
            attempts=tuple(attempts),
            stats=self.stats.summary() if self.stats is not None else None,
            diagnostics=getattr(self.generator, "diagnostics", None),
        )


def _artifact_verification_seq_lens(task_name: str) -> tuple[int, ...]:
    non_degenerate = {
        "prefix_lm",
        "causal_blockwise_mask",
        "share_question_mask",
        "sliding_window",
        "global_sliding_window",
    }
    if task_name in non_degenerate:
        return (128, 1024)
    return (128,)


@dataclass(frozen=True)
class CandidateSynthesis:
    """Result of the source mutation stage."""

    status: str
    candidate_source: str | None = None
    # Explains unavailable/failed synthesis without raising through generate().
    reason: str | None = None
    verification: dict | None = None
    attempts: tuple[dict[str, Any], ...] = ()
    stats: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None

    def summary(self) -> dict:
        result: dict[str, Any] = {"status": self.status}
        if self.reason:
            result["reason"] = self.reason
        if self.verification:
            result["verification"] = self.verification
        if self.attempts:
            result["attempts"] = list(self.attempts)
        if self.diagnostics is not None:
            result["diagnostics"] = self.diagnostics
        if self.stats:
            result["stats"] = self.stats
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
            artifact_adapters=inputs.artifact_adapters,
        )
    except NoPublicArtifactEntrypointError:
        return render_candidate_source(inputs.source_program, patch, function_name=function_name)
    except UnsupportedArtifactEntrypointError as exc:
        raise UnsupportedSynthesisError(str(exc)) from exc


def enumerate_synthesis_patches(
    inputs: SynthesisInputs,
    function_name: str,
    config: SynthesisConfig | None = None,
    stats: SynthesisStats | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> Iterable[SynthesisPatch]:
    """Enumerate source value-flow splice candidates from compiled delta programs."""
    del function_name
    config = config or SynthesisConfig()
    source_bindings = build_source_binding_context(inputs.source_program, inputs.source_runtime.capture)
    source_values = build_source_value_graph(inputs.source_program)
    yielded_signatures: set[str] = set()
    groups, failures = _collect_splice_groups(inputs, source_bindings, source_values, config)
    if diagnostics is not None:
        diagnostics.update(_region_binding_diagnostics(inputs, groups, failures))
    if stats is not None:
        stats.delta_groups = len(groups)
        stats.splice_options = sum(len(group.options) for group in groups)
    if not groups:
        if failures:
            raise UnsupportedSynthesisError(
                "no source binding candidates for compiled delta; " + "; ".join(failures[:5])
            )
        return

    for group in groups:
        if not group.options:
            continue
        patch = _patch_from_selection(
            inputs,
            (_SelectedOption(group, group.options[0]),),
            strategy="delta_helper_compiler",
            config=config,
        )
        signature = _patch_signature(patch)
        yielded_signatures.add(signature)
        yield patch

    if config.ablation != "no_composition":
        for patch in _enumerate_composed_patches(inputs, groups, config):
            signature = _patch_signature(patch)
            if signature in yielded_signatures:
                continue
            yielded_signatures.add(signature)
            yield patch

    for group in groups:
        for option in group.options[1:]:
            patch = _patch_from_selection(
                inputs,
                (_SelectedOption(group, option),),
                strategy="delta_helper_compiler",
                config=config,
            )
            signature = _patch_signature(patch)
            if signature in yielded_signatures:
                continue
            yielded_signatures.add(signature)
            yield patch


def _multi_use_flow_rewrite_slots(
    base_slot: SourceValueSlot,
    candidates: tuple[SourceValueSlot, ...],
) -> tuple[SourceValueSlot, ...]:
    base_expr = _slot_value_expr(base_slot)
    base_key = ast.dump(base_expr, include_attributes=False)
    rewrites: list[SourceValueSlot] = []
    seen: set[SourceNodeId | None] = set()
    for slot in candidates:
        if slot.slot_node_id in seen:
            continue
        if slot.producer_node_id != base_slot.producer_node_id:
            continue
        if slot.consumer_node_id is None or slot.slot_node_id is None or slot.value_expr is None:
            continue
        expr = _slot_value_expr(slot)
        if not _multi_use_flow_can_rewrite(base_key, expr):
            continue
        seen.add(slot.slot_node_id)
        rewrites.append(slot)
        if len(rewrites) >= _MULTI_USE_FLOW_MAX_REWRITES:
            break
    return tuple(rewrites)


def _multi_use_flow_can_rewrite(base_key: str, expr: ast.expr) -> bool:
    if ast.dump(expr, include_attributes=False) == base_key:
        return True
    return isinstance(expr, ast.Name)


def _build_multi_use_temp_splice(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    slot: SourceValueSlot,
    temp_name: str,
    bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> DeltaSplice:
    temp_slot = SourceValueSlot(
        producer_node_id=slot.producer_node_id,
        consumer_node_id=slot.consumer_node_id,
        slot_node_id=slot.slot_node_id,
        value_name=temp_name,
        value_expr=copy.deepcopy(slot.value_expr),
        placement="before_consumer",
        kernel_arguments=slot.kernel_arguments,
    )
    return _build_delta_splice(inputs, computation, lowering, helper_name, temp_slot, bindings, config)


def _build_multi_use_rewrite_splice(
    lowering: DeltaLowering,
    slot: SourceValueSlot,
    temp_name: str,
) -> DeltaSplice:
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=ast.Name(id=temp_name, ctx=ast.Load()),
    )
    return DeltaSplice(
        cut=SourceCut(
            slot=SourceValueSlot(
                producer_node_id=slot.producer_node_id,
                consumer_node_id=slot.consumer_node_id,
                slot_node_id=slot.slot_node_id,
                value_name=temp_name,
                value_expr=ast.Name(id=temp_name, ctx=ast.Load()),
                placement="replace_expr",
                kernel_arguments=slot.kernel_arguments,
            ),
            placement="replace_expr",
        ),
        fragment=DeltaFragment(statements=(statement,), output_name=None),
        bindings={},
        metadata={
            "kind": "compiled_delta_multi_use_rewrite",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "uses_helper": False,
        },
    )


def _fresh_multi_use_temp_name(
    inputs: SynthesisInputs,
    function_name: str,
    lowering_index: int,
    slot_node_id: SourceNodeId,
) -> str:
    taken = _function_local_names(inputs.source_program, function_name)
    slot_suffix = hashlib.sha1(slot_node_id.encode("utf-8")).hexdigest()[:8]
    base = f"__km_value_{lowering_index}_{slot_suffix}"
    candidate = base
    suffix = 0
    while candidate in taken:
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _function_local_names(source_program: SourceProgram, function_name: str) -> set[str]:
    function = source_program.functions.get(function_name)
    if function is None:
        return set()
    names = {arg.arg for arg in function.node.args.args}
    for node in ast.walk(function.node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _collect_splice_groups(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    source_values: SourceValueGraph,
    config: SynthesisConfig,
) -> tuple[list[_LoweringSpliceGroup], list[str]]:
    groups: list[_LoweringSpliceGroup] = []
    failures: list[str] = []
    emitted_target_outputs: set[str] = set()
    for lowering_index, lowering in enumerate(inputs.delta_lowerings):
        if lowering.region.kind == "bypass":
            if config.ablation == "insertion_only":
                failures.append("insertion-only ablation disables operand bypass")
                continue
            from kernmorph.bypass import compile_operand_bypass
            splices = compile_operand_bypass(inputs.source_program, source_values, inputs.correspondence, lowering.region)
            if not splices:
                failures.append(f"{lowering.region.source_bypass_op}: no proven operand bypass bindings")
            else:
                groups.append(_LoweringSpliceGroup(
                    group_key=(lowering_index, 0), lowering_index=lowering_index,
                    lowering=lowering, computation=None, helper_functions=(),
                    options=(_SpliceOption(splices=splices),),
                ))
            continue
        if lowering.loop_body is None and lowering.loop_program is None:
            failures.append(f"{lowering.region.target_output}: lowering unavailable: {lowering.reason or 'no compiled delta'}")
            continue
        if lowering.region.target_output in emitted_target_outputs:
            continue
        if lowering.loop_body is None and lowering.loop_program is not None:
            loop_program_failures: list[str] = []
            if config.ablation == "insertion_only":
                failures.append(f"{lowering.region.target_output}: insertion-only ablation disables LoopProgram edit modes")
                continue
            try:
                pointwise_groups = tuple(
                    _pointwise_source_kernel_loop_program_groups(
                        inputs,
                        source_values,
                        lowering,
                        lowering_index,
                    )
                )
            except UnsupportedSynthesisError as exc:
                loop_program_failures.append(str(exc))
                pointwise_groups = ()
            if pointwise_groups:
                groups.extend(pointwise_groups)
                emitted_target_outputs.add(lowering.region.target_output)
                continue
            try:
                splices = tuple(_enumerate_source_kernel_loop_program_splices(inputs, lowering))
            except UnsupportedSynthesisError as exc:
                loop_program_failures.append(str(exc))
                splices = ()
            if splices:
                groups.append(
                    _LoweringSpliceGroup(
                        group_key=(lowering_index, 0),
                        lowering_index=lowering_index,
                        lowering=lowering,
                        computation=None,
                        helper_functions=(),
                        options=tuple(_single_splice_options(splices)),
                    )
                )
                emitted_target_outputs.add(lowering.region.target_output)
                continue
            try:
                helper_name = _fresh_helper_name(inputs.source_program, lowering_index)
                helper_functions, splice = _compile_wrapper_helper_splice(inputs, lowering, helper_name)
            except UnsupportedSynthesisError as exc:
                loop_program_failures.append(str(exc))
                failures.append(
                    f"{lowering.region.target_output}: "
                    + "; ".join(loop_program_failures[:3])
                )
                continue
            groups.append(
                _LoweringSpliceGroup(
                    group_key=(lowering_index, 0),
                    lowering_index=lowering_index,
                    lowering=lowering,
                    computation=None,
                    helper_functions=helper_functions,
                    options=(_SpliceOption((splice,)),),
                )
            )
            emitted_target_outputs.add(lowering.region.target_output)
            continue
        try:
            computation = _with_source_delta_scale(
                compile_loop_body_delta(lowering.loop_body, inputs.scalar_env)
            )
            helper_name = _fresh_helper_name(inputs.source_program, lowering_index)
            helper_function = _compile_delta_helper_function(helper_name, computation)
        except (UnsupportedDeltaSemanticsError, UnsupportedSynthesisError) as exc:
            failures.append(f"{lowering.region.target_output}: {exc}")
            continue

        branch_failures: list[str] = []
        options: list[_SpliceOption] = []
        enumerate_branches = []
        if config.ablation != "insertion_only":
            enumerate_branches.extend(
                [
                    lambda: _single_splice_options(
                        _enumerate_replacement_delta_splices(
                            inputs,
                            source_bindings,
                            source_values,
                            computation,
                            lowering,
                            helper_name,
                            config,
                        )
                    ),
                    lambda: _single_splice_options(
                        _enumerate_output_tail_delta_splices(
                            inputs,
                            source_bindings,
                            source_values,
                            computation,
                            lowering,
                            helper_name,
                            config,
                        )
                    ),
                ]
            )
        enumerate_branches.append(
            lambda: _enumerate_delta_splice_options(
                inputs,
                source_bindings,
                source_values,
                computation,
                lowering,
                helper_name,
                lowering_index,
                config,
            )
        )
        if config.ablation != "insertion_only":
            enumerate_branches.extend(
                [
                    lambda: _single_splice_options(
                        _enumerate_expression_delta_splices(
                            inputs,
                            source_bindings,
                            source_values,
                            computation,
                            lowering,
                            helper_name,
                            config,
                        )
                    ),
                    lambda: _single_splice_options(
                        _enumerate_constant_replacement_splices(
                            inputs,
                            source_values,
                            computation,
                            lowering,
                        )
                    ),
                ]
            )

        for enumerate_branch in enumerate_branches:
            try:
                for option in enumerate_branch():
                    if _append_unique_option(options, option):
                        if len(options) >= _MAX_SPLICES_PER_LOWERING:
                            break
            except UnsupportedSynthesisError as exc:
                branch_failures.append(str(exc))
            if len(options) >= _MAX_SPLICES_PER_LOWERING:
                break

        if options:
            emitted_target_outputs.add(lowering.region.target_output)
            if _all_constant_replacement_options(options):
                for option_index, option in enumerate(options, start=1):
                    groups.append(
                        _LoweringSpliceGroup(
                            group_key=(lowering_index, option_index),
                            lowering_index=lowering_index,
                            lowering=lowering,
                            computation=computation,
                            helper_functions=(helper_function,),
                            options=(option,),
                        )
                    )
            else:
                groups.append(
                    _LoweringSpliceGroup(
                        group_key=(lowering_index, 0),
                        lowering_index=lowering_index,
                        lowering=lowering,
                        computation=computation,
                        helper_functions=(helper_function,),
                        options=tuple(options),
                    )
                )
            continue

        failures.append(
            f"{lowering.region.target_output}: "
            + ("; ".join(dict.fromkeys(branch_failures)) if branch_failures else "no source binding candidates for compiled delta")
        )
    return groups, failures


def _with_source_delta_scale(computation: DeltaComputation) -> DeltaComputation:
    scaled_value, changed = _scale_additive_delta_terms(computation.value)
    if not changed:
        return computation
    return DeltaComputation(
        store_buffer=computation.store_buffer,
        store_index=computation.store_index,
        value=scaled_value,
    )


def _scale_additive_delta_terms(value: DeltaExpr | object) -> tuple[DeltaExpr | object, bool]:
    if not isinstance(value, DeltaExpr):
        return value, False

    if value.op == "add" and len(value.args) == 2:
        lhs, rhs = value.args
        lhs_is_load = _is_delta_load(lhs)
        rhs_is_load = _is_delta_load(rhs)
        if lhs_is_load != rhs_is_load:
            load = lhs if lhs_is_load else rhs
            delta = rhs if lhs_is_load else lhs
            return DeltaExpr(
                "add",
                (
                    load,
                    DeltaExpr(
                        "mul",
                        (
                            delta,
                            DeltaExpr("scalar", (_SOURCE_DELTA_SCALE_SYMBOL,)),
                        ),
                    ),
                ),
            ), True

    changed = False
    args: list[object] = []
    for arg in value.args:
        scaled_arg, arg_changed = _scale_additive_delta_terms(arg)
        changed = changed or arg_changed
        args.append(scaled_arg)
    if not changed:
        return value, False
    return DeltaExpr(value.op, tuple(args)), True


def _is_delta_load(value: object) -> bool:
    return isinstance(value, DeltaExpr) and value.op == "load"


def _single_splice_options(splices: Iterable[DeltaSplice]) -> Iterable[_SpliceOption]:
    for splice in splices:
        yield _SpliceOption((splice,))


def _all_constant_replacement_options(options: list[_SpliceOption]) -> bool:
    return bool(options) and all(
        len(option.splices) == 1
        and option.splices[0].metadata.get("kind") == "compiled_delta_constant_replace"
        for option in options
    )


def _append_unique_option(options: list[_SpliceOption], option: _SpliceOption) -> bool:
    signature = _option_signature(option)
    if any(_option_signature(existing) == signature for existing in options):
        return False
    options.append(option)
    return True


def _enumerate_composed_patches(
    inputs: SynthesisInputs,
    groups: list[_LoweringSpliceGroup],
    config: SynthesisConfig,
) -> Iterable[SynthesisPatch]:
    usable_groups = [group for group in groups if group.options]
    if len(usable_groups) < 2:
        return

    beam: list[tuple[_SelectedOption, ...]] = [()]
    yielded = 0
    yielded_signatures: set[str] = set()
    for group in usable_groups:
        next_beam: list[tuple[_SelectedOption, ...]] = []
        for selection in beam:
            next_beam.append(selection)
            if _selection_splice_count(selection) >= _COMPOSE_MAX_SPLICES:
                continue
            for option in group.options[:_COMPOSE_SPLICES_PER_LOWERING]:
                if _selection_splice_count(selection) + len(option.splices) > _COMPOSE_MAX_SPLICES:
                    continue
                selected = _SelectedOption(group, option)
                if not _selection_accepts(selection, selected):
                    continue
                next_beam.append((*selection, selected))
        beam = _trim_composition_beam(next_beam)

    for selection in _trim_composition_beam([selection for selection in beam if len(selection) >= 2]):
        patch = _patch_from_selection(inputs, selection, strategy="delta_helper_composer", config=config)
        signature = _patch_signature(patch)
        if signature in yielded_signatures:
            continue
        yielded_signatures.add(signature)
        yielded += 1
        yield patch
        if yielded >= _COMPOSE_MAX_PATCHES:
            return


def _trim_composition_beam(
    beam: list[tuple[_SelectedOption, ...]],
) -> list[tuple[_SelectedOption, ...]]:
    seen: set[str] = set()
    unique: list[tuple[_SelectedOption, ...]] = []
    for selection in sorted(beam, key=_selection_sort_key):
        signature = _selection_signature(selection)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(selection)
        if len(unique) >= _COMPOSE_BEAM_SIZE:
            break
    return unique


def _selection_sort_key(selection: tuple[_SelectedOption, ...]) -> tuple[int, int, str]:
    return (
        -_selection_splice_count(selection),
        sum(selected.group.lowering_index for selected in selection),
        _selection_signature(selection),
    )


def _selection_splice_count(selection: tuple[_SelectedOption, ...]) -> int:
    return sum(len(selected.option.splices) for selected in selection)


def _selection_accepts(
    selection: tuple[_SelectedOption, ...],
    candidate: _SelectedOption,
) -> bool:
    if any(selected.group.group_key == candidate.group.group_key for selected in selection):
        return False
    return _splice_sets_compatible(
        tuple(splice for selected in selection for splice in selected.option.splices),
        candidate.option.splices,
    )


def _splice_sets_compatible(existing: tuple[DeltaSplice, ...], candidates: tuple[DeltaSplice, ...]) -> bool:
    for candidate in candidates:
        if not _splices_compatible(existing, candidate):
            return False
        existing = (*existing, candidate)
    return True


def _splices_compatible(existing: tuple[DeltaSplice, ...], candidate: DeltaSplice) -> bool:
    candidate_writes = _splice_write_keys(candidate)
    candidate_replaces = _splice_expr_replace_keys(candidate)
    candidate_drops = set(candidate.cut.dropped_node_ids)
    for splice in existing:
        if candidate_replaces & _splice_expr_replace_keys(splice):
            return False
        if candidate_drops & set(splice.cut.dropped_node_ids):
            return False
        if candidate_writes & _splice_write_keys(splice):
            return False
        if candidate_replaces & set(splice.cut.dropped_node_ids):
            return False
        if _splice_expr_replace_keys(splice) & candidate_drops:
            return False
    return True


def _splice_write_keys(splice: DeltaSplice) -> set[tuple[str, SourceNodeId | None, SourceNodeId | None, str]]:
    if splice.cut.placement == "replace_expr":
        return set()
    return {
        (
            splice.cut.placement,
            splice.cut.slot.producer_node_id,
            splice.cut.slot.consumer_node_id,
            splice.fragment.output_name or splice.cut.slot.value_name,
        )
    }


def _splice_expr_replace_keys(splice: DeltaSplice) -> set[SourceNodeId]:
    if splice.cut.placement != "replace_expr" or splice.cut.slot.slot_node_id is None:
        return set()
    return {splice.cut.slot.slot_node_id}


def _patch_from_selection(
    inputs: SynthesisInputs,
    selection: tuple[_SelectedOption, ...],
    strategy: str,
    config: SynthesisConfig,
) -> SynthesisPatch:
    splices = tuple(splice for selected in selection for splice in selected.option.splices)
    helper_functions = tuple(
        _unique_helper_functions(
            helper_function
            for selected in selection
            if any(_splice_uses_helper(splice) for splice in selected.option.splices)
            for helper_function in selected.group.helper_functions
        )
    )
    kernel_arguments = _merge_kernel_arguments(
        argument
        for splice in splices
        for argument in splice.cut.slot.kernel_arguments
    )
    loop_refinements = _loop_refinements_for_selection(inputs, selection, config)
    if len(selection) == 1:
        group = selection[0].group
        metadata = {
            "strategy": strategy,
            "delta_region": group.lowering.region.summary(),
        }
        if group.computation is not None:
            metadata["delta_computation"] = group.computation.summary()
        if group.lowering.loop_program is not None:
            metadata["delta_program"] = group.lowering.loop_program.summary()
    else:
        metadata = {
            "strategy": strategy,
            "delta_regions": [selected.group.lowering.region.summary() for selected in selection],
        }
        if any(selected.group.computation is not None for selected in selection):
            metadata["delta_computations"] = [
                selected.group.computation.summary()
                for selected in selection
                if selected.group.computation is not None
            ]
        if any(selected.group.lowering.loop_program is not None for selected in selection):
            metadata["delta_programs"] = [
                selected.group.lowering.loop_program.summary()
                for selected in selection
                if selected.group.lowering.loop_program is not None
            ]
    return SynthesisPatch(
        splices=splices,
        helper_functions=helper_functions,
        kernel_arguments=kernel_arguments,
        loop_refinements=loop_refinements,
        metadata={**metadata, "ablation": config.ablation,
                  "region_selection": _region_selection_diagnostics(inputs, selection)},
    )


def _loop_refinements_for_selection(
    inputs: SynthesisInputs,
    selection: tuple[_SelectedOption, ...],
    config: SynthesisConfig,
) -> tuple[LoopDomainRefinement, ...]:
    if config.ablation == "no_tile_domain_refinement":
        return ()
    refinements_by_loop: dict[SourceNodeId, LoopDomainRefinement] = {}
    zero_candidates: list[tuple[_SelectedOption, DeltaExpr]] = []
    for selected in selection:
        computation = selected.group.computation
        if computation is None:
            continue
        pass_predicates = tuple(_delta_domain_pass_predicates(computation.value))
        support = nonzero_support(computation.value, finite_math=config.assume_finite_math)
        if isinstance(support, DeltaExpr):
            zero_candidates.append((selected, support))
        if not pass_predicates:
            continue
        for splice in selected.option.splices:
            extra_scope_names = {argument.arg_name for argument in splice.cut.slot.kernel_arguments}
            for predicate in pass_predicates:
                try:
                    source_predicate = _delta_expr_to_ast(predicate, splice.bindings)
                except UnsupportedSynthesisError:
                    continue
                for scope_node_id in _splice_scope_node_ids(splice):
                    try:
                        inferred = infer_loop_domain_refinements(
                            inputs.source_program,
                            scope_node_id,
                            source_predicate,
                            extra_scope_names=extra_scope_names,
                        )
                    except UnsupportedTileDomainRefinementError:
                        continue
                    for refinement in inferred:
                        refinement = _apply_loop_refinement_ablation(refinement, config)
                        existing = refinements_by_loop.get(refinement.loop_node_id)
                        refinements_by_loop[refinement.loop_node_id] = (
                            refinement
                            if existing is None
                            else merge_loop_domain_refinements(existing, refinement)
                        )
    if zero_candidates:
        splices = tuple(s for selected in selection for s in selected.option.splices)
        # Analyze the selected source patch, including removed state updates.
        # Source IDs survive; no generated candidate text is an input.
        patch = SynthesisPatch(
            splices=splices,
            helper_functions=tuple(_unique_helper_functions(
                h for selected in selection for h in selected.group.helper_functions
            )),
            kernel_arguments=_merge_kernel_arguments(
                a for s in splices for a in s.cut.slot.kernel_arguments
            ),
        )
        patched = apply_patch_ast(inputs.source_program, patch)
        for selected, support in zero_candidates:
            for splice in selected.option.splices:
                helper = splice.metadata.get("helper")
                if not helper or not _splice_uses_helper(splice):
                    continue
                try:
                    predicate = _delta_expr_to_ast(support, splice.bindings)
                except UnsupportedSynthesisError:
                    continue
                seen_loops: set[SourceNodeId] = set()
                for scope_id in _splice_scope_node_ids(splice):
                    try:
                        inferred = infer_loop_domain_refinements(
                            inputs.source_program, scope_id, predicate,
                            extra_scope_names={a.arg_name for a in splice.cut.slot.kernel_arguments},
                        )
                    except UnsupportedTileDomainRefinementError:
                        continue
                    for refinement in inferred:
                        if refinement.loop_node_id in seen_loops:
                            continue
                        proof = prove_zero_loop_continuation(
                            patched, refinement.loop_node_id, helper
                        )
                        if proof is None:
                            continue
                        # A dead address cursor may change at the backedge, but
                        # suffix elision never changes addresses of retained
                        # iterations. Moving/splitting its start requires a
                        # separate cursor-rebasing proof, not just neutrality.
                        if proof.address_cursors and (
                            refinement.new_lo is not None
                            or refinement.new_step is not None
                            or any(interval.lo is not None for interval in refinement.intervals)
                        ):
                            continue
                        seen_loops.add(refinement.loop_node_id)
                        refinement = _apply_loop_refinement_ablation(refinement, config)
                        refinement.metadata.update(
                            contribution_contract="finite_arithmetic_ignore_signed_zero",
                            contribution_helper=helper,
                            neutral_state=list(proof.state),
                            address_cursors=list(proof.address_cursors),
                        )
                        existing = refinements_by_loop.get(refinement.loop_node_id)
                        refinements_by_loop[refinement.loop_node_id] = (
                            refinement if existing is None
                            else merge_loop_domain_refinements(existing, refinement)
                        )
    return tuple(refinements_by_loop.values())


def _apply_loop_refinement_ablation(
    refinement: LoopDomainRefinement,
    config: SynthesisConfig,
) -> LoopDomainRefinement:
    if config.ablation == "no_union_split" and refinement.intervals:
        return LoopDomainRefinement(
            loop_node_id=refinement.loop_node_id,
            new_lo=copy.deepcopy(refinement.new_lo),
            new_hi=copy.deepcopy(refinement.new_hi),
            new_step=copy.deepcopy(refinement.new_step),
            intervals=(),
            metadata={**refinement.metadata, "ablation": "no_union_split"},
        )
    return refinement


def _splice_scope_node_ids(splice: DeltaSplice) -> tuple[SourceNodeId, ...]:
    ids = [
        splice.cut.slot.producer_node_id,
        splice.cut.slot.consumer_node_id,
    ]
    result: list[SourceNodeId] = []
    for node_id in ids:
        if node_id is None or node_id in result:
            continue
        result.append(node_id)
    return tuple(result)


def _delta_domain_pass_predicates(value: DeltaExpr | object) -> Iterable[DeltaExpr | object]:
    if not isinstance(value, DeltaExpr):
        return
    if value.op == "where" and len(value.args) == 3:
        predicate, true_value, false_value = value.args
        if _contains_delta_load(true_value) and _is_domain_reject_value(false_value):
            yield predicate
        if _contains_delta_load(false_value) and _is_domain_reject_value(true_value):
            yield _negate_delta_predicate(predicate)
    for arg in value.args:
        yield from _delta_domain_pass_predicates(arg)


def _is_domain_reject_value(value: DeltaExpr | object) -> bool:
    if isinstance(value, DeltaExpr):
        return False
    return isinstance(value, float) and math.isinf(value)


def _contains_delta_load(value: DeltaExpr | object) -> bool:
    if not isinstance(value, DeltaExpr):
        return False
    if _is_delta_load(value):
        return True
    return any(_contains_delta_load(arg) for arg in value.args)


def _negate_delta_predicate(value: DeltaExpr | object) -> DeltaExpr | object:
    if not isinstance(value, DeltaExpr):
        return DeltaExpr("logical_not", (value,))
    if value.op == "logical_not" and len(value.args) == 1:
        return value.args[0]
    inverse_compare_ops = {
        "le": "gt",
        "lt": "ge",
        "ge": "lt",
        "gt": "le",
    }
    if value.op in inverse_compare_ops and len(value.args) == 2:
        return DeltaExpr(inverse_compare_ops[value.op], value.args)
    if value.op == "logical_and" and len(value.args) == 2:
        return DeltaExpr(
            "logical_or",
            tuple(_negate_delta_predicate(arg) for arg in value.args),
        )
    if value.op == "logical_or" and len(value.args) == 2:
        return DeltaExpr(
            "logical_and",
            tuple(_negate_delta_predicate(arg) for arg in value.args),
        )
    if value.op == "bitwise_and" and len(value.args) == 2:
        return DeltaExpr(
            "bitwise_or",
            tuple(_negate_delta_predicate(arg) for arg in value.args),
        )
    if value.op == "bitwise_or" and len(value.args) == 2:
        return DeltaExpr(
            "bitwise_and",
            tuple(_negate_delta_predicate(arg) for arg in value.args),
        )
    return DeltaExpr("logical_not", (value,))


def _splice_uses_helper(splice: DeltaSplice) -> bool:
    return bool(splice.metadata.get("uses_helper", True))


def _unique_helper_functions(functions: Iterable[ast.FunctionDef]) -> Iterable[ast.FunctionDef]:
    seen: set[str] = set()
    for function in functions:
        if function.name in seen:
            continue
        seen.add(function.name)
        yield function


def _merge_kernel_arguments(arguments: Iterable[KernelArgument]) -> tuple[KernelArgument, ...]:
    merged: list[KernelArgument] = []
    seen: set[tuple[str, str, str]] = set()
    for argument in arguments:
        key = (
            argument.kernel_name,
            argument.arg_name,
            ast.dump(argument.source_expr, include_attributes=False),
        )
        if key in seen:
            continue
        seen.add(key)
        merged.append(argument)
    return tuple(merged)


def _slot_with_kernel_arguments(slot: SourceValueSlot, arguments: tuple[KernelArgument, ...]) -> SourceValueSlot:
    if not arguments:
        return slot
    return SourceValueSlot(
        producer_node_id=slot.producer_node_id,
        consumer_node_id=slot.consumer_node_id,
        slot_node_id=slot.slot_node_id,
        value_name=slot.value_name,
        value_expr=copy.deepcopy(slot.value_expr),
        placement=slot.placement,
        kernel_arguments=_merge_kernel_arguments((*slot.kernel_arguments, *arguments)),
    )


def _replacement_site_with_kernel_arguments(
    site: _ReplacementSite,
    arguments: tuple[KernelArgument, ...],
) -> _ReplacementSite:
    if not arguments:
        return site
    return _ReplacementSite(
        input_slot=_slot_with_kernel_arguments(site.input_slot, arguments),
        output_name=site.output_name,
        consumer_node_id=site.consumer_node_id,
        dropped_node_ids=site.dropped_node_ids,
    )


def _output_tail_site_with_kernel_arguments(
    site: _OutputTailSite,
    arguments: tuple[KernelArgument, ...],
) -> _OutputTailSite:
    if not arguments:
        return site
    return _OutputTailSite(
        input_slot=_slot_with_kernel_arguments(site.input_slot, arguments),
        output_name=site.output_name,
        consumer_node_id=site.consumer_node_id,
    )


def _scalar_bindings_for_slot(
    inputs: SynthesisInputs,
    slot: SourceValueSlot,
    computation: DeltaComputation,
    config: SynthesisConfig | None = None,
) -> tuple[dict[str, ast.expr], tuple[KernelArgument, ...]]:
    config = config or SynthesisConfig()
    function_name = _source_function_name_for_node(inputs.source_program, slot.producer_node_id)
    if function_name is None and slot.consumer_node_id is not None:
        function_name = _source_function_name_for_node(inputs.source_program, slot.consumer_node_id)
    if function_name is None:
        return {}, ()
    return _scalar_bindings_for_kernel(inputs, function_name, computation, config)


def _scalar_bindings_for_kernel(
    inputs: SynthesisInputs,
    kernel_name: str,
    computation: DeltaComputation,
    config: SynthesisConfig | None = None,
) -> tuple[dict[str, ast.expr], tuple[KernelArgument, ...]]:
    config = config or SynthesisConfig()
    bindings: dict[str, ast.expr] = {}
    arguments: list[KernelArgument] = []
    for symbol in sorted(_collect_scalar_symbols(computation.value)):
        if symbol == _SOURCE_DELTA_SCALE_SYMBOL:
            bindings[_scalar_placeholder(symbol)] = ast.Constant(value=1.0)
            continue
        if config.ablation == "no_external_dependency_binding":
            raise UnsupportedSynthesisError(f"external scalar binding disabled for delta scalar {symbol!r}")
        binding = inputs.scalar_env.binding(symbol)
        if binding is None:
            raise UnsupportedSynthesisError(f"delta scalar {symbol!r} has no host binding")
        bindings[_scalar_placeholder(symbol)] = ast.Name(id=binding.name, ctx=ast.Load())
        arguments.append(
            KernelArgument(
                kernel_name=kernel_name,
                arg_name=binding.name,
                source_expr=copy.deepcopy(binding.source_expr),
            )
        )
    return bindings, tuple(arguments)


def _source_function_name_for_node(source_program: SourceProgram, node_id: SourceNodeId | None) -> str | None:
    if node_id is None:
        return None
    source_info = source_program.source_map.get(node_id)
    return source_info.function_name if source_info is not None else None


def _selection_signature(selection: tuple[_SelectedOption, ...]) -> str:
    return "|".join(
        f"{selected.group.group_key}:{_option_signature(selected.option)}"
        for selected in selection
    )


def _patch_signature(patch: SynthesisPatch) -> str:
    return repr(patch.summary())


def _option_signature(option: _SpliceOption) -> str:
    return "||".join(_splice_signature(splice) for splice in option.splices)


def _splice_signature(splice: DeltaSplice) -> str:
    return repr(splice.summary())


def _enumerate_delta_splice_options(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    lowering_index: int,
    config: SynthesisConfig,
) -> Iterable[_SpliceOption]:
    if lowering.region.kind != "insertion":
        return
    failures: list[str] = []
    yielded = False
    slots = tuple(_source_slot_candidates(inputs, source_values, computation, lowering, config))
    if not slots:
        raise UnsupportedSynthesisError("no source slots are compatible with compiled delta inputs")
    for slot in slots:
        try:
            for index_bindings in _index_binding_candidates(
                inputs,
                source_bindings,
                computation,
                lowering,
                slot,
                config,
            ):
                load_bindings, load_kernel_arguments = _load_bindings_for_slot(
                    inputs,
                    computation,
                    lowering,
                    slot,
                    index_bindings,
                    config,
                )
                yielded = True
                slot_with_args = _slot_with_kernel_arguments(slot, load_kernel_arguments)
                bindings = {**load_bindings, **index_bindings}
                for scale_option in _source_delta_scale_binding_options(
                    inputs,
                    source_values,
                    slot_with_args,
                    computation,
                    config,
                ):
                    slot_for_splice = _slot_with_kernel_arguments(slot_with_args, scale_option.kernel_arguments)
                    scaled_bindings = {**bindings, **scale_option.bindings}
                    simple_splice = _build_delta_splice(
                        inputs,
                        computation,
                        lowering,
                        helper_name,
                        slot_for_splice,
                        scaled_bindings,
                        config,
                    )
                    yield _SpliceOption((simple_splice,))
                    if config.ablation != "no_multi_use_rewrite":
                        yield from _multi_use_value_flow_options_for_slot(
                            inputs,
                            source_values,
                            computation,
                            lowering,
                            helper_name,
                            slot_for_splice,
                            scaled_bindings,
                            lowering_index,
                            config,
                        )
        except UnsupportedSynthesisError as exc:
            failures.append(f"{slot.value_name}@{slot.producer_node_id}: {exc}")
            continue
    if not yielded and failures:
        raise UnsupportedSynthesisError(
            "no source binding candidates for compiled delta; " + "; ".join(failures[:5])
        )


def _multi_use_value_flow_options_for_slot(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    slot: SourceValueSlot,
    bindings: dict[str, ast.expr],
    lowering_index: int,
    config: SynthesisConfig | None = None,
) -> Iterable[_SpliceOption]:
    if slot.consumer_node_id is None or slot.slot_node_id is None or slot.value_expr is None:
        return
    function_name = _source_function_name_for_node(inputs.source_program, slot.consumer_node_id)
    if function_name is None:
        function_name = _source_function_name_for_node(inputs.source_program, slot.producer_node_id)
    if function_name is None:
        return

    expression_slots = tuple(source_values.expression_slots_for_function(function_name))
    start_index = _expression_slot_index(expression_slots, slot)
    if start_index is None:
        return
    rewrite_slots = _multi_use_flow_rewrite_slots(slot, expression_slots[start_index:])
    if len(rewrite_slots) < 2:
        return

    temp_name = _fresh_multi_use_temp_name(inputs, function_name, lowering_index, slot.slot_node_id)
    temp_splice = _build_multi_use_temp_splice(
        inputs,
        computation,
        lowering,
        helper_name,
        slot,
        temp_name,
        bindings,
        config,
    )
    rewrites = tuple(
        _build_multi_use_rewrite_splice(lowering, rewrite_slot, temp_name)
        for rewrite_slot in rewrite_slots
    )
    yield _SpliceOption((temp_splice, *rewrites))


def _source_delta_scale_binding_options(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    slot: SourceValueSlot,
    computation: DeltaComputation,
    config: SynthesisConfig | None = None,
) -> tuple[_ScaleBindingOption, ...]:
    config = config or SynthesisConfig()
    if _SOURCE_DELTA_SCALE_SYMBOL not in _collect_scalar_symbols(computation.value):
        return (_ScaleBindingOption({}),)
    if config.ablation == "no_scale_recovery":
        return (
            _ScaleBindingOption(
                {_scalar_placeholder(_SOURCE_DELTA_SCALE_SYMBOL): ast.Constant(value=1.0)}
            ),
        )

    placeholder = _scalar_placeholder(_SOURCE_DELTA_SCALE_SYMBOL)
    return tuple(
        _ScaleBindingOption(
            bindings={placeholder: option.expr},
            kernel_arguments=option.kernel_arguments,
        )
        for option in _source_delta_scale_options(inputs, source_values, slot)
    )


def _source_delta_scale_options(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    slot: SourceValueSlot,
) -> tuple[_ScaleExprOption, ...]:
    value_expr = slot.value_expr or ast.Name(id=slot.value_name, ctx=ast.Load())
    if _is_name_expr(value_expr, slot.value_name):
        base_name = slot.value_name
        slot_scale = _ScaleExprOption(ast.Constant(value=1.0))
    else:
        decomposition = _direct_scale_decomposition(value_expr)
        if decomposition is not None:
            base_name, scale = decomposition
            slot_scale = _ScaleExprOption(scale)
        elif _expr_mentions_name(value_expr, slot.value_name):
            raise UnsupportedSynthesisError(
                f"cannot infer source delta scale from source value expression {ast.unparse(value_expr)!r}"
            )
        else:
            return (_ScaleExprOption(ast.Constant(value=1.0)),)

    semantic_scales = _semantic_value_scale_options(inputs.source_program, source_values, slot, base_name)
    if not semantic_scales:
        return (_ScaleExprOption(ast.Constant(value=1.0)),)

    return tuple(
        _ScaleExprOption(
            expr=_scale_ratio_expr(slot_scale.expr, semantic_scale.expr),
            kernel_arguments=semantic_scale.kernel_arguments,
        )
        for semantic_scale in semantic_scales
    )


def _semantic_value_scale_options(
    source_program: SourceProgram,
    source_values: SourceValueGraph,
    slot: SourceValueSlot,
    base_name: str,
) -> tuple[_ScaleExprOption, ...]:
    options: list[_ScaleExprOption] = []
    if slot.consumer_node_id is not None:
        consumer = _source_ast_node_by_id(source_program, slot.consumer_node_id)
        if isinstance(consumer, ast.Assign):
            scale = _find_direct_value_scale_expr(consumer.value, base_name)
            if scale is not None:
                options.append(_ScaleExprOption(scale))

    function_name = _source_function_name_for_node(source_program, slot.consumer_node_id)
    if function_name is None:
        function_name = _source_function_name_for_node(source_program, slot.producer_node_id)
    if function_name is None:
        return tuple(options)

    for expression_slot in source_values.expression_slots_for_function(function_name):
        if expression_slot.producer_node_id != slot.producer_node_id:
            continue
        expr = expression_slot.value_expr
        if expr is None:
            continue
        decomposition = _find_direct_scale_decomposition(expr)
        if decomposition is None:
            continue
        value_name, scale = decomposition
        if value_name != base_name:
            continue
        options.append(_ScaleExprOption(scale, expression_slot.kernel_arguments))
    return _dedupe_scale_options(sorted(options, key=_scale_option_priority))


def _find_direct_value_scale_expr(expr: ast.AST, value_name: str) -> ast.expr | None:
    for node in ast.walk(expr):
        if not isinstance(node, ast.expr):
            continue
        scale = _direct_value_scale_expr(node, value_name)
        if scale is not None:
            return scale
    return None


def _find_direct_scale_decomposition(expr: ast.AST) -> tuple[str, ast.expr] | None:
    for node in ast.walk(expr):
        if not isinstance(node, ast.expr):
            continue
        decomposition = _direct_scale_decomposition(node)
        if decomposition is not None:
            return decomposition
    return None


def _direct_scale_decomposition(expr: ast.expr) -> tuple[str, ast.expr] | None:
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
        return None
    if isinstance(expr.left, ast.Name):
        return expr.left.id, copy.deepcopy(expr.right)
    if isinstance(expr.right, ast.Name):
        return expr.right.id, copy.deepcopy(expr.left)
    return None


def _direct_value_scale_expr(expr: ast.expr, value_name: str) -> ast.expr | None:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        if _is_name_expr(expr.left, value_name):
            return copy.deepcopy(expr.right)
        if _is_name_expr(expr.right, value_name):
            return copy.deepcopy(expr.left)
    return None


def _dedupe_scale_options(options: list[_ScaleExprOption]) -> tuple[_ScaleExprOption, ...]:
    result: list[_ScaleExprOption] = []
    seen: set[tuple[str, tuple[tuple[str, str, str], ...]]] = set()
    for option in options:
        key = (
            ast.dump(option.expr, include_attributes=False),
            tuple(
                (
                    argument.kernel_name,
                    argument.arg_name,
                    ast.dump(argument.source_expr, include_attributes=False),
                )
                for argument in option.kernel_arguments
            ),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(option)
    return tuple(result)


def _scale_option_priority(option: _ScaleExprOption) -> tuple[int, str]:
    if option.kernel_arguments and all(_is_passthrough_kernel_argument(argument) for argument in option.kernel_arguments):
        return (0, ast.unparse(ast.fix_missing_locations(copy.deepcopy(option.expr))))
    if not option.kernel_arguments:
        return (1, ast.unparse(ast.fix_missing_locations(copy.deepcopy(option.expr))))
    return (2, ast.unparse(ast.fix_missing_locations(copy.deepcopy(option.expr))))


def _is_passthrough_kernel_argument(argument: KernelArgument) -> bool:
    return isinstance(argument.source_expr, ast.Name) and argument.source_expr.id == argument.arg_name


def _scale_ratio_expr(numerator: ast.expr, denominator: ast.expr) -> ast.expr:
    if ast.dump(numerator, include_attributes=False) == ast.dump(denominator, include_attributes=False):
        return ast.Constant(value=1.0)
    if isinstance(numerator, ast.Constant) and numerator.value == 1:
        return _inverse_scale_expr(denominator)
    if isinstance(denominator, ast.Constant) and denominator.value == 1:
        return copy.deepcopy(numerator)
    return ast.BinOp(
        left=copy.deepcopy(numerator),
        op=ast.Div(),
        right=copy.deepcopy(denominator),
    )


def _inverse_scale_expr(scale: ast.expr) -> ast.expr:
    if isinstance(scale, ast.Constant) and scale.value == 1:
        return ast.Constant(value=1.0)
    return ast.BinOp(
        left=ast.Constant(value=1.0),
        op=ast.Div(),
        right=copy.deepcopy(scale),
    )


def _is_name_expr(expr: ast.AST, name: str) -> bool:
    return isinstance(expr, ast.Name) and expr.id == name


def _expr_mentions_name(expr: ast.AST, name: str) -> bool:
    return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(expr))


def _source_ast_node_by_id(source_program: SourceProgram, node_id: SourceNodeId) -> ast.AST | None:
    return next((node for node in ast.walk(source_program.ast) if get_source_node_id(node) == node_id), None)


def _expression_slot_index(
    expression_slots: tuple[SourceValueSlot, ...],
    slot: SourceValueSlot,
) -> int | None:
    slot_expr = _slot_value_expr(slot)
    slot_key = ast.dump(slot_expr, include_attributes=False)
    for index, candidate in enumerate(expression_slots):
        if candidate.slot_node_id != slot.slot_node_id:
            continue
        candidate_key = ast.dump(_slot_value_expr(candidate), include_attributes=False)
        if candidate_key == slot_key:
            return index
    return None


def _enumerate_expression_delta_splices(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    config: SynthesisConfig | None = None,
) -> Iterable[DeltaSplice]:
    config = config or SynthesisConfig()
    if lowering.region.kind != "insertion":
        return

    failures: list[str] = []
    yielded = False
    seen: set[tuple[SourceNodeId | None, str]] = set()
    for base_slot in _source_slot_candidates(inputs, source_values, computation, lowering, config):
        source_info = inputs.source_program.source_map.get(base_slot.producer_node_id)
        if source_info is None:
            continue
        for slot in source_values.expression_slots_for_function(source_info.function_name):
            key = (
                slot.slot_node_id,
                ast.dump(_slot_value_expr(slot), include_attributes=False),
            )
            if key in seen:
                continue
            seen.add(key)
            try:
                for index_bindings in _index_binding_candidates(
                    inputs,
                    source_bindings,
                    computation,
                    lowering,
                    slot,
                    config,
                ):
                    load_bindings, load_kernel_arguments = _load_bindings_for_slot(
                        inputs,
                        computation,
                        lowering,
                        slot,
                        index_bindings,
                        config,
                    )
                    yielded = True
                    slot_with_args = _slot_with_kernel_arguments(slot, load_kernel_arguments)
                    bindings = {**load_bindings, **index_bindings}
                    for scale_option in _source_delta_scale_binding_options(inputs, source_values, slot_with_args, computation, config):
                        slot_for_splice = _slot_with_kernel_arguments(slot_with_args, scale_option.kernel_arguments)
                        yield _build_expression_delta_splice(
                            inputs,
                            computation,
                            lowering,
                            helper_name,
                            slot_for_splice,
                            {**bindings, **scale_option.bindings},
                            config,
                        )
            except UnsupportedSynthesisError as exc:
                failures.append(f"{slot.value_name}@{slot.slot_node_id}: {exc}")
                continue
    if not yielded and failures:
        raise UnsupportedSynthesisError(
            "no source expression binding candidates for compiled delta; " + "; ".join(failures[:5])
        )


def _enumerate_constant_replacement_splices(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> Iterable[DeltaSplice]:
    target_values = _constant_replacement_targets(inputs, computation)
    if not target_values:
        return

    yielded = False
    seen: set[tuple[SourceNodeId | None, int, str]] = set()
    for function_name in sorted(inputs.source_program.kernels):
        for slot in source_values.expression_slots_for_function(function_name):
            source_value = _constant_slot_value(slot)
            if source_value is None or source_value == 0:
                continue
            for target in target_values:
                if target.value == source_value:
                    continue
                key = (slot.slot_node_id, source_value, target.label)
                if key in seen:
                    continue
                seen.add(key)
                yielded = True
                yield _build_constant_replacement_splice(inputs, lowering, slot, target)
    if not yielded:
        raise UnsupportedSynthesisError("no source integer constants available for compiled delta constants")


def _enumerate_replacement_delta_splices(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    config: SynthesisConfig | None = None,
) -> Iterable[DeltaSplice]:
    config = config or SynthesisConfig()
    if lowering.region.kind != "replacement":
        return
    consumer_arg_index = _arg_index_from_role(lowering.region.target_consumer_role)
    if consumer_arg_index is None:
        return

    for base_slot in _source_slot_candidates(inputs, source_values, computation, lowering, config):
        try:
            for site in _replacement_sites_for_slot(
                inputs.source_program,
                source_values,
                base_slot,
                lowering,
                consumer_arg_index,
            ):
                for index_bindings in _index_binding_candidates(
                    inputs,
                    source_bindings,
                    computation,
                    lowering,
                    site.input_slot,
                    config,
                ):
                    load_bindings, load_kernel_arguments = _load_bindings_for_slot(
                        inputs,
                        computation,
                        lowering,
                        site.input_slot,
                        index_bindings,
                        config,
                    )
                    site = _replacement_site_with_kernel_arguments(site, load_kernel_arguments)
                    bindings = {**load_bindings, **index_bindings}
                    for scale_option in _source_delta_scale_binding_options(inputs, source_values, site.input_slot, computation, config):
                        site_for_splice = _replacement_site_with_kernel_arguments(site, scale_option.kernel_arguments)
                        yield _build_replacement_delta_splice(
                            inputs,
                            computation,
                            lowering,
                            helper_name,
                            site_for_splice,
                            {**bindings, **scale_option.bindings},
                            config,
                        )
        except UnsupportedSynthesisError:
            continue


def _enumerate_output_tail_delta_splices(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    config: SynthesisConfig | None = None,
) -> Iterable[DeltaSplice]:
    config = config or SynthesisConfig()
    if lowering.region.kind != "output":
        return

    yielded = False
    failures: list[str] = []
    saw_slot = False
    index_symbols = _output_tail_index_symbols(computation, lowering)
    for base_slot in _source_slot_candidates(inputs, source_values, computation, lowering, config):
        saw_slot = True
        for site in _output_tail_sites_for_slot(inputs, base_slot, computation, lowering):
            try:
                for index_bindings in _index_binding_candidates_for_symbols(
                    inputs,
                    source_bindings,
                    computation,
                    lowering,
                    site.input_slot,
                    index_symbols,
                    scope_node_id=site.consumer_node_id,
                    config=config,
                ):
                    load_bindings, load_kernel_arguments = _load_bindings_for_slot(
                        inputs,
                        computation,
                        lowering,
                        site.input_slot,
                        index_bindings,
                        config,
                    )
                    site = _output_tail_site_with_kernel_arguments(site, load_kernel_arguments)
                    yielded = True
                    bindings = {**load_bindings, **index_bindings}
                    for scale_option in _source_delta_scale_binding_options(inputs, source_values, site.input_slot, computation, config):
                        site_for_splice = _output_tail_site_with_kernel_arguments(site, scale_option.kernel_arguments)
                        yield _build_output_tail_delta_splice(
                            inputs,
                            computation,
                            lowering,
                            helper_name,
                            site_for_splice,
                            {**bindings, **scale_option.bindings},
                            config,
                        )
            except UnsupportedSynthesisError as exc:
                failures.append(str(exc))
    if not saw_slot:
        raise UnsupportedSynthesisError("output-tail delta has no source anchor slot candidates")
    if not yielded and failures:
        raise UnsupportedSynthesisError("no output-tail source binding candidates; " + "; ".join(failures[:5]))


def _build_replacement_delta_splice(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    site: _ReplacementSite,
    bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> DeltaSplice:
    scalar_bindings, scalar_arguments = _scalar_bindings_for_slot(inputs, site.input_slot, computation, config)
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
                kernel_arguments=_merge_kernel_arguments((*site.input_slot.kernel_arguments, *scalar_arguments)),
            ),
            input_holes=tuple(_source_holes_for_bindings(site.input_slot, computation)),
            dropped_node_ids=site.dropped_node_ids,
        ),
        fragment=fragment,
        bindings={
            "__slot_output": ast.Name(id=site.output_name, ctx=ast.Store()),
            **scalar_bindings,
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


def _build_output_tail_delta_splice(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    site: _OutputTailSite,
    bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> DeltaSplice:
    scalar_bindings, scalar_arguments = _scalar_bindings_for_slot(inputs, site.input_slot, computation, config)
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
                kernel_arguments=_merge_kernel_arguments((*site.input_slot.kernel_arguments, *scalar_arguments)),
            ),
            input_holes=tuple(_source_holes_for_bindings(site.input_slot, computation)),
            placement="before_consumer",
        ),
        fragment=fragment,
        bindings={
            "__slot_output": ast.Name(id=site.output_name, ctx=ast.Store()),
            **scalar_bindings,
            **bindings,
        },
        metadata={
            "kind": "compiled_delta_output_tail",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "target_consumer_role": lowering.region.target_consumer_role,
            "helper": helper_name,
        },
    )


def _replacement_sites_for_slot(
    source_program: SourceProgram,
    source_values: SourceValueGraph,
    input_slot: SourceValueSlot,
    lowering: DeltaLowering,
    consumer_arg_index: int,
) -> Iterable[_ReplacementSite]:
    block_info = _statement_block_for_node(source_program, input_slot.producer_node_id)
    if block_info is None:
        return
    block, producer_index = block_info
    source_call_names = _source_call_names_for_target(lowering.region.target_consumer_op)
    if not source_call_names:
        return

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
        if not dropped_node_ids:
            continue
        for candidate_slot in source_values.replacement_input_slots(
            block,
            producer_index,
            boundary_index,
            input_slot,
        ):
            yield _ReplacementSite(
                input_slot=candidate_slot,
                output_name=output_name,
                consumer_node_id=consumer_node_id,
                dropped_node_ids=dropped_node_ids,
            )
        return


def _output_tail_sites_for_slot(
    inputs: SynthesisInputs,
    input_slot: SourceValueSlot,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> Iterable[_OutputTailSite]:
    source_info = inputs.source_program.source_map.get(input_slot.producer_node_id)
    if source_info is None:
        return
    function = inputs.source_program.functions.get(source_info.function_name)
    if function is None:
        return

    external_arguments = _external_kernel_arguments(
        inputs,
        computation,
        lowering,
        kernel_name=source_info.function_name,
    )
    if _external_load_buffers(computation, lowering) and not external_arguments:
        raise UnsupportedSynthesisError("output-tail delta needs external tensor bindings but none are available")

    statements = list(_statements_in_execution_order(function.node.body))
    anchor_index = next(
        (index for index, stmt in enumerate(statements) if get_source_node_id(stmt) == input_slot.producer_node_id),
        None,
    )
    if anchor_index is None:
        return

    for stmt in statements[anchor_index + 1 :]:
        call = _first_matching_call(stmt, {"tl.store"})
        if call is None or len(call.args) < 2:
            continue
        output_name = _argument_value_name(call.args[1])
        if output_name is None:
            continue
        consumer_node_id = get_source_node_id(stmt)
        if consumer_node_id is None:
            continue
        yield _OutputTailSite(
            input_slot=SourceValueSlot(
                producer_node_id=input_slot.producer_node_id,
                consumer_node_id=consumer_node_id,
                value_name=input_slot.value_name,
                value_expr=_slot_value_expr(input_slot),
                placement=input_slot.placement,
                kernel_arguments=external_arguments,
            ),
            output_name=output_name,
            consumer_node_id=consumer_node_id,
        )
        return


def _build_delta_splice(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    slot: SourceValueSlot,
    bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> DeltaSplice:
    scalar_bindings, scalar_arguments = _scalar_bindings_for_slot(inputs, slot, computation, config)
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
    slot = _slot_with_kernel_arguments(slot, scalar_arguments)
    return DeltaSplice(
        cut=SourceCut(
            slot=slot,
            input_holes=tuple(_source_holes_for_bindings(slot, computation)),
            placement=slot.placement,
        ),
        fragment=fragment,
        bindings={
            "__slot_output": ast.Name(id=value_name, ctx=ast.Store()),
            **scalar_bindings,
            **bindings,
        },
        metadata={
            "kind": "compiled_delta_expression",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "helper": helper_name,
        },
    )


def _build_expression_delta_splice(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    helper_name: str,
    slot: SourceValueSlot,
    bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> DeltaSplice:
    scalar_bindings, scalar_arguments = _scalar_bindings_for_slot(inputs, slot, computation, config)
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
    fragment = DeltaFragment(statements=(statement,), output_name=None)
    slot = _slot_with_kernel_arguments(slot, scalar_arguments)
    return DeltaSplice(
        cut=SourceCut(
            slot=slot,
            input_holes=tuple(_source_holes_for_bindings(slot, computation)),
            placement="replace_expr",
        ),
        fragment=fragment,
        bindings={**scalar_bindings, **bindings},
        metadata={
            "kind": "compiled_delta_expression_replace",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "helper": helper_name,
        },
    )


def _build_constant_replacement_splice(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    slot: SourceValueSlot,
    target: _ConstantReplacementTarget,
) -> DeltaSplice:
    kernel_arguments = _constant_replacement_kernel_arguments(inputs, slot, target)
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=copy.deepcopy(target.expr),
    )
    return DeltaSplice(
        cut=SourceCut(
            slot=_slot_with_kernel_arguments(slot, kernel_arguments),
            placement="replace_expr",
        ),
        fragment=DeltaFragment(statements=(statement,), output_name=None),
        bindings={},
        metadata={
            "kind": "compiled_delta_constant_replace",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "source_value": slot.value_name,
            "target_value": target.label,
            "uses_helper": False,
        },
    )


def _constant_replacement_kernel_arguments(
    inputs: SynthesisInputs,
    slot: SourceValueSlot,
    target: _ConstantReplacementTarget,
) -> tuple[KernelArgument, ...]:
    if target.scalar_symbol is None:
        return ()
    function_name = _source_function_name_for_node(inputs.source_program, slot.producer_node_id)
    if function_name is None:
        return ()
    binding = inputs.scalar_env.binding(target.scalar_symbol)
    if binding is None:
        raise UnsupportedSynthesisError(f"delta scalar {target.scalar_symbol!r} has no host binding")
    return (
        KernelArgument(
            kernel_name=function_name,
            arg_name=target.scalar_symbol,
            source_expr=copy.deepcopy(binding.source_expr),
        ),
    )


def _compile_wrapper_helper_splice(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    helper_name: str,
) -> tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...], DeltaSplice]:
    source_call = _entrypoint_return_call_site(inputs)
    if source_call is None:
        raise UnsupportedSynthesisError("output delta has no source call expression slot")
    helper_functions, helper_args = _compile_wrapper_helper_functions(inputs, lowering, helper_name, source_call)
    source_arg_names = helper_args[: _source_call_positional_tensor_arg_count(source_call)]
    bindings = {
        name: copy.deepcopy(arg)
        for name, arg in zip(source_arg_names, source_call.call.args, strict=False)
    }
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=ast.Call(
            func=ast.Name(id=helper_name, ctx=ast.Load()),
            args=[ast.Name(id=name, ctx=ast.Load()) for name in helper_args],
            keywords=[],
        ),
    )
    return helper_functions, DeltaSplice(
        cut=SourceCut(
            slot=SourceValueSlot(
                producer_node_id=source_call.slot.producer_node_id,
                consumer_node_id=source_call.slot.consumer_node_id,
                slot_node_id=source_call.slot.slot_node_id,
                value_name=source_call.slot.value_name,
                value_expr=copy.deepcopy(source_call.slot.value_expr),
            ),
            placement="replace_expr",
        ),
        fragment=DeltaFragment(statements=(statement,), output_name=None),
        bindings=bindings,
        metadata={
            "kind": "compiled_delta_wrapper_helper",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "helper": helper_name,
        },
    )


def _pointwise_source_kernel_loop_program_groups(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    lowering: DeltaLowering,
    lowering_index: int,
) -> Iterable[_LoweringSpliceGroup]:
    if lowering.region.kind != "output" or lowering.loop_program is None:
        return
    if lowering.loop_program.reduction_stages:
        return
    pointwise = lowering.loop_program.pointwise_stages
    if len(pointwise) != 2:
        return

    pre_stage, final_stage = pointwise
    if len(pre_stage.var_ranges) != 2 or len(final_stage.var_ranges) != 2:
        raise UnsupportedSynthesisError("source value-flow pointwise synthesis requires two rank-2 stages")

    pre_computation = compile_loop_body_delta(pre_stage, inputs.scalar_env)
    final_computation = compile_loop_body_delta(final_stage, inputs.scalar_env)
    pre_helper_name = f"{_fresh_helper_name(inputs.source_program, lowering_index)}_pre"
    post_helper_name = f"{_fresh_helper_name(inputs.source_program, lowering_index)}_post"
    pre_helper = _compile_delta_helper_function(pre_helper_name, pre_computation)
    post_helper = _compile_delta_helper_function(post_helper_name, final_computation)

    splice_index = 0
    emitted = False
    for flow in source_values.kernel_loop_value_flows():
        if flow.output_edge.placement != "before_consumer":
            continue

        for input_edge in flow.input_edges:
            if input_edge.placement != "replace_expr":
                continue
            continuation_scale = _source_value_flow_continuation_scale(inputs, flow.output_edge)
            pre_splice = _build_source_value_edge_splice(
                inputs,
                lowering,
                pre_computation,
                pre_stage,
                pre_helper_name,
                input_edge,
                stage_role="source_input",
                output_scale=continuation_scale,
            )
            pre_options = [_SpliceOption((pre_splice,))]
            if input_edge.slot.consumer_node_id is not None and input_edge.slot.slot_node_id is not None:
                temp_name = _fresh_multi_use_temp_name(
                    inputs,
                    input_edge.kernel_name,
                    lowering_index,
                    input_edge.slot.slot_node_id,
                )
                temp_splice = _materialize_source_value_edge_splice(pre_splice, input_edge, temp_name)
                rewrite_splice = _build_multi_use_rewrite_splice(lowering, input_edge.slot, temp_name)
                pre_options.insert(0, _SpliceOption((temp_splice, rewrite_splice)))
            emitted = True
            yield _LoweringSpliceGroup(
                group_key=(lowering_index, splice_index),
                lowering_index=lowering_index,
                lowering=lowering,
                computation=pre_computation,
                helper_functions=(pre_helper,),
                options=tuple(pre_options),
            )
            splice_index += 1

        post_splice = _build_source_value_edge_splice(
            inputs,
            lowering,
            final_computation,
            final_stage,
            post_helper_name,
            flow.output_edge,
            stage_role="source_output",
        )
        emitted = True
        yield _LoweringSpliceGroup(
            group_key=(lowering_index, splice_index),
            lowering_index=lowering_index,
            lowering=lowering,
            computation=final_computation,
            helper_functions=(post_helper,),
            options=(_SpliceOption((post_splice,)),),
        )
        splice_index += 1

    if not emitted:
        raise UnsupportedSynthesisError("source value-flow pointwise synthesis found no source edges")


def _build_source_value_edge_splice(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    computation: DeltaComputation,
    stage: InductorLoopBody,
    helper_name: str,
    edge: SourceValueEdge,
    stage_role: str,
    output_scale: ast.expr | None = None,
) -> DeltaSplice:
    helper_args = [ast.Name(id=placeholder, ctx=ast.Load()) for placeholder in _helper_parameter_names(computation)]
    bindings, kernel_arguments = _source_value_edge_stage_bindings(
        inputs,
        lowering,
        computation,
        stage,
        edge,
    )
    scalar_bindings, scalar_arguments = _scalar_bindings_for_kernel(
        inputs,
        edge.kernel_name,
        computation,
    )
    bindings = {**scalar_bindings, **bindings}
    kernel_arguments = _merge_kernel_arguments((*kernel_arguments, *scalar_arguments))
    output_name = None
    if edge.placement == "before_consumer":
        bindings = {
            "__slot_output": ast.Name(id=edge.slot.value_name, ctx=ast.Store()),
            **bindings,
        }
        output_name = edge.slot.value_name
    slot = _source_value_edge_slot(edge, kernel_arguments)
    helper_call: ast.expr = ast.Call(func=ast.Name(id=helper_name, ctx=ast.Load()), args=helper_args, keywords=[])
    if output_scale is not None:
        helper_call = ast.BinOp(
            left=helper_call,
            op=ast.Div(),
            right=copy.deepcopy(output_scale),
        )
    statement = ast.Assign(
        targets=[ast.Name(id="__slot_output", ctx=ast.Store())],
        value=helper_call,
    )
    return DeltaSplice(
        cut=SourceCut(
            slot=slot,
            input_holes=tuple(_source_holes_for_bindings(slot, computation)),
            placement=edge.placement,
        ),
        fragment=DeltaFragment(statements=(statement,), output_name=output_name),
        bindings=bindings,
        metadata={
            "kind": "compiled_delta_source_value_edge",
            "stage_role": stage_role,
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "helper": helper_name,
        },
    )


def _materialize_source_value_edge_splice(
    splice: DeltaSplice,
    edge: SourceValueEdge,
    temp_name: str,
) -> DeltaSplice:
    bindings = {
        "__slot_output": ast.Name(id=temp_name, ctx=ast.Store()),
        **{name: copy.deepcopy(expr) for name, expr in splice.bindings.items() if name != "__slot_output"},
    }
    statements = tuple(copy.deepcopy(stmt) for stmt in splice.fragment.statements)
    if edge.placement == "replace_expr" and edge.slot.value_expr is not None:
        statements = tuple(_cast_fragment_output_to_source_value(stmt, edge.slot.value_expr) for stmt in statements)
    return DeltaSplice(
        cut=SourceCut(
            slot=SourceValueSlot(
                producer_node_id=edge.slot.producer_node_id,
                consumer_node_id=edge.slot.consumer_node_id,
                slot_node_id=edge.slot.slot_node_id,
                value_name=temp_name,
                value_expr=copy.deepcopy(edge.slot.value_expr),
                placement="before_consumer",
                kernel_arguments=splice.cut.slot.kernel_arguments,
            ),
            input_holes=splice.cut.input_holes,
            placement="before_consumer",
        ),
        fragment=DeltaFragment(statements=statements, output_name=temp_name),
        bindings=bindings,
        metadata={**splice.metadata, "materialized": True},
    )


def _cast_fragment_output_to_source_value(stmt: ast.stmt, source_value: ast.expr) -> ast.stmt:
    if not isinstance(stmt, ast.Assign):
        return stmt
    stmt = copy.deepcopy(stmt)
    stmt.value = ast.Call(
        func=ast.Attribute(value=stmt.value, attr="to", ctx=ast.Load()),
        args=[
            ast.Attribute(
                value=copy.deepcopy(source_value),
                attr="dtype",
                ctx=ast.Load(),
            )
        ],
        keywords=[],
    )
    return stmt


def _source_value_flow_continuation_scale(
    inputs: SynthesisInputs,
    output_edge: SourceValueEdge,
) -> ast.expr | None:
    consumer_node_id = output_edge.slot.consumer_node_id
    if consumer_node_id is None:
        return None
    function_name = _source_function_name_for_node(inputs.source_program, consumer_node_id)
    if function_name is None:
        return None
    function = inputs.source_program.functions.get(function_name)
    if function is None:
        return None
    producer_node_id = output_edge.slot.producer_node_id
    value_name = output_edge.slot.value_name
    statements = list(_statements_in_execution_order(function.node.body))
    in_window = False
    for stmt in statements:
        node_id = get_source_node_id(stmt)
        if node_id == producer_node_id:
            in_window = True
            continue
        if node_id == consumer_node_id:
            return None
        if not in_window:
            continue
        scale = _direct_assignment_scale(stmt, value_name)
        if scale is not None:
            return scale
    return None


def _direct_assignment_scale(stmt: ast.stmt, value_name: str) -> ast.expr | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, ast.Name) or target.id != value_name:
        return None
    return _direct_value_scale_expr(stmt.value, value_name)


def _source_value_edge_slot(
    edge: SourceValueEdge,
    kernel_arguments: tuple[KernelArgument, ...],
) -> SourceValueSlot:
    return SourceValueSlot(
        producer_node_id=edge.slot.producer_node_id,
        consumer_node_id=edge.slot.consumer_node_id,
        slot_node_id=edge.slot.slot_node_id,
        value_name=edge.slot.value_name,
        value_expr=copy.deepcopy(edge.slot.value_expr),
        placement=edge.slot.placement,
        kernel_arguments=_merge_kernel_arguments((*edge.slot.kernel_arguments, *kernel_arguments)),
    )


def _source_value_edge_stage_bindings(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    computation: DeltaComputation,
    stage: InductorLoopBody,
    edge: SourceValueEdge,
) -> tuple[dict[str, ast.expr], tuple[KernelArgument, ...]]:
    bindings: dict[str, ast.expr] = {}
    kernel_arguments: list[KernelArgument] = []
    input_buffers = stage.input_buffers
    origins = _input_buffer_origins_for_buffers(lowering, input_buffers, prefer_placeholder_origins=True)
    axis_exprs = edge.axis_exprs
    symbols = sorted(stage.var_ranges, key=_symbol_sort_key)
    if len(axis_exprs) < len(symbols):
        raise UnsupportedSynthesisError(
            f"source value edge has {len(axis_exprs)} source axes for {len(symbols)} stage axes"
        )
    index_bindings = {
        _index_placeholder(symbol): copy.deepcopy(expr)
        for symbol, expr in zip(symbols, axis_exprs, strict=False)
    }
    source_values_by_external_arg = dict(edge.source_values_by_external_arg)
    for buffer in sorted(_collect_load_buffers(computation.value)):
        placeholder = _load_placeholder(buffer)
        origin = origins.get(buffer)
        if origin is None:
            if edge.placement == "before_consumer":
                _require_identity_anchor_access(computation, buffer)
                bindings[placeholder] = _slot_value_expr(edge.slot)
                continue
            raise UnsupportedSynthesisError(f"source value edge cannot bind internal buffer {buffer!r}")
        if origin == lowering.region.target_anchor:
            _require_identity_anchor_access(computation, buffer)
            source_expr = source_values_by_external_arg.get(
                _external_tensor_arg_name(inputs, origin) or ""
            )
            bindings[placeholder] = copy.deepcopy(source_expr) if source_expr is not None else _slot_value_expr(edge.slot)
            continue
        external_arg = _external_tensor_arg_name(inputs, origin)
        if external_arg is None:
            continue
        source_expr = source_values_by_external_arg.get(external_arg)
        if source_expr is not None:
            _require_identity_anchor_access(computation, buffer)
            bindings[placeholder] = copy.deepcopy(source_expr)
        else:
            arg_name, kernel_argument = _kernel_arg_for_source_value_edge_external_tensor(inputs, edge, external_arg)
            bind_shape_arguments = kernel_argument is not None
            if kernel_argument is not None:
                kernel_arguments.append(kernel_argument)
            input_shape = _input_buffer_shape_from_buffers(lowering, input_buffers, buffer)
            if bind_shape_arguments:
                kernel_arguments.extend(_external_tensor_shape_kernel_arguments(edge.kernel_name, arg_name, input_shape))
            bindings[placeholder] = _external_tensor_load_expr(
                computation.value,
                buffer,
                arg_name,
                index_bindings,
                input_shape,
                bind_shape_arguments=bind_shape_arguments,
                source_axis_masks=edge.axis_masks,
            )
    if not bindings:
        raise UnsupportedSynthesisError("source value edge could not bind any stage inputs")
    return bindings, tuple(kernel_arguments)


def _kernel_arg_for_source_value_edge_external_tensor(
    inputs: SynthesisInputs,
    edge: SourceValueEdge,
    external_arg: str,
) -> tuple[str, KernelArgument | None]:
    existing = dict(edge.kernel_param_by_external_arg).get(external_arg)
    if existing is not None:
        return existing, None
    existing_names = set(_kernel_parameter_names(inputs, edge.kernel_name))
    existing_names.update(_kernel_local_names(inputs, edge.kernel_name))
    arg_name = _unique_kernel_arg_name(external_arg, existing_names)
    return arg_name, KernelArgument(
        kernel_name=edge.kernel_name,
        arg_name=arg_name,
        source_expr=ast.Name(id=external_arg, ctx=ast.Load()),
    )
@dataclass(frozen=True)
class _ReductionKernelSpec:
    wrapper_name: str
    kernel_name: str
    helper_args: tuple[str, ...]
    source_arg_count: int
    input_buffer_args: dict[str, str]
    input_buffer_shapes: dict[str, tuple[int, ...]]
    source_producer: "_SourceProducerSpec | None"
    reductions: tuple[InductorLoopBody, ...]
    final_stage: InductorLoopBody


@dataclass(frozen=True)
class _SourceCallSite:
    slot: SourceValueSlot
    call: ast.Call


@dataclass(frozen=True)
class _SourceProducerSpec:
    buffer_name: str
    value_arg: str
    index_arg: str
    source_shape: tuple[int, int, int]


@dataclass(frozen=True)
class _StageSymbol:
    expr: ast.expr
    mask: ast.expr | None
    role: str


@dataclass(frozen=True)
class _TritonStageContext:
    stage: InductorLoopBody
    symbols: dict[str, _StageSymbol]
    input_buffer_args: dict[str, str]
    input_buffer_shapes: dict[str, tuple[int, ...]]
    source_producer: _SourceProducerSpec | None
    accumulator_names: dict[str, str]


@dataclass(frozen=True)
class _TensorAxisBinding:
    symbol: str
    offset: int = 0


@dataclass(frozen=True)
class _RowVectorKernelContract:
    kernel_name: str
    row_name: str
    vector_name: str
    mask_name: str
    extent_name: str
    anchor_node_id: SourceNodeId
    drop_node_ids: tuple[SourceNodeId, ...]
    rank2_offset: ast.expr
    rank1_offset: ast.expr | None
    store_pointer: ast.expr
    store_keywords: tuple[ast.keyword, ...]


@dataclass(frozen=True)
class _SourceKernelInputBinding:
    buffer_name: str
    arg_name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: ast.expr
    mask: ast.expr
    kernel_argument: KernelArgument | None = None


@dataclass(frozen=True)
class _SourceKernelPatchContext:
    symbols: dict[str, _StageSymbol]
    input_values: dict[str, str]
    accumulator_names: dict[str, str]
    extent_name: str
    extent_value: int
    scalar_literal_bindings: dict[tuple[str, object], str]
    online_softmax_max_name: str | None = None


def _enumerate_source_kernel_loop_program_splices(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
) -> Iterable[DeltaSplice]:
    if lowering.region.kind != "output" or lowering.loop_program is None:
        return

    contract = _row_vector_source_kernel_contract(inputs)
    statements, kernel_arguments = _compile_source_kernel_loop_program_statements(inputs, lowering, contract)
    yield DeltaSplice(
        cut=SourceCut(
            slot=SourceValueSlot(
                producer_node_id=contract.anchor_node_id,
                value_name="__kernmorph_source_kernel_body",
                kernel_arguments=kernel_arguments,
            ),
            dropped_node_ids=contract.drop_node_ids,
        ),
        fragment=DeltaFragment(statements=statements, output_name=None),
        bindings={},
        metadata={
            "kind": "compiled_delta_source_kernel_loop_program",
            "target_anchor": lowering.region.target_anchor,
            "target_output": lowering.region.target_output,
            "uses_helper": False,
        },
    )


def _row_vector_source_kernel_contract(inputs: SynthesisInputs) -> _RowVectorKernelContract:
    launched = [kernel for kernel in inputs.source_program.kernels.values() if kernel.launched_from_entrypoint]
    if len(launched) != 1:
        raise UnsupportedSynthesisError(
            f"source-kernel LoopProgram backend requires one launched Triton kernel, got {len(launched)}"
        )
    kernel = launched[0]
    for block, row_hint in _row_vector_statement_blocks(kernel.node.body):
        contract = _row_vector_contract_for_block(kernel.name, block, row_hint)
        if contract is not None:
            return contract
    raise UnsupportedSynthesisError("source-kernel LoopProgram backend cannot find a row-vector kernel body")


def _row_vector_contract_for_block(
    kernel_name: str,
    body: list[ast.stmt],
    row_hint: str | None,
) -> _RowVectorKernelContract | None:
    row_name = row_hint or _assigned_call_result(body, "tl.program_id", expected_arg=0)
    if row_name is None:
        return None
    vector_name = _assigned_call_result(body, "tl.arange")
    if vector_name is None:
        return None

    mask_index, mask_name, extent_name = _row_vector_mask_assignment(body, vector_name)
    if mask_index is None or mask_name is None or extent_name is None:
        return None
    anchor_node_id = get_source_node_id(body[mask_index])
    if anchor_node_id is None:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend mask has no source node id")

    rank2_offset = _first_load_offset_with_names_in_block(body, {row_name, vector_name})
    rank1_offset = _first_load_offset_with_names_in_block(body, {vector_name}, forbidden_names={row_name})
    if rank2_offset is None:
        return None

    store = _first_store_with_resolved_pointer(body)
    if store is None:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend cannot find tl.store")
    store_call, store_pointer = store

    drop_node_ids = tuple(
        node_id
        for stmt in body[mask_index + 1 :]
        if (node_id := get_source_node_id(stmt)) is not None
    )
    if not drop_node_ids:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend has no source body to replace")

    return _RowVectorKernelContract(
        kernel_name=kernel_name,
        row_name=row_name,
        vector_name=vector_name,
        mask_name=mask_name,
        extent_name=extent_name,
        anchor_node_id=anchor_node_id,
        drop_node_ids=drop_node_ids,
        rank2_offset=copy.deepcopy(rank2_offset),
        rank1_offset=copy.deepcopy(rank1_offset) if rank1_offset is not None else None,
        store_pointer=copy.deepcopy(store_pointer),
        store_keywords=tuple(copy.deepcopy(keyword) for keyword in store_call.keywords),
    )


def _compile_source_kernel_loop_program_statements(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    contract: _RowVectorKernelContract,
) -> tuple[tuple[ast.stmt, ...], tuple[KernelArgument, ...]]:
    if lowering.loop_program is None:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend requires a LoopProgram")
    reductions = lowering.loop_program.reduction_stages
    pointwise = lowering.loop_program.pointwise_stages
    if not reductions:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend requires a reduction stage")
    if len(pointwise) != 1:
        raise UnsupportedSynthesisError(
            f"source-kernel LoopProgram backend requires one final pointwise stage, got {len(pointwise)}"
        )
    final_stage = pointwise[0]
    if len(final_stage.var_ranges) != 2:
        raise UnsupportedSynthesisError(
            f"source-kernel LoopProgram backend requires rank-2 final stage, got {final_stage.var_ranges}"
        )
    for stage in reductions:
        _validate_source_kernel_reduction_stage(stage)
    _validate_row_vector_loop_program_axes(reductions, final_stage)

    input_bindings = _source_kernel_input_bindings(inputs, lowering, contract)
    input_value_names = {binding.buffer_name: f"__km_in_{_identifier_suffix(binding.buffer_name)}" for binding in input_bindings}
    accumulator_names = {stage.store_buffer: f"__km_acc_{_identifier_suffix(stage.store_buffer)}" for stage in reductions}
    extent_value = _source_kernel_extent_value(lowering)
    scalar_literal_bindings = _source_kernel_scalar_literal_bindings(inputs, contract)
    statements: list[ast.stmt] = []

    for binding in input_bindings:
        statements.append(
            ast.Assign(
                targets=[ast.Name(id=input_value_names[binding.buffer_name], ctx=ast.Store())],
                value=_source_kernel_load_expr(binding),
            )
        )

    online_softmax_max_name: str | None = None
    for stage in reductions:
        context = _source_kernel_patch_context(
            stage,
            final_stage,
            contract,
            input_value_names,
            accumulator_names,
            extent_value,
            scalar_literal_bindings,
            online_softmax_max_name,
        )
        statements.append(
            ast.Assign(
                targets=[ast.Name(id=accumulator_names[stage.store_buffer], ctx=ast.Store())],
                value=_source_kernel_expr_to_ast(stage.store_value, context),
            )
        )
        if _is_online_softmax_reduce_getitem(stage.store_value, 0):
            online_softmax_max_name = accumulator_names[stage.store_buffer]

    final_context = _source_kernel_patch_context(
        final_stage,
        final_stage,
        contract,
        input_value_names,
        accumulator_names,
        extent_value,
        scalar_literal_bindings,
        online_softmax_max_name,
    )
    statements.append(
        ast.Assign(
            targets=[ast.Name(id="__km_result", ctx=ast.Store())],
            value=_source_kernel_expr_to_ast(final_stage.store_value, final_context),
        )
    )
    statements.append(
        ast.Expr(
            value=ast.Call(
                func=_parse_expr("tl.store"),
                args=[copy.deepcopy(contract.store_pointer), ast.Name(id="__km_result", ctx=ast.Load())],
                keywords=tuple(copy.deepcopy(keyword) for keyword in contract.store_keywords),
            )
        )
    )
    return tuple(statements), tuple(
        binding.kernel_argument for binding in input_bindings if binding.kernel_argument is not None
    )


def _validate_row_vector_loop_program_axes(
    reductions: tuple[InductorLoopBody, ...],
    final_stage: InductorLoopBody,
) -> None:
    final_symbols = sorted(final_stage.var_ranges, key=_symbol_sort_key)
    if len(final_symbols) != 2:
        raise UnsupportedSynthesisError(f"source-kernel LoopProgram backend requires two final symbols, got {final_symbols}")
    output_extent = final_stage.var_ranges[final_symbols[1]]
    for stage in reductions:
        roles = _stage_symbol_roles(stage, final_stage)
        reduce_symbols = [symbol for symbol, role in roles.items() if role == "reduce"]
        if len(reduce_symbols) != 1:
            raise UnsupportedSynthesisError(f"source-kernel LoopProgram backend requires one reduce axis, got {roles}")
        if stage.var_ranges[reduce_symbols[0]] != output_extent:
            raise UnsupportedSynthesisError(
                "source-kernel LoopProgram backend requires reduce extent to match output vector extent"
            )


def _source_kernel_input_bindings(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    contract: _RowVectorKernelContract,
) -> tuple[_SourceKernelInputBinding, ...]:
    if not lowering.placeholder_inputs:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend has no placeholder values")
    external_arg_by_index = _entrypoint_arg_names_for_delta_placeholders(inputs, lowering)
    existing_params = _existing_source_kernel_input_params(inputs, contract)
    kernel_arg_names = set(_kernel_parameter_names(inputs, contract.kernel_name))
    kernel_arg_names.update(_kernel_local_names(inputs, contract.kernel_name))

    bindings: list[_SourceKernelInputBinding] = []
    seen_buffers: set[str] = set()
    for input_buffer in _loop_program_input_buffers(lowering.loop_program):
        if input_buffer.buffer_name in seen_buffers:
            continue
        seen_buffers.add(input_buffer.buffer_name)
        if input_buffer.graph_arg_index >= len(external_arg_by_index):
            raise UnsupportedSynthesisError(
                f"source-kernel LoopProgram backend cannot bind graph arg {input_buffer.graph_arg_index}"
            )
        external_arg = external_arg_by_index[input_buffer.graph_arg_index]
        shape = tuple(int(dim) for dim in lowering.placeholder_inputs[input_buffer.graph_arg_index].shape)
        if len(shape) == 2:
            offset = copy.deepcopy(contract.rank2_offset)
        elif len(shape) == 1:
            if contract.rank1_offset is None:
                raise UnsupportedSynthesisError("source-kernel LoopProgram backend cannot infer rank-1 source load offset")
            offset = copy.deepcopy(contract.rank1_offset)
        else:
            raise UnsupportedSynthesisError(f"source-kernel LoopProgram backend only supports rank-1/2 inputs, got {shape}")

        existing_param = existing_params.get(external_arg)
        if existing_param is not None:
            arg_name = existing_param
            kernel_argument = None
        else:
            arg_name = _unique_kernel_arg_name(external_arg, kernel_arg_names)
            kernel_arg_names.add(arg_name)
            kernel_argument = KernelArgument(
                kernel_name=contract.kernel_name,
                arg_name=arg_name,
                source_expr=ast.Name(id=external_arg, ctx=ast.Load()),
            )
        bindings.append(
            _SourceKernelInputBinding(
                buffer_name=input_buffer.buffer_name,
                arg_name=arg_name,
                shape=shape,
                dtype=lowering.placeholder_inputs[input_buffer.graph_arg_index].dtype,
                offset=offset,
                mask=ast.Name(id=contract.mask_name, ctx=ast.Load()),
                kernel_argument=kernel_argument,
            )
        )
    return tuple(bindings)


def _loop_program_input_buffers(loop_program) -> tuple[InductorInputBuffer, ...]:
    buffers: list[InductorInputBuffer] = []
    seen: set[str] = set()
    for stage in loop_program.stages:
        for input_buffer in stage.input_buffers:
            if input_buffer.buffer_name in seen:
                continue
            seen.add(input_buffer.buffer_name)
            buffers.append(input_buffer)
    return tuple(sorted(buffers, key=lambda item: item.graph_arg_index))


def _existing_source_kernel_input_params(
    inputs: SynthesisInputs,
    contract: _RowVectorKernelContract,
) -> dict[str, str]:
    entrypoint = inputs.source_program.functions.get("run_kernmorph_source")
    kernel = inputs.source_program.kernels.get(contract.kernel_name)
    if entrypoint is None or kernel is None:
        return {}
    launch = _first_launch_call(entrypoint.node.body, contract.kernel_name)
    if launch is None:
        return {}

    load_roots = _kernel_load_root_names(kernel.node)
    parameter_names = _positional_arg_names(kernel.node)
    dependency_env = _entrypoint_dependencies_before_launch(entrypoint.node.body, launch)
    result: dict[str, str] = {}
    for parameter, actual in zip(parameter_names, launch.args, strict=False):
        if parameter not in load_roots:
            continue
        deps = _expr_dependencies(actual, dependency_env)
        for dep in sorted(deps):
            result.setdefault(dep, parameter)
    return result


def _kernel_parameter_names(inputs: SynthesisInputs, kernel_name: str) -> tuple[str, ...]:
    kernel = inputs.source_program.kernels.get(kernel_name)
    if kernel is None:
        return ()
    return tuple(_positional_arg_names(kernel.node))


def _kernel_local_names(inputs: SynthesisInputs, kernel_name: str) -> set[str]:
    kernel = inputs.source_program.kernels.get(kernel_name)
    if kernel is None:
        return set()
    names: set[str] = set()
    for node in ast.walk(kernel.node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _positional_arg_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]


def _entrypoint_dependencies_before_launch(
    statements: list[ast.stmt],
    launch: ast.Call,
) -> dict[str, set[str]]:
    env: dict[str, set[str]] = {}
    for stmt in statements:
        if any(node is launch for node in ast.walk(stmt)):
            break
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            continue
        value = stmt.value
        if value is None:
            continue
        deps = _expr_dependencies(value, env)
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for target in targets:
            for name in _target_names(target):
                env[name] = set(deps) or {name}
    return env


def _expr_dependencies(expr: ast.AST, env: dict[str, set[str]]) -> set[str]:
    deps: set[str] = set()
    for name in _loaded_name_ids(expr):
        deps.update(env.get(name, {name}))
    return deps


def _kernel_load_root_names(kernel: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    roots: set[str] = set()
    for block, _ in _row_vector_statement_blocks(kernel.body):
        env: dict[str, ast.expr] = {}
        for stmt in block:
            for call in _calls_named(stmt, "tl.load"):
                if not call.args:
                    continue
                pointer = _resolve_expr_aliases(call.args[0], env)
                root = _pointer_root_name(pointer)
                if root is not None:
                    roots.add(root)
            _update_simple_assignment_env(env, stmt)
    return roots


def _unique_kernel_arg_name(name: str, existing: set[str]) -> str:
    candidate = name
    index = 0
    while candidate in existing:
        index += 1
        candidate = f"{name}_{index}"
    return candidate


def _source_kernel_extent_value(lowering: DeltaLowering) -> int:
    pointwise = lowering.loop_program.pointwise_stages if lowering.loop_program is not None else ()
    if len(pointwise) != 1:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend cannot infer extent value")
    final_symbols = sorted(pointwise[0].var_ranges, key=_symbol_sort_key)
    if len(final_symbols) != 2:
        raise UnsupportedSynthesisError("source-kernel LoopProgram backend cannot infer vector extent value")
    return int(pointwise[0].var_ranges[final_symbols[1]])


def _source_kernel_load_expr(binding: _SourceKernelInputBinding) -> ast.expr:
    other: ast.expr = ast.Constant(value=False) if binding.dtype is torch.bool else ast.Constant(value=0.0)
    load = ast.Call(
        func=_parse_expr("tl.load"),
        args=[
            ast.BinOp(
                left=ast.Name(id=binding.arg_name, ctx=ast.Load()),
                op=ast.Add(),
                right=copy.deepcopy(binding.offset),
            )
        ],
        keywords=[
            ast.keyword(arg="mask", value=copy.deepcopy(binding.mask)),
            ast.keyword(arg="other", value=other),
        ],
    )
    if binding.dtype is torch.bool:
        return load
    return ast.Call(
        func=ast.Attribute(value=load, attr="to", ctx=ast.Load()),
        args=[_parse_expr("tl.float32")],
        keywords=[],
    )


def _source_kernel_patch_context(
    stage: InductorLoopBody,
    final_stage: InductorLoopBody,
    contract: _RowVectorKernelContract,
    input_values: dict[str, str],
    accumulator_names: dict[str, str],
    extent_value: int,
    scalar_literal_bindings: dict[tuple[str, object], str],
    online_softmax_max_name: str | None,
) -> _SourceKernelPatchContext:
    roles = _stage_symbol_roles(stage, final_stage)
    symbols: dict[str, _StageSymbol] = {}
    for symbol, role in roles.items():
        if role == "batch":
            symbols[symbol] = _StageSymbol(ast.Name(id=contract.row_name, ctx=ast.Load()), None, role)
        elif role in {"inner", "reduce"}:
            symbols[symbol] = _StageSymbol(
                ast.Name(id=contract.vector_name, ctx=ast.Load()),
                ast.Name(id=contract.mask_name, ctx=ast.Load()),
                role,
            )
        else:
            raise UnsupportedSynthesisError(f"unsupported source-kernel axis role: {role}")
    return _SourceKernelPatchContext(
        symbols=symbols,
        input_values=input_values,
        accumulator_names=accumulator_names,
        extent_name=contract.extent_name,
        extent_value=extent_value,
        scalar_literal_bindings=scalar_literal_bindings,
        online_softmax_max_name=online_softmax_max_name,
    )


def _source_kernel_expr_to_ast(expr: InductorExpr | object, context: _SourceKernelPatchContext) -> ast.expr:
    if not isinstance(expr, InductorExpr):
        return _source_kernel_literal_expr(expr, context)
    if expr.op == "constant" and len(expr.args) == 1:
        return _source_kernel_literal_expr(expr.args[0], context)
    if expr.op == "index" and len(expr.args) == 1:
        symbol = str(expr.args[0])
        if symbol not in context.symbols:
            raise UnsupportedSynthesisError(f"unbound source-kernel index symbol: {symbol}")
        return copy.deepcopy(context.symbols[symbol].expr)
    if expr.op == "load" and len(expr.args) == 2:
        buffer = str(expr.args[0])
        if buffer in context.accumulator_names:
            return ast.Name(id=context.accumulator_names[buffer], ctx=ast.Load())
        value_name = context.input_values.get(buffer)
        if value_name is None:
            raise UnsupportedSynthesisError(f"source-kernel LoopProgram backend cannot bind load buffer {buffer!r}")
        return ast.Name(id=value_name, ctx=ast.Load())
    if expr.op == "getitem" and len(expr.args) == 2:
        return _source_kernel_getitem_to_ast(expr, context)
    if expr.op == "reduction" and len(expr.args) == 4:
        if expr.args[2] not in {"sum", "max"}:
            raise UnsupportedSynthesisError(f"unsupported source-kernel reduction op: {expr.args[2]!r}")
        function_name = "tl.sum" if expr.args[2] == "sum" else "tl.max"
        return ast.Call(
            func=_parse_expr(function_name),
            args=[_source_kernel_expr_to_ast(expr.args[3], context)],
            keywords=[ast.keyword(arg="axis", value=ast.Constant(value=0))],
        )
    if expr.op == "to_dtype" and len(expr.args) == 2:
        return ast.Call(
            func=ast.Attribute(value=_source_kernel_expr_to_ast(expr.args[0], context), attr="to", ctx=ast.Load()),
            args=[_delta_dtype_to_ast(expr.args[1])],
            keywords=[],
        )
    if expr.op in {"add", "sub", "mul", "truediv"} and len(expr.args) == 2:
        return ast.BinOp(
            left=_source_kernel_expr_to_ast(expr.args[0], context),
            op=_binary_operator(expr.op),
            right=_source_kernel_expr_to_ast(expr.args[1], context),
        )
    if expr.op == "where" and len(expr.args) == 3:
        return ast.Call(
            func=_parse_expr("tl.where"),
            args=[
                _source_kernel_expr_to_ast(expr.args[0], context),
                _source_kernel_expr_to_ast(expr.args[1], context),
                _source_kernel_expr_to_ast(expr.args[2], context),
            ],
            keywords=[],
        )
    if expr.op == "logical_not" and len(expr.args) == 1:
        return ast.UnaryOp(op=ast.Invert(), operand=_source_kernel_expr_to_ast(expr.args[0], context))
    if expr.op in {"le", "lt", "ge", "gt", "eq"} and len(expr.args) == 2:
        return ast.Compare(
            left=_source_kernel_expr_to_ast(expr.args[0], context),
            ops=[_compare_operator(expr.op)],
            comparators=[_source_kernel_expr_to_ast(expr.args[1], context)],
        )
    if expr.op in {"logical_and", "logical_or", "bitwise_and", "bitwise_or"} and len(expr.args) == 2:
        return ast.BinOp(
            left=_source_kernel_expr_to_ast(expr.args[0], context),
            op=_binary_operator(expr.op),
            right=_source_kernel_expr_to_ast(expr.args[1], context),
        )
    if expr.op in {"maximum", "minimum"} and len(expr.args) == 2:
        return ast.Call(
            func=_parse_expr("tl.maximum" if expr.op == "maximum" else "tl.minimum"),
            args=[
                _source_kernel_expr_to_ast(expr.args[0], context),
                _source_kernel_expr_to_ast(expr.args[1], context),
            ],
            keywords=[],
        )
    if expr.op in {"rsqrt", "sqrt", "exp", "erf", "log"} and len(expr.args) == 1:
        return ast.Call(
            func=_parse_expr(f"tl.{expr.op}"),
            args=[_source_kernel_expr_to_ast(expr.args[0], context)],
            keywords=[],
        )
    raise UnsupportedSynthesisError(f"unsupported source-kernel LoopProgram expression op: {expr.op}")


def _source_kernel_getitem_to_ast(expr: InductorExpr, context: _SourceKernelPatchContext) -> ast.expr:
    if not _is_online_softmax_reduce_getitem(expr, 0) and not _is_online_softmax_reduce_getitem(expr, 1):
        raise UnsupportedSynthesisError(f"unsupported source-kernel getitem expression: {_expr_debug(expr)}")
    reduction = expr.args[0]
    index = int(expr.args[1])
    if not isinstance(reduction, InductorExpr) or reduction.op != "reduction" or len(reduction.args) != 4:
        raise UnsupportedSynthesisError(f"unsupported source-kernel getitem base: {_expr_debug(reduction)}")
    logits = _source_kernel_expr_to_ast(reduction.args[3], context)
    if index == 0:
        return ast.Call(
            func=_parse_expr("tl.max"),
            args=[logits],
            keywords=[ast.keyword(arg="axis", value=ast.Constant(value=0))],
        )
    if context.online_softmax_max_name is None:
        raise UnsupportedSynthesisError("online_softmax_reduce sum component requires prior max accumulator")
    shifted = ast.BinOp(
        left=logits,
        op=ast.Sub(),
        right=ast.Name(id=context.online_softmax_max_name, ctx=ast.Load()),
    )
    exp = ast.Call(func=_parse_expr("tl.exp"), args=[shifted], keywords=[])
    return ast.Call(
        func=_parse_expr("tl.sum"),
        args=[exp],
        keywords=[ast.keyword(arg="axis", value=ast.Constant(value=0))],
    )


def _is_online_softmax_reduce_getitem(value: object, index: int) -> bool:
    if not isinstance(value, InductorExpr) or value.op != "getitem" or len(value.args) != 2:
        return False
    if value.args[1] != index:
        return False
    base = value.args[0]
    return (
        isinstance(base, InductorExpr)
        and base.op == "reduction"
        and len(base.args) == 4
        and base.args[2] == "online_softmax_reduce"
    )


def _source_kernel_literal_expr(value: object, context: _SourceKernelPatchContext) -> ast.expr:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) == float(context.extent_value):
            return ast.Name(id=context.extent_name, ctx=ast.Load())
        key = _scalar_literal_key(value)
        if key is not None and key in context.scalar_literal_bindings:
            return ast.Name(id=context.scalar_literal_bindings[key], ctx=ast.Load())
    return _literal_expr(value)


def _source_kernel_scalar_literal_bindings(
    inputs: SynthesisInputs,
    contract: _RowVectorKernelContract,
) -> dict[tuple[str, object], str]:
    entrypoint = inputs.source_program.functions.get("run_kernmorph_source")
    kernel = inputs.source_program.kernels.get(contract.kernel_name)
    if entrypoint is None or kernel is None:
        return {}
    launch = _first_launch_call(entrypoint.node.body, contract.kernel_name)
    if launch is None:
        return {}

    env = _entrypoint_prefix_env(inputs, entrypoint, launch)
    if env is None:
        return {}

    bindings: dict[tuple[str, object], str | None] = {}
    parameter_names = _positional_arg_names(kernel.node)
    for parameter, actual_expr in zip(parameter_names, launch.args, strict=False):
        try:
            value = _eval_expr_in_env(actual_expr, env)
        except Exception:  # noqa: BLE001 - scalar binding is an optimization of generated syntax.
            continue
        key = _scalar_literal_key(value)
        if key is None:
            continue
        if key in bindings and bindings[key] != parameter:
            bindings[key] = None
        else:
            bindings[key] = parameter
    return {key: parameter for key, parameter in bindings.items() if parameter is not None}


def _entrypoint_prefix_env(
    inputs: SynthesisInputs,
    entrypoint: ast.FunctionDef | ast.AsyncFunctionDef,
    launch: ast.Call,
) -> dict[str, Any] | None:
    try:
        module = _load_module_from_file(inputs.source_program.path)
    except Exception:  # noqa: BLE001 - scalar binding should not make synthesis unavailable.
        return None
    env = dict(module.__dict__)
    for arg, value in zip(entrypoint.node.args.args, inputs.example_inputs, strict=False):
        env[arg.arg] = _clone_value(value)
    for stmt in entrypoint.node.body:
        if any(node is launch for node in ast.walk(stmt)):
            break
        try:
            module_ast = ast.Module(body=[copy.deepcopy(stmt)], type_ignores=[])
            ast.fix_missing_locations(module_ast)
            exec(compile(module_ast, filename="<kernmorph-source-prefix>", mode="exec"), env, env)
        except Exception:  # noqa: BLE001 - keep literal binding best-effort and local.
            return None
    return env


def _eval_expr_in_env(expr: ast.expr, env: dict[str, Any]) -> Any:
    module_ast = ast.Expression(body=copy.deepcopy(expr))
    ast.fix_missing_locations(module_ast)
    return eval(compile(module_ast, filename="<kernmorph-source-prefix-expr>", mode="eval"), env, env)


def _scalar_literal_key(value: object) -> tuple[str, object] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return ("int", int(value))
    if isinstance(value, float):
        return ("float", float(value))
    return None


def _assigned_call_result(
    statements: list[ast.stmt],
    call_name: str,
    expected_arg: int | None = None,
) -> str | None:
    for stmt in statements:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            continue
        value = stmt.value
        if not isinstance(value, ast.Call) or _ast_call_name(value.func) != call_name:
            continue
        if expected_arg is not None:
            first = value.args[0] if value.args else None
            if not isinstance(first, ast.Constant) or first.value != expected_arg:
                continue
        return target.id
    return None


def _row_vector_statement_blocks(
    statements: list[ast.stmt],
    row_hint: str | None = None,
) -> Iterable[tuple[list[ast.stmt], str | None]]:
    yield statements, row_hint
    for stmt in statements:
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            loop_row_hint = stmt.target.id if isinstance(stmt.target, ast.Name) and _is_tl_range_call(stmt.iter) else None
            yield from _row_vector_statement_blocks(stmt.body, loop_row_hint)
            yield from _row_vector_statement_blocks(stmt.orelse, row_hint)
        elif isinstance(stmt, (ast.While, ast.If)):
            yield from _row_vector_statement_blocks(stmt.body, row_hint)
            yield from _row_vector_statement_blocks(stmt.orelse, row_hint)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _row_vector_statement_blocks(stmt.body, row_hint)
        elif isinstance(stmt, ast.Try):
            for body in (stmt.body, stmt.orelse, stmt.finalbody, *(handler.body for handler in stmt.handlers)):
                yield from _row_vector_statement_blocks(body, row_hint)


def _is_tl_range_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _ast_call_name(node.func) in {"tl.range", "range"}


def _row_vector_mask_assignment(
    statements: list[ast.stmt],
    vector_name: str,
) -> tuple[int | None, str | None, str | None]:
    for index, stmt in enumerate(statements):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            continue
        value = stmt.value
        if not isinstance(value, ast.Compare) or len(value.ops) != 1 or len(value.comparators) != 1:
            continue
        if not isinstance(value.left, ast.Name) or value.left.id != vector_name:
            continue
        comparator = value.comparators[0]
        if not isinstance(comparator, ast.Name):
            continue
        return index, target.id, comparator.id
    return None, None, None


def _first_load_offset_with_names_in_block(
    statements: list[ast.stmt],
    required_names: set[str],
    forbidden_names: set[str] | None = None,
) -> ast.expr | None:
    forbidden = forbidden_names or set()
    env: dict[str, ast.expr] = {}
    for stmt in statements:
        for call in _calls_named(stmt, "tl.load"):
            if not call.args:
                continue
            pointer = _resolve_expr_aliases(call.args[0], env, preserve_names=required_names | forbidden)
            offset = _pointer_offset(pointer)
            if offset is None:
                continue
            names = _loaded_name_ids(offset)
            if required_names <= names and not (names & forbidden):
                return copy.deepcopy(offset)
        _update_simple_assignment_env(env, stmt)
    return None


def _first_store_with_resolved_pointer(
    statements: list[ast.stmt],
) -> tuple[ast.Call, ast.expr] | None:
    env: dict[str, ast.expr] = {}
    for stmt in statements:
        for call in _calls_named(stmt, "tl.store"):
            if not call.args:
                continue
            return call, _resolve_expr_aliases(call.args[0], env)
        _update_simple_assignment_env(env, stmt)
    return None


def _update_simple_assignment_env(env: dict[str, ast.expr], stmt: ast.stmt) -> None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return
    target = stmt.targets[0]
    if not isinstance(target, ast.Name):
        return
    env[target.id] = copy.deepcopy(stmt.value)


def _resolve_expr_aliases(
    expr: ast.expr,
    env: dict[str, ast.expr],
    preserve_names: set[str] | None = None,
) -> ast.expr:
    preserve = preserve_names or set()

    class Resolver(ast.NodeTransformer):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_Name(self, node: ast.Name):
            if (
                not isinstance(node.ctx, ast.Load)
                or node.id in preserve
                or node.id not in env
                or node.id in self.stack
            ):
                return node
            self.stack.append(node.id)
            try:
                replacement = self.visit(copy.deepcopy(env[node.id]))
            finally:
                self.stack.pop()
            return ast.copy_location(replacement, node)

    resolved = Resolver().visit(copy.deepcopy(expr))
    if not isinstance(resolved, ast.expr):
        raise UnsupportedSynthesisError("source-kernel pointer alias did not resolve to an expression")
    return resolved


def _calls_named(
    node: ast.AST,
    call_name: str,
) -> Iterable[ast.Call]:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and _ast_call_name(child.func) == call_name:
            yield child


def _keyword_value(call: ast.Call, name: str) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name and isinstance(keyword.value, ast.expr):
            return keyword.value
    return None


def _find_source_ast_node(root: ast.AST, source_node_id: SourceNodeId) -> ast.AST | None:
    for node in ast.walk(root):
        if get_source_node_id(node) == source_node_id:
            return node
    return None


def _first_launch_call(
    statements: list[ast.stmt],
    kernel_name: str,
) -> ast.Call | None:
    for stmt in statements:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and _launch_target_name(node.func) == kernel_name:
                return node
    return None


def _launch_target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript):
        return _launch_target_name(node.value)
    if isinstance(node, ast.Name):
        return node.id
    return None


def _pointer_root_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _pointer_root_name(expr.left)
    return None


def _pointer_offset(expr: ast.expr) -> ast.expr | None:
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Add):
        return None
    if isinstance(expr.left, ast.Name):
        return copy.deepcopy(expr.right)
    left_offset = _pointer_offset(expr.left)
    if left_offset is not None:
        return ast.BinOp(left=left_offset, op=ast.Add(), right=copy.deepcopy(expr.right))
    return None


def _compile_wrapper_helper_functions(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    helper_name: str,
    source_call: _SourceCallSite,
) -> tuple[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...], tuple[str, ...]]:
    spec = _reduction_kernel_spec(inputs, lowering, helper_name, source_call)
    wrapper_source = f"""
def {spec.wrapper_name}({', '.join(spec.helper_args)}):
    __batch = int({spec.source_producer.index_arg}.shape[0])
    __seq = int({spec.source_producer.index_arg}.shape[1])
    __dim = int({spec.source_producer.value_arg}.shape[1])
    __out = torch.empty((__batch, __dim), device={spec.source_producer.value_arg}.device, dtype={spec.source_producer.value_arg}.dtype)
    __block_d = min(64, triton.next_power_of_2(__dim))
    __block_r = min(128, triton.next_power_of_2(__seq))
    __grid = (__batch, triton.cdiv(__dim, __block_d))
    {spec.kernel_name}[__grid]({', '.join((*spec.helper_args, '__out'))}, reduce_extent=__seq, output_dim=__dim, BLOCK_R=__block_r, BLOCK_D=__block_d)
    return __out
"""
    wrapper = ast.parse(wrapper_source).body[0]
    if not isinstance(wrapper, ast.FunctionDef):
        raise UnsupportedSynthesisError("failed to build wrapper helper function")
    kernel = _compile_reduction_kernel_function(spec)
    return (kernel, wrapper), spec.helper_args


def _reduction_kernel_spec(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    helper_name: str,
    source_call: _SourceCallSite,
) -> _ReductionKernelSpec:
    if lowering.loop_program is None:
        raise UnsupportedSynthesisError("Triton reduction helper synthesis requires a multi-stage delta program")
    if len(lowering.subgraph.placeholders) == 0:
        raise UnsupportedSynthesisError("Triton reduction helper delta has no placeholders")
    if not lowering.placeholder_inputs:
        raise UnsupportedSynthesisError("Triton reduction helper delta has no placeholder values")
    source_shape = tuple(int(dim) for dim in lowering.placeholder_inputs[0].shape)
    if len(source_shape) != 3:
        raise UnsupportedSynthesisError(
            f"Triton reduction helper currently requires rank-3 source values, got {source_shape}"
        )

    reductions = lowering.loop_program.reduction_stages
    pointwise = lowering.loop_program.pointwise_stages
    if not reductions:
        raise UnsupportedSynthesisError("Triton reduction helper requires at least one reduction stage")
    if len(pointwise) != 1:
        raise UnsupportedSynthesisError(
            f"Triton reduction helper requires one final pointwise stage, got {len(pointwise)}"
        )
    final_stage = pointwise[0]
    if len(final_stage.var_ranges) != 2:
        raise UnsupportedSynthesisError(
            f"Triton reduction helper currently requires rank-2 output, got {final_stage.var_ranges}"
        )

    source_arg_count = _source_call_positional_tensor_arg_count(source_call)
    source_arg_names = tuple(f"__source_arg{index}" for index in range(source_arg_count))
    placeholder_names: list[str] = list(source_arg_names)
    for placeholder in lowering.subgraph.placeholders[1:]:
        arg_name = _external_tensor_arg_name(inputs, placeholder)
        if arg_name is None:
            raise UnsupportedSynthesisError(f"cannot bind wrapper helper input {placeholder!r}")
        if arg_name in placeholder_names:
            raise UnsupportedSynthesisError(f"duplicate wrapper helper input name {arg_name!r}")
        placeholder_names.append(arg_name)

    input_buffer_args: dict[str, str] = {}
    input_buffer_shapes: dict[str, tuple[int, ...]] = {}
    for input_buffer in final_stage.input_buffers:
        if input_buffer.graph_arg_index == 0:
            input_buffer_shapes[input_buffer.buffer_name] = tuple(int(dim) for dim in lowering.placeholder_inputs[0].shape)
            continue
        helper_arg_index = source_arg_count + input_buffer.graph_arg_index - 1
        if helper_arg_index >= len(placeholder_names):
            continue
        input_buffer_args[input_buffer.buffer_name] = placeholder_names[helper_arg_index]
        input_buffer_shapes[input_buffer.buffer_name] = tuple(
            int(dim) for dim in lowering.placeholder_inputs[input_buffer.graph_arg_index].shape
        )
    if not input_buffer_args:
        raise UnsupportedSynthesisError("Triton reduction helper cannot bind Inductor input buffers")
    source_buffer = _source_placeholder_buffer(final_stage)
    if source_buffer is None:
        raise UnsupportedSynthesisError("Triton reduction helper cannot identify source output buffer")
    source_producer = _source_producer_spec(inputs, lowering, source_call, source_arg_names, source_buffer)

    for stage in reductions:
        _validate_sum_reduction_stage(stage)
    return _ReductionKernelSpec(
        wrapper_name=helper_name,
        kernel_name=f"{helper_name}_kernel",
        helper_args=tuple(placeholder_names),
        source_arg_count=source_arg_count,
        input_buffer_args=input_buffer_args,
        input_buffer_shapes=input_buffer_shapes,
        source_producer=source_producer,
        reductions=reductions,
        final_stage=final_stage,
    )


def _entrypoint_arg_names_for_delta_placeholders(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
) -> tuple[str, ...]:
    if len(lowering.subgraph.placeholder_origins) != len(lowering.subgraph.placeholders):
        raise UnsupportedSynthesisError("delta placeholder origins are unavailable")
    names: list[str] = []
    for placeholder, origin in zip(
        lowering.subgraph.placeholders,
        lowering.subgraph.placeholder_origins,
        strict=True,
    ):
        arg_name = _external_tensor_arg_name(inputs, placeholder)
        if arg_name is None and origin is not None:
            arg_name = _external_tensor_arg_name(inputs, origin)
        if arg_name is None:
            raise UnsupportedSynthesisError(f"cannot bind delta placeholder input {placeholder!r}")
        names.append(arg_name)
    return tuple(names)


def _validate_sum_reduction_stage(stage: InductorLoopBody) -> None:
    value = stage.store_value
    if not isinstance(value, InductorExpr) or value.op != "reduction" or len(value.args) != 4:
        raise UnsupportedSynthesisError(f"unsupported reduction stage value: {_expr_debug(value)}")
    if value.args[2] != "sum":
        raise UnsupportedSynthesisError(f"unsupported reduction kind: {value.args[2]!r}")


def _validate_source_kernel_reduction_stage(stage: InductorLoopBody) -> None:
    value = stage.store_value
    if isinstance(value, InductorExpr) and value.op == "reduction" and len(value.args) == 4:
        if value.args[2] in {"sum", "max"}:
            return
    if _is_online_softmax_reduce_getitem(value, 0) or _is_online_softmax_reduce_getitem(value, 1):
        return
    raise UnsupportedSynthesisError(f"unsupported source-kernel reduction stage value: {_expr_debug(value)}")


def _source_call_positional_tensor_arg_count(source_call: _SourceCallSite) -> int:
    if len(source_call.call.args) < 2:
        raise UnsupportedSynthesisError("fused source call replacement needs at least two positional inputs")
    return len(source_call.call.args)


def _source_placeholder_buffer(stage: InductorLoopBody) -> str | None:
    for input_buffer in stage.input_buffers:
        if input_buffer.graph_arg_index == 0:
            return input_buffer.buffer_name
    return None


def _source_producer_spec(
    inputs: SynthesisInputs,
    lowering: DeltaLowering,
    source_call: _SourceCallSite,
    source_arg_names: tuple[str, ...],
    source_buffer: str,
) -> _SourceProducerSpec:
    source_shape = tuple(int(dim) for dim in lowering.placeholder_inputs[0].shape)
    if len(source_shape) != 3:
        raise UnsupportedSynthesisError(f"fused source producer requires rank-3 source output, got {source_shape}")
    if len(source_arg_names) < 2:
        raise UnsupportedSynthesisError("fused source producer needs value and index source args")
    value_shape = _source_call_actual_shape(inputs, source_call.call.args[0])
    index_shape = _source_call_actual_shape(inputs, source_call.call.args[1])
    if value_shape is None or index_shape is None:
        raise UnsupportedSynthesisError("cannot infer source producer input shapes")
    if len(value_shape) != 2 or len(index_shape) != 2:
        raise UnsupportedSynthesisError(
            f"fused source producer expects rank-2 value/index inputs, got {value_shape} and {index_shape}"
        )
    if index_shape != source_shape[:2] or value_shape[1] != source_shape[2]:
        raise UnsupportedSynthesisError(
            f"source call inputs {value_shape}, {index_shape} do not explain source output {source_shape}"
        )
    return _SourceProducerSpec(
        buffer_name=source_buffer,
        value_arg=source_arg_names[0],
        index_arg=source_arg_names[1],
        source_shape=(source_shape[0], source_shape[1], source_shape[2]),
    )


def _source_call_actual_shape(inputs: SynthesisInputs, expr: ast.expr) -> tuple[int, ...] | None:
    names = sorted(_loaded_name_ids(expr))
    if len(names) != 1:
        return None
    entrypoint = inputs.source_program.functions.get("run_kernmorph_source")
    if entrypoint is None:
        return None
    arg_shapes = {
        arg.arg: tuple(int(dim) for dim in value.shape)
        for arg, value in zip(entrypoint.node.args.args, inputs.example_inputs, strict=False)
        if torch.is_tensor(value)
    }
    return arg_shapes.get(names[0])


def _loaded_name_ids(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _compile_reduction_kernel_function(spec: _ReductionKernelSpec) -> ast.FunctionDef:
    args = ", ".join(
        (
            *spec.helper_args,
            "__out",
            "reduce_extent: tl.constexpr",
            "output_dim: tl.constexpr",
            "BLOCK_R: tl.constexpr",
            "BLOCK_D: tl.constexpr",
        )
    )
    lines = [
        "@triton.jit",
        f"def {spec.kernel_name}({args}):",
        "    batch_id = tl.program_id(0)",
        "    dim_block = tl.program_id(1)",
        "    offs_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)",
        "    valid_d = offs_d < output_dim",
    ]
    accumulator_names = {stage.store_buffer: f"__acc_{stage.store_buffer}" for stage in spec.reductions}
    for stage in spec.reductions:
        lines.append(f"    {accumulator_names[stage.store_buffer]} = {_reduction_accumulator_init(stage, spec.final_stage)}")
    lines.append("    for __r_start in range(0, reduce_extent, BLOCK_R):")
    lines.append("        offs_r = __r_start + tl.arange(0, BLOCK_R)")
    lines.append("        valid_r = offs_r < reduce_extent")
    for stage in spec.reductions:
        context = _triton_stage_context(spec, stage, accumulator_names)
        reduction_expr = _triton_expr_to_ast(stage.store_value, context)
        lines.append(
            f"        {accumulator_names[stage.store_buffer]} += "
            f"{ast.unparse(ast.fix_missing_locations(reduction_expr))}"
        )

    final_context = _triton_stage_context(spec, spec.final_stage, accumulator_names)
    result_expr = _triton_expr_to_ast(spec.final_stage.store_value, final_context)
    lines.append(f"    __result = {ast.unparse(ast.fix_missing_locations(result_expr))}")
    lines.append("    tl.store(__out + batch_id * output_dim + offs_d, __result, mask=valid_d)")
    module = ast.parse("\n".join(lines) + "\n")
    function = module.body[0]
    if not isinstance(function, ast.FunctionDef):
        raise UnsupportedSynthesisError("failed to build Triton reduction kernel")
    return function


def _reduction_accumulator_init(stage: InductorLoopBody, final_stage: InductorLoopBody) -> str:
    roles = _stage_symbol_roles(stage, final_stage)
    if any(role == "inner" for role in roles.values()):
        return "tl.zeros((BLOCK_D,), tl.float32)"
    return "0.0"


def _triton_stage_context(
    spec: _ReductionKernelSpec,
    stage: InductorLoopBody,
    accumulator_names: dict[str, str],
) -> _TritonStageContext:
    roles = _stage_symbol_roles(stage, spec.final_stage)
    has_inner = any(role == "inner" for role in roles.values())
    has_reduce = any(role == "reduce" for role in roles.values())
    symbols: dict[str, _StageSymbol] = {}
    for symbol, role in roles.items():
        if role == "batch":
            symbols[symbol] = _StageSymbol(ast.Name(id="batch_id", ctx=ast.Load()), None, role)
        elif role == "inner":
            expr = _parse_expr("offs_d[None, :]") if has_reduce else ast.Name(id="offs_d", ctx=ast.Load())
            mask = _parse_expr("valid_d[None, :]") if has_reduce else ast.Name(id="valid_d", ctx=ast.Load())
            symbols[symbol] = _StageSymbol(expr, mask, role)
        elif role == "reduce":
            expr = _parse_expr("offs_r[:, None]") if has_inner else ast.Name(id="offs_r", ctx=ast.Load())
            mask = _parse_expr("valid_r[:, None]") if has_inner else ast.Name(id="valid_r", ctx=ast.Load())
            symbols[symbol] = _StageSymbol(expr, mask, role)
        else:
            raise UnsupportedSynthesisError(f"unsupported Triton stage symbol role: {role}")
    return _TritonStageContext(
        stage=stage,
        symbols=symbols,
        input_buffer_args=spec.input_buffer_args,
        input_buffer_shapes=spec.input_buffer_shapes,
        source_producer=spec.source_producer,
        accumulator_names=accumulator_names,
    )


def _stage_symbol_roles(stage: InductorLoopBody, final_stage: InductorLoopBody) -> dict[str, str]:
    final_symbols = sorted(final_stage.var_ranges, key=_symbol_sort_key)
    if len(final_symbols) != 2:
        raise UnsupportedSynthesisError(f"Triton reduction helper requires two final symbols, got {final_symbols}")
    roles: dict[str, str] = {}
    store_symbols = set(_affine_terms(_index_expr_source(stage.store_index))[0])
    for symbol in sorted(stage.var_ranges, key=_symbol_sort_key):
        if symbol in store_symbols and symbol == final_symbols[0]:
            roles[symbol] = "batch"
        elif symbol in store_symbols and symbol == final_symbols[1]:
            roles[symbol] = "inner"
        elif symbol not in store_symbols:
            roles[symbol] = "reduce"
        else:
            raise UnsupportedSynthesisError(f"cannot bind stage symbol {symbol!r} in store index {stage.store_index}")
    return roles


def _triton_expr_to_ast(expr: InductorExpr | object, context: _TritonStageContext) -> ast.expr:
    if not isinstance(expr, InductorExpr):
        return _literal_expr(expr)
    if expr.op == "constant" and len(expr.args) == 1:
        return _literal_expr(expr.args[0])
    if expr.op == "index" and len(expr.args) == 1:
        symbol = str(expr.args[0])
        if symbol not in context.symbols:
            raise UnsupportedSynthesisError(f"unbound Triton index symbol: {symbol}")
        return copy.deepcopy(context.symbols[symbol].expr)
    if expr.op == "load" and len(expr.args) == 2:
        buffer = str(expr.args[0])
        if buffer in context.accumulator_names:
            return ast.Name(id=context.accumulator_names[buffer], ctx=ast.Load())
        if context.source_producer is not None and buffer == context.source_producer.buffer_name:
            return _source_producer_load_expr(expr.args[1], context)
        pointer, mask = _triton_load_pointer_and_mask(buffer, expr.args[1], context)
        keywords = [ast.keyword(arg="mask", value=mask), ast.keyword(arg="other", value=ast.Constant(value=0.0))]
        load = ast.Call(func=_parse_expr("tl.load"), args=[pointer], keywords=keywords)
        return ast.Call(func=ast.Attribute(value=load, attr="to", ctx=ast.Load()), args=[_parse_expr("tl.float32")], keywords=[])
    if expr.op == "reduction" and len(expr.args) == 4:
        if expr.args[2] != "sum":
            raise UnsupportedSynthesisError(f"unsupported Triton reduction op: {expr.args[2]!r}")
        return ast.Call(
            func=_parse_expr("tl.sum"),
            args=[_triton_expr_to_ast(expr.args[3], context)],
            keywords=[ast.keyword(arg="axis", value=ast.Constant(value=0))],
        )
    if expr.op == "to_dtype" and len(expr.args) == 2:
        return ast.Call(
            func=ast.Attribute(value=_triton_expr_to_ast(expr.args[0], context), attr="to", ctx=ast.Load()),
            args=[_delta_dtype_to_ast(expr.args[1])],
            keywords=[],
        )
    if expr.op in {"add", "sub", "mul", "truediv"} and len(expr.args) == 2:
        return ast.BinOp(
            left=_triton_expr_to_ast(expr.args[0], context),
            op=_binary_operator(expr.op),
            right=_triton_expr_to_ast(expr.args[1], context),
        )
    if expr.op in {"maximum", "minimum"} and len(expr.args) == 2:
        return ast.Call(
            func=_parse_expr("tl.maximum" if expr.op == "maximum" else "tl.minimum"),
            args=[_triton_expr_to_ast(expr.args[0], context), _triton_expr_to_ast(expr.args[1], context)],
            keywords=[],
        )
    if expr.op in {"rsqrt", "sqrt", "exp", "erf"} and len(expr.args) == 1:
        return ast.Call(
            func=_parse_expr(f"tl.{expr.op}"),
            args=[_triton_expr_to_ast(expr.args[0], context)],
            keywords=[],
        )
    raise UnsupportedSynthesisError(f"unsupported Triton reduction expression op: {expr.op}")


def _source_producer_load_expr(
    index: InductorExpr | object,
    context: _TritonStageContext,
) -> ast.expr:
    axis_bindings = _axis_bindings_for_linear_index(
        _index_expr_source(index),
        context.source_producer.source_shape,
        context.stage.var_ranges,
    )
    roles = [context.symbols[binding.symbol].role for binding in axis_bindings]
    if roles != ["batch", "reduce", "inner"]:
        raise UnsupportedSynthesisError(f"unsupported source producer axis roles: {roles}")
    if any(binding.offset != 0 for binding in axis_bindings):
        raise UnsupportedSynthesisError("source producer offset loads are not supported yet")
    token_ptr = ast.BinOp(
        left=ast.Name(id=context.source_producer.index_arg, ctx=ast.Load()),
        op=ast.Add(),
        right=_parse_expr("batch_id * reduce_extent + offs_r[:, None]"),
    )
    token = ast.Call(
        func=_parse_expr("tl.load"),
        args=[token_ptr],
        keywords=[
            ast.keyword(arg="mask", value=_parse_expr("valid_r[:, None]")),
            ast.keyword(arg="other", value=ast.Constant(value=0)),
        ],
    )
    value_ptr = ast.BinOp(
        left=ast.Name(id=context.source_producer.value_arg, ctx=ast.Load()),
        op=ast.Add(),
        right=ast.BinOp(
            left=ast.BinOp(left=token, op=ast.Mult(), right=ast.Name(id="output_dim", ctx=ast.Load())),
            op=ast.Add(),
            right=_parse_expr("offs_d[None, :]"),
        ),
    )
    value = ast.Call(
        func=_parse_expr("tl.load"),
        args=[value_ptr],
        keywords=[
            ast.keyword(arg="mask", value=_parse_expr("valid_r[:, None] & valid_d[None, :]")),
            ast.keyword(arg="other", value=ast.Constant(value=0.0)),
        ],
    )
    return ast.Call(func=ast.Attribute(value=value, attr="to", ctx=ast.Load()), args=[_parse_expr("tl.float32")], keywords=[])


def _triton_load_pointer_and_mask(
    buffer: str,
    index: InductorExpr | object,
    context: _TritonStageContext,
) -> tuple[ast.expr, ast.expr]:
    arg_name = context.input_buffer_args.get(buffer)
    shape = context.input_buffer_shapes.get(buffer)
    if arg_name is None or shape is None:
        raise UnsupportedSynthesisError(f"cannot bind Triton load buffer {buffer!r}")
    axis_bindings = _axis_bindings_for_linear_index(_index_expr_source(index), shape, context.stage.var_ranges)
    axis_roles = [context.symbols[binding.symbol].role for binding in axis_bindings]
    offset = _dynamic_tensor_offset(arg_name, axis_bindings, axis_roles, context)
    mask = _combined_axis_mask(axis_bindings, context)
    return offset, mask


def _axis_symbols_for_linear_index(index_source: str, shape: tuple[int, ...]) -> list[str]:
    return [binding.symbol for binding in _axis_bindings_for_linear_index(index_source, shape)]


def _axis_bindings_for_linear_index(
    index_source: str,
    shape: tuple[int, ...],
    var_ranges: dict[str, str] | None = None,
) -> list[_TensorAxisBinding]:
    coeffs, constant = _affine_terms(index_source)
    strides = _row_major_strides(shape)
    axis_bindings: list[_TensorAxisBinding | None] = [None] * len(shape)
    for symbol, coeff in coeffs.items():
        matches = [axis for axis, stride in enumerate(strides) if stride == coeff]
        if len(matches) != 1:
            raise UnsupportedSynthesisError(
                f"cannot map index coefficient {coeff} for {symbol!r} onto shape {shape}"
            )
        axis = matches[0]
        if axis_bindings[axis] is not None:
            raise UnsupportedSynthesisError(f"multiple symbols map to tensor axis {axis} in {index_source!r}")
        axis_bindings[axis] = _TensorAxisBinding(symbol=symbol)
    if any(binding is None for binding in axis_bindings):
        raise UnsupportedSynthesisError(f"index {index_source!r} does not cover shape {shape}")
    if constant:
        offsets = _row_major_constant_axis_offsets(constant, shape, strides, index_source)
        axis_bindings = [
            _TensorAxisBinding(symbol=binding.symbol, offset=offset)
            if binding is not None
            else None
            for binding, offset in zip(axis_bindings, offsets, strict=True)
        ]
        _validate_axis_offsets_do_not_carry(axis_bindings, shape, var_ranges, index_source)
    return [binding for binding in axis_bindings if binding is not None]


def _row_major_constant_axis_offsets(
    constant: int,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    index_source: str,
) -> tuple[int, ...]:
    sign = -1 if constant < 0 else 1
    remaining = abs(constant)
    offsets: list[int] = []
    for dim, stride in zip(shape, strides, strict=True):
        offset = remaining // stride
        remaining %= stride
        if offset >= dim:
            raise UnsupportedSynthesisError(f"affine index constant exceeds shape {shape}: {index_source!r}")
        offsets.append(sign * offset)
    return tuple(offsets)


def _validate_axis_offsets_do_not_carry(
    axis_bindings: list[_TensorAxisBinding | None],
    shape: tuple[int, ...],
    var_ranges: dict[str, str] | None,
    index_source: str,
) -> None:
    if var_ranges is None:
        raise UnsupportedSynthesisError(f"cannot prove affine index constant is axis-local: {index_source!r}")
    negative_axes = [
        axis
        for axis, binding in enumerate(axis_bindings)
        if binding is not None and binding.offset < 0
    ]
    if len(negative_axes) > 1:
        raise UnsupportedSynthesisError(f"affine index constant may carry across tensor axes: {index_source!r}")
    for axis, binding in enumerate(axis_bindings):
        if binding is None or binding.offset == 0:
            continue
        extent = _static_int(var_ranges.get(binding.symbol))
        if extent is None:
            raise UnsupportedSynthesisError(f"cannot prove affine index constant is axis-local: {index_source!r}")
        if binding.offset > 0 and extent + binding.offset > shape[axis]:
            raise UnsupportedSynthesisError(f"affine index constant may carry across tensor axes: {index_source!r}")
        if binding.offset < 0 and abs(binding.offset) >= shape[axis]:
            raise UnsupportedSynthesisError(f"affine index constant may carry across tensor axes: {index_source!r}")
        if binding.offset < 0 and extent + binding.offset > shape[axis]:
            raise UnsupportedSynthesisError(f"affine index constant may carry across tensor axes: {index_source!r}")


def _static_int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _dynamic_tensor_offset(
    arg_name: str,
    axis_bindings: list[_TensorAxisBinding],
    axis_roles: list[str],
    context: _TritonStageContext,
) -> ast.expr:
    terms: list[ast.expr] = []
    for axis, binding in enumerate(axis_bindings):
        coord = _axis_coordinate_expr(binding, context)
        stride = _dynamic_stride_expr(axis_roles[axis + 1 :])
        if stride is not None:
            coord = ast.BinOp(left=coord, op=ast.Mult(), right=stride)
        terms.append(coord)
    if not terms:
        return ast.Name(id=arg_name, ctx=ast.Load())
    offset = terms[0]
    for term in terms[1:]:
        offset = ast.BinOp(left=offset, op=ast.Add(), right=term)
    return ast.BinOp(left=ast.Name(id=arg_name, ctx=ast.Load()), op=ast.Add(), right=offset)


def _axis_coordinate_expr(binding: _TensorAxisBinding, context: _TritonStageContext) -> ast.expr:
    coord = copy.deepcopy(context.symbols[binding.symbol].expr)
    if binding.offset > 0:
        coord = ast.BinOp(left=coord, op=ast.Add(), right=ast.Constant(value=binding.offset))
    elif binding.offset < 0:
        coord = ast.BinOp(left=coord, op=ast.Sub(), right=ast.Constant(value=abs(binding.offset)))
    return coord


def _dynamic_stride_expr(trailing_roles: list[str]) -> ast.expr | None:
    factors = [_size_expr_for_role(role) for role in trailing_roles]
    if not factors:
        return None
    result = factors[0]
    for factor in factors[1:]:
        result = ast.BinOp(left=result, op=ast.Mult(), right=factor)
    return result


def _size_expr_for_role(role: str) -> ast.expr:
    if role == "batch":
        raise UnsupportedSynthesisError("batch-sized trailing strides are not supported in Triton reduction helper")
    if role == "reduce":
        return ast.Name(id="reduce_extent", ctx=ast.Load())
    if role == "inner":
        return ast.Name(id="output_dim", ctx=ast.Load())
    raise UnsupportedSynthesisError(f"unsupported tensor axis role: {role}")


def _combined_axis_mask(axis_bindings: list[_TensorAxisBinding], context: _TritonStageContext) -> ast.expr:
    masks = [_axis_mask_expr(binding, context) for binding in axis_bindings]
    masks = [mask for mask in masks if mask is not None]
    if not masks:
        return ast.Constant(value=True)
    mask = copy.deepcopy(masks[0])
    for item in masks[1:]:
        mask = ast.BinOp(left=mask, op=ast.BitAnd(), right=copy.deepcopy(item))
    return mask


def _axis_mask_expr(binding: _TensorAxisBinding, context: _TritonStageContext) -> ast.expr | None:
    stage_symbol = context.symbols[binding.symbol]
    masks: list[ast.expr] = []
    if stage_symbol.mask is not None:
        masks.append(copy.deepcopy(stage_symbol.mask))
    if binding.offset < 0:
        masks.append(
            ast.Compare(
                left=_axis_coordinate_expr(binding, context),
                ops=[ast.GtE()],
                comparators=[ast.Constant(value=0)],
            )
        )
    if not masks:
        return None
    result = masks[0]
    for mask in masks[1:]:
        result = ast.BinOp(left=result, op=ast.BitAnd(), right=mask)
    return result


def _row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    return tuple(reversed(strides))


def _index_expr_source(index: InductorExpr | object) -> str:
    if isinstance(index, InductorExpr) and index.op == "index" and len(index.args) == 1:
        return str(index.args[0])
    if isinstance(index, str):
        return index
    if isinstance(index, int):
        return str(index)
    raise UnsupportedSynthesisError(f"unsupported Inductor index expression: {_expr_debug(index)}")


def _affine_terms(source: str) -> tuple[dict[str, int], int]:
    try:
        parsed = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise UnsupportedSynthesisError(f"unsupported affine index syntax: {source!r}") from exc
    return _affine_terms_from_ast(parsed)


def _affine_terms_from_ast(node: ast.AST) -> tuple[dict[str, int], int]:
    if isinstance(node, ast.Name):
        return {node.id: 1}, 0
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return {}, int(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, left_const = _affine_terms_from_ast(node.left)
        right, right_const = _affine_terms_from_ast(node.right)
        sign = -1 if isinstance(node.op, ast.Sub) else 1
        result = dict(left)
        for symbol, coeff in right.items():
            result[symbol] = result.get(symbol, 0) + sign * coeff
        return result, left_const + sign * right_const
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and isinstance(node.right, ast.Name):
            return {node.right.id: int(node.left.value)}, 0
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and isinstance(node.left, ast.Name):
            return {node.left.id: int(node.right.value)}, 0
    raise UnsupportedSynthesisError(f"unsupported affine index node: {ast.dump(node)}")


def _symbol_sort_key(symbol: str) -> tuple[str, int | str]:
    prefix = "".join(char for char in symbol if not char.isdigit())
    suffix = symbol[len(prefix):]
    return prefix, int(suffix) if suffix.isdigit() else suffix


def _expr_debug(value: object) -> str:
    if isinstance(value, InductorExpr):
        return repr(value.to_dict())
    return repr(value)


def _entrypoint_return_call_site(inputs: SynthesisInputs) -> _SourceCallSite | None:
    entrypoint = inputs.source_program.functions.get("run_kernmorph_source")
    if entrypoint is None:
        return None
    for stmt in _statements_in_execution_order(entrypoint.node.body):
        if not isinstance(stmt, ast.Return) or not isinstance(stmt.value, ast.Call):
            continue
        node_id = get_source_node_id(stmt)
        expr_id = get_source_expr_id(stmt.value) or get_source_node_id(stmt.value)
        if node_id is None or expr_id is None:
            continue
        call = copy.deepcopy(stmt.value)
        return _SourceCallSite(
            slot=SourceValueSlot(
                producer_node_id=node_id,
                slot_node_id=expr_id,
                value_name=ast.unparse(ast.fix_missing_locations(copy.deepcopy(stmt.value))),
                value_expr=call,
            ),
            call=call,
        )
    return None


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
    _require_single_access_per_buffer(computation)
    return [
        *(_load_placeholder(buffer) for buffer in sorted(_collect_load_buffers(computation.value))),
        *(_index_placeholder(symbol) for symbol in sorted(_collect_index_symbols(computation.value))),
        *(_scalar_placeholder(symbol) for symbol in sorted(_collect_scalar_symbols(computation.value))),
    ]


def _source_slot_candidates(
    inputs: SynthesisInputs,
    source_values: SourceValueGraph,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    config: SynthesisConfig | None = None,
) -> Iterable[SourceValueSlot]:
    config = config or SynthesisConfig()
    seen: set[tuple[SourceNodeId, SourceNodeId | None, SourceNodeId | None, str, str]] = set()

    def collect_slots(source_node_id: SourceNodeId) -> list[SourceValueSlot]:
        result: list[SourceValueSlot] = []
        for slot in source_values.value_slots_for_source_node(source_node_id):
            if config.ablation == "insertion_only" and slot.placement != "after_producer":
                continue
            key = (
                slot.producer_node_id,
                slot.consumer_node_id,
                slot.slot_node_id,
                slot.value_name,
                slot.placement,
            )
            if key in seen:
                continue
            if config.ablation != "no_shape_rank_filter" and not _source_slot_is_compatible(inputs, slot, computation, lowering):
                continue
            seen.add(key)
            result.append(slot)
        return result

    if config.ablation != "no_correspondence_priority":
        correspondence_node = _source_node_from_correspondence(inputs, lowering)
        if correspondence_node is not None:
            yield from collect_slots(correspondence_node)

    runtime_slots: list[SourceValueSlot] = []
    for snapshot in inputs.source_runtime.capture.snapshots:
        if snapshot.source_node_id is None:
            continue
        runtime_slots.extend(collect_slots(snapshot.source_node_id))
    yield from sorted(runtime_slots, key=lambda slot: _source_slot_priority(inputs.source_program, slot))


def _source_slot_priority(source_program: SourceProgram, slot: SourceValueSlot) -> tuple[int, int, int, str]:
    source_info = source_program.source_map.get(slot.producer_node_id)
    line = source_info.span.line if source_info is not None and source_info.span.line is not None else -1
    is_assignment = source_info is not None and source_info.kind == "assignment"
    is_after_producer = slot.placement == "after_producer"
    return (
        0 if is_assignment else 1,
        0 if is_after_producer else 1,
        line,
        slot.value_name,
    )


def _source_node_from_correspondence(inputs: SynthesisInputs, lowering: DeltaLowering) -> SourceNodeId | None:
    match = next(
        (candidate for candidate in inputs.correspondence.matches if candidate.fx_node_id == lowering.region.source_anchor),
        None,
    )
    if match is None:
        return None
    source_info = inputs.source_program.source_map.get(match.source_node_id)
    if source_info is not None and source_info.kind != "assignment":
        return None
    return match.source_node_id


def _source_slot_is_compatible(
    inputs: SynthesisInputs,
    slot: SourceValueSlot,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> bool:
    snapshot = _snapshot_for_source_node(inputs.source_runtime.capture.snapshots, slot.producer_node_id)
    if snapshot is None:
        return True
    return _slot_rank_is_compatible(snapshot, computation, lowering) and _slot_shape_is_compatible(
        snapshot,
        computation,
        lowering,
    )


def _load_bindings_for_slot(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    slot: SourceValueSlot,
    index_bindings: dict[str, ast.expr],
    config: SynthesisConfig | None = None,
) -> tuple[dict[str, ast.expr], tuple[KernelArgument, ...]]:
    config = config or SynthesisConfig()
    load_buffers = sorted(_collect_load_buffers(computation.value))
    if not load_buffers:
        return {}, ()
    buffer_origins = _input_buffer_origins(lowering)
    if not buffer_origins:
        if len(load_buffers) > 1:
            raise UnsupportedSynthesisError(f"multiple delta input buffers are not bound yet: {load_buffers}")
        _require_identity_anchor_access(computation, load_buffers[0])
        return {_load_placeholder(load_buffers[0]): _slot_value_expr(slot)}, ()

    bindings: dict[str, ast.expr] = {}
    kernel_arguments: list[KernelArgument] = []
    visiting: set[str] = set()
    kernel_name = _source_function_name_for_node(inputs.source_program, slot.consumer_node_id)
    if kernel_name is None:
        kernel_name = _source_function_name_for_node(inputs.source_program, slot.producer_node_id)

    def bind_buffer(buffer: str) -> None:
        placeholder = _load_placeholder(buffer)
        if placeholder in bindings:
            return
        if buffer in visiting:
            raise UnsupportedSynthesisError(f"cyclic delta load dependency through buffer {buffer!r}")
        visiting.add(buffer)
        origin = buffer_origins.get(buffer)
        if origin is None:
            raise UnsupportedSynthesisError(f"no delta input origin for load buffer {buffer!r}")
        if origin == lowering.region.target_anchor:
            _require_identity_anchor_access(computation, buffer)
            bindings[placeholder] = _slot_value_expr(slot)
            visiting.remove(buffer)
            return
        if config.ablation == "no_external_dependency_binding":
            raise UnsupportedSynthesisError(f"external tensor binding disabled for delta input {origin!r}")
        arg_name = _external_tensor_arg_name(inputs, origin)
        if arg_name is None:
            raise UnsupportedSynthesisError(f"cannot bind external delta input {origin!r}")
        input_shape = _input_buffer_shape(lowering, buffer)
        if kernel_name is None:
            raise UnsupportedSynthesisError(f"cannot add kernel argument for external delta input {origin!r}")
        kernel_arguments.append(
            KernelArgument(
                kernel_name=kernel_name,
                arg_name=arg_name,
                source_expr=ast.Name(id=arg_name, ctx=ast.Load()),
            )
        )
        kernel_arguments.extend(_external_tensor_shape_kernel_arguments(kernel_name, arg_name, input_shape))
        for index in _load_index_exprs_for_buffer(computation.value, buffer):
            for dependency in sorted(_collect_load_buffers(index)):
                if dependency != buffer:
                    bind_buffer(dependency)
        bindings[placeholder] = _external_tensor_load_expr(
            computation.value,
            buffer,
            arg_name,
            {**index_bindings, **bindings},
            input_shape,
            source_axis_masks=_source_slot_consumer_masks(inputs, slot),
        )
        visiting.remove(buffer)

    for buffer in load_buffers:
        bind_buffer(buffer)
    if len(bindings) != len(load_buffers):
        raise UnsupportedSynthesisError(f"multiple delta input buffers are not bound yet: {load_buffers}")
    return bindings, _merge_kernel_arguments(kernel_arguments)


def _source_slot_consumer_masks(inputs: SynthesisInputs, slot: SourceValueSlot) -> tuple[ast.expr, ...]:
    if slot.consumer_node_id is None:
        return ()
    source_info = inputs.source_program.source_map.get(slot.consumer_node_id)
    if source_info is None:
        return ()
    function = inputs.source_program.functions.get(source_info.function_name)
    if function is None:
        return ()
    consumer = _find_source_ast_node(function.node, slot.consumer_node_id)
    if consumer is None:
        return ()
    env = _assignment_env_before_source_node(function.node.body, slot.consumer_node_id)
    masks: list[ast.expr] = []
    for call in _calls_named(consumer, "tl.store"):
        mask = _keyword_value(call, "mask")
        if mask is not None:
            masks.append(_resolve_expr_aliases(mask, env))
    return tuple(masks)


def _assignment_env_before_source_node(statements: list[ast.stmt], source_node_id: SourceNodeId) -> dict[str, ast.expr]:
    env: dict[str, ast.expr] = {}
    for stmt in _statements_in_execution_order(statements):
        if get_source_node_id(stmt) == source_node_id:
            break
        if any(get_source_node_id(node) == source_node_id for node in ast.walk(stmt)):
            break
        _update_simple_assignment_env(env, stmt)
    return env


def _input_buffer_origins(lowering: DeltaLowering) -> dict[str, str]:
    if lowering.loop_body is None:
        return {}
    return _input_buffer_origins_for_buffers(lowering, lowering.loop_body.input_buffers)


def _input_buffer_origins_for_buffers(
    lowering: DeltaLowering,
    input_buffers: tuple[InductorInputBuffer, ...],
    prefer_placeholder_origins: bool = False,
) -> dict[str, str]:
    origins: dict[str, str] = {}
    for input_buffer in input_buffers:
        placeholder_index = _input_buffer_placeholder_index(lowering, input_buffer)
        if placeholder_index is None:
            continue
        origin = None
        if prefer_placeholder_origins and placeholder_index < len(lowering.subgraph.placeholder_origins):
            origin = lowering.subgraph.placeholder_origins[placeholder_index]
        origins[input_buffer.buffer_name] = origin or lowering.subgraph.placeholders[placeholder_index]
    return origins


def _input_buffer_placeholder_index(
    lowering: DeltaLowering,
    input_buffer: InductorInputBuffer,
) -> int | None:
    if input_buffer.graph_arg_index < len(lowering.placeholder_inputs):
        tensor = lowering.placeholder_inputs[input_buffer.graph_arg_index]
        if _input_buffer_matches_tensor(input_buffer, tensor):
            return input_buffer.graph_arg_index
        if not input_buffer.shape and input_buffer.dtype is None:
            return input_buffer.graph_arg_index

    if (
        input_buffer.graph_arg_index < len(lowering.subgraph.placeholders)
        and not input_buffer.shape
        and input_buffer.dtype is None
    ):
        return input_buffer.graph_arg_index

    if not input_buffer.shape and input_buffer.dtype is None:
        return None
    candidates = [
        index
        for index, tensor in enumerate(lowering.placeholder_inputs)
        if _input_buffer_matches_tensor(input_buffer, tensor)
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _input_buffer_shape(lowering: DeltaLowering, buffer_name: str) -> tuple[int, ...]:
    if lowering.loop_body is not None:
        input_buffers = lowering.loop_body.input_buffers
    elif lowering.loop_program is not None:
        input_buffers = tuple(
            input_buffer
            for stage in lowering.loop_program.stages
            for input_buffer in stage.input_buffers
        )
    else:
        input_buffers = ()
    return _input_buffer_shape_from_buffers(lowering, input_buffers, buffer_name)


def _input_buffer_dtype(lowering: DeltaLowering, buffer_name: str) -> str | None:
    if lowering.loop_body is not None:
        input_buffers = lowering.loop_body.input_buffers
    elif lowering.loop_program is not None:
        input_buffers = tuple(
            input_buffer
            for stage in lowering.loop_program.stages
            for input_buffer in stage.input_buffers
        )
    else:
        input_buffers = ()
    for input_buffer in input_buffers:
        if input_buffer.buffer_name == buffer_name:
            return input_buffer.dtype
    return None


def _dtype_is_compatible(source_dtype: str, buffer_dtype: str) -> bool:
    return _normalized_dtype(source_dtype) == _normalized_dtype(buffer_dtype)


def _normalized_dtype(dtype: str) -> str:
    value = dtype.lower()
    value = value.removeprefix("torch.")
    mapping = {
        "float16": "fp16",
        "tl.float16": "fp16",
        "fp16": "fp16",
        "bfloat16": "bf16",
        "tl.bfloat16": "bf16",
        "bf16": "bf16",
        "float32": "fp32",
        "tl.float32": "fp32",
        "fp32": "fp32",
    }
    return mapping.get(value, value)


def _input_buffer_shape_from_buffers(
    lowering: DeltaLowering,
    input_buffers: tuple[InductorInputBuffer, ...],
    buffer_name: str,
) -> tuple[int, ...]:
    matches = [input_buffer for input_buffer in input_buffers if input_buffer.buffer_name == buffer_name]
    if not matches:
        raise UnsupportedSynthesisError(f"cannot find Inductor input buffer {buffer_name!r}")
    placeholder_index = _input_buffer_placeholder_index(lowering, matches[0])
    if placeholder_index is None or placeholder_index >= len(lowering.placeholder_inputs):
        if matches[0].shape:
            try:
                return tuple(int(dim) for dim in matches[0].shape)
            except ValueError as exc:
                raise UnsupportedSynthesisError(
                    f"cannot infer concrete shape for Inductor input buffer {buffer_name!r}: {matches[0].shape}"
                ) from exc
        return ()
    return tuple(int(dim) for dim in lowering.placeholder_inputs[placeholder_index].shape)


def _input_buffer_matches_tensor(input_buffer: InductorInputBuffer, tensor: torch.Tensor) -> bool:
    if input_buffer.shape and tuple(input_buffer.shape) != tuple(str(dim) for dim in tensor.shape):
        return False
    if input_buffer.dtype is not None and input_buffer.dtype != str(tensor.dtype):
        return False
    return True


def _external_load_buffers(computation: DeltaComputation, lowering: DeltaLowering) -> set[str]:
    origins = _input_buffer_origins(lowering)
    return {
        buffer
        for buffer in _collect_load_buffers(computation.value)
        if origins.get(buffer) is not None and origins[buffer] != lowering.region.target_anchor
    }


def _external_kernel_arguments(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    lowering: DeltaLowering,
    kernel_name: str,
) -> tuple[KernelArgument, ...]:
    if lowering.loop_body is None:
        return ()
    external_buffers = _external_load_buffers(computation, lowering)
    if not external_buffers:
        return ()
    origins = _input_buffer_origins(lowering)
    arguments: list[KernelArgument] = []
    seen: set[str] = set()
    for input_buffer in sorted(lowering.loop_body.input_buffers, key=lambda item: item.graph_arg_index):
        if input_buffer.buffer_name not in external_buffers:
            continue
        origin = origins.get(input_buffer.buffer_name)
        if origin is None:
            continue
        arg_name = _external_tensor_arg_name(inputs, origin)
        if arg_name is None or arg_name in seen:
            continue
        seen.add(arg_name)
        arguments.append(
            KernelArgument(
                kernel_name=kernel_name,
                arg_name=arg_name,
                source_expr=ast.Name(id=arg_name, ctx=ast.Load()),
            )
        )
    return tuple(arguments)


def _external_tensor_arg_name(inputs: SynthesisInputs, placeholder_name: str) -> str | None:
    entrypoint = inputs.source_program.functions.get("run_kernmorph_source")
    if entrypoint is None:
        return None
    tensor_arg_names = [
        arg.arg
        for arg, value in zip(entrypoint.node.args.args, inputs.example_inputs, strict=False)
        if torch.is_tensor(value)
    ]
    if placeholder_name in tensor_arg_names:
        return placeholder_name
    tensor_arg_index = _tensor_args_placeholder_index(placeholder_name)
    if tensor_arg_index is None:
        return None
    if tensor_arg_index >= len(tensor_arg_names):
        return None
    return tensor_arg_names[tensor_arg_index]


def _tensor_args_placeholder_index(name: str) -> int | None:
    prefix = "tensor_args_"
    if not name.startswith(prefix):
        return None
    suffix = name[len(prefix):]
    return int(suffix) if suffix.isdigit() else None


def _external_tensor_load_expr(
    expr: DeltaExpr | object,
    buffer: str,
    arg_name: str,
    index_bindings: dict[str, ast.expr],
    input_shape: tuple[int, ...] = (),
    bind_shape_arguments: bool = True,
    source_axis_masks: tuple[ast.expr, ...] = (),
) -> ast.expr:
    indexes = _load_index_exprs_for_buffer(expr, buffer)
    if not indexes:
        raise UnsupportedSynthesisError(f"external delta input {buffer!r} is never loaded")
    index_exprs: list[ast.expr] = []
    seen: set[str] = set()
    for index in indexes:
        index_expr = _delta_expr_to_ast(index, index_bindings)
        key = ast.dump(index_expr, include_attributes=False)
        if key in seen:
            continue
        seen.add(key)
        if bind_shape_arguments:
            index_expr = _replace_tensor_stride_constants(index_expr, arg_name, input_shape)
        index_exprs.append(index_expr)
    if len(index_exprs) != 1:
        raise UnsupportedSynthesisError(f"external delta input {buffer!r} uses multiple load indexes")
    mask = _external_tensor_load_mask(index_exprs[0], source_axis_masks)
    keywords: list[ast.keyword] = []
    if mask is not None:
        keywords.extend(
            [
                ast.keyword(arg="mask", value=mask),
                ast.keyword(arg="other", value=ast.Constant(value=0.0)),
            ]
        )
    return ast.Call(
        func=_parse_expr("tl.load"),
        args=[
            ast.BinOp(
                left=ast.Name(id=arg_name, ctx=ast.Load()),
                op=ast.Add(),
                right=index_exprs[0],
            )
        ],
        keywords=keywords,
    )


def _external_tensor_load_mask(index_expr: ast.expr, source_axis_masks: tuple[ast.expr, ...]) -> ast.expr | None:
    if not source_axis_masks:
        return None
    used_names = _mask_relevance_names(index_expr)
    selected: list[ast.expr] = []
    seen: set[str] = set()
    for mask in source_axis_masks:
        for conjunct in _split_bitand_conjuncts(mask):
            mask_names = _mask_relevance_names(conjunct)
            if not mask_names or not (mask_names & used_names):
                continue
            key = ast.dump(conjunct, include_attributes=False)
            if key in seen:
                continue
            seen.add(key)
            selected.append(copy.deepcopy(conjunct))
    if not selected:
        return None
    result = selected[0]
    for mask in selected[1:]:
        result = ast.BinOp(left=result, op=ast.BitAnd(), right=mask)
    return result


def _split_bitand_conjuncts(expr: ast.expr) -> tuple[ast.expr, ...]:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitAnd):
        return (*_split_bitand_conjuncts(expr.left), *_split_bitand_conjuncts(expr.right))
    return (expr,)


def _mask_relevance_names(expr: ast.expr) -> set[str]:
    names = set()
    for name in _used_names(expr):
        if name == "tl" or name.isupper():
            continue
        names.add(name)
    return names


def _external_tensor_shape_kernel_arguments(
    kernel_name: str,
    arg_name: str,
    input_shape: tuple[int, ...],
) -> tuple[KernelArgument, ...]:
    return tuple(
        KernelArgument(
            kernel_name=kernel_name,
            arg_name=_external_tensor_dim_arg_name(arg_name, dim),
            source_expr=ast.Call(
                func=ast.Name(id="int", ctx=ast.Load()),
                args=[
                    ast.Subscript(
                        value=ast.Attribute(
                            value=ast.Name(id=arg_name, ctx=ast.Load()),
                            attr="shape",
                            ctx=ast.Load(),
                        ),
                        slice=ast.Constant(value=dim),
                        ctx=ast.Load(),
                    )
                ],
                keywords=[],
            ),
        )
        for dim in _dynamic_stride_shape_dims(input_shape)
    )


def _dynamic_stride_shape_dims(input_shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(input_shape) <= 1:
        return ()
    return tuple(range(1, len(input_shape)))


def _replace_tensor_stride_constants(
    expr: ast.expr,
    arg_name: str,
    input_shape: tuple[int, ...],
) -> ast.expr:
    if len(input_shape) <= 1:
        return expr

    stride_replacements = _row_major_stride_replacements(arg_name, input_shape)
    if not stride_replacements:
        return expr

    class Rewriter(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant):
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                replacement = stride_replacements.get(int(node.value))
                if replacement is not None:
                    return copy.deepcopy(replacement)
            return node

    rewritten = Rewriter().visit(copy.deepcopy(expr))
    if not isinstance(rewritten, ast.expr):
        raise UnsupportedSynthesisError("tensor stride rewrite did not produce an expression")
    return rewritten


def _row_major_stride_replacements(
    arg_name: str,
    input_shape: tuple[int, ...],
) -> dict[int, ast.expr]:
    replacements: dict[int, ast.expr] = {}
    strides = _row_major_strides(input_shape)
    for axis, stride in enumerate(strides[:-1]):
        if stride == 1:
            continue
        trailing_dims = tuple(range(axis + 1, len(input_shape)))
        if not trailing_dims:
            continue
        expr = _external_tensor_stride_expr(arg_name, trailing_dims)
        if stride in replacements:
            replacements.pop(stride, None)
            continue
        replacements[stride] = expr
    return replacements


def _external_tensor_stride_expr(arg_name: str, dims: tuple[int, ...]) -> ast.expr:
    factors = [ast.Name(id=_external_tensor_dim_arg_name(arg_name, dim), ctx=ast.Load()) for dim in dims]
    result = factors[0]
    for factor in factors[1:]:
        result = ast.BinOp(left=result, op=ast.Mult(), right=factor)
    return result


def _external_tensor_dim_arg_name(arg_name: str, dim: int) -> str:
    return f"__km_shape_{_identifier_suffix(arg_name)}_dim_{dim}"


def _load_index_exprs_for_buffer(expr: DeltaExpr | object, buffer: str) -> tuple[DeltaExpr | object, ...]:
    indexes: list[DeltaExpr | object] = []

    def visit(value: DeltaExpr | object) -> None:
        if not isinstance(value, DeltaExpr):
            return
        if value.op == "load" and len(value.args) == 2:
            if str(value.args[0]) == buffer:
                indexes.append(value.args[1])
            visit(value.args[1])
            return
        for arg in value.args:
            visit(arg)

    visit(expr)
    return tuple(indexes)


def _slot_value_expr(slot: SourceValueSlot) -> ast.expr:
    if slot.value_expr is not None:
        return copy.deepcopy(slot.value_expr)
    return ast.Name(id=slot.value_name, ctx=ast.Load())


def _constant_slot_value(slot: SourceValueSlot) -> int | None:
    if slot.slot_node_id is not None and "/call:" in slot.slot_node_id:
        return None
    expr = slot.value_expr
    if not isinstance(expr, ast.Constant):
        return None
    value = expr.value
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _constant_replacement_targets(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
) -> tuple[_ConstantReplacementTarget, ...]:
    targets: dict[str, _ConstantReplacementTarget] = {}

    def visit(value: DeltaExpr | object) -> None:
        if isinstance(value, DeltaExpr):
            if value.op == "scalar" and len(value.args) == 1:
                symbol = value.args[0]
                if isinstance(symbol, str):
                    binding = inputs.scalar_env.binding(symbol)
                    if binding is not None:
                        add_binding_target(binding)
            for arg in value.args:
                visit(arg)
            return
        if isinstance(value, bool) or not isinstance(value, int) or value == 0:
            return
        binding = inputs.scalar_env.resolve_constant(value)
        if binding is not None:
            add_binding_target(binding)

    def add_binding_target(binding) -> None:
        if isinstance(binding.value, bool) or not isinstance(binding.value, int) or binding.value == 0:
            return
        targets.setdefault(
            binding.name,
            _ConstantReplacementTarget(
                value=binding.value,
                expr=ast.Name(id=binding.name, ctx=ast.Load()),
                label=binding.name,
                scalar_symbol=binding.name,
            ),
        )

    visit(computation.store_index)
    visit(computation.value)
    return tuple(sorted(targets.values(), key=lambda item: (abs(item.value), item.value, item.label)))


def _slot_rank_is_compatible(
    snapshot: ValueSnapshot,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> bool:
    index_symbols = _semantic_index_symbols(computation, lowering)
    if not index_symbols:
        return True
    return len(snapshot.shape) == len(index_symbols)


def _slot_shape_is_compatible(
    snapshot: ValueSnapshot,
    computation: DeltaComputation,
    lowering: DeltaLowering,
) -> bool:
    load_buffers = sorted(_collect_load_buffers(computation.value))
    if not load_buffers:
        return True

    origins = _input_buffer_origins(lowering)
    anchor_buffers = [
        buffer
        for buffer in load_buffers
        if not origins or origins.get(buffer) == lowering.region.target_anchor
    ]
    if not anchor_buffers:
        return True

    for buffer in anchor_buffers:
        try:
            buffer_shape = _input_buffer_shape(lowering, buffer)
        except UnsupportedSynthesisError:
            continue
        buffer_dtype = _input_buffer_dtype(lowering, buffer)
        if buffer_dtype is not None and not _dtype_is_compatible(snapshot.dtype, buffer_dtype):
            return False
        if not snapshot.shape or not buffer_shape:
            continue
        if len(snapshot.shape) > len(buffer_shape):
            return False
    return True


def _index_bindings_for_source(
    inputs: SynthesisInputs,
    computation: DeltaComputation,
    slot: SourceValueSlot,
) -> dict[str, ast.expr]:
    source_bindings = build_source_binding_context(inputs.source_program, inputs.source_runtime.capture)
    return next(iter(_index_binding_candidates(inputs, source_bindings, computation, None, slot)), {})


def _index_binding_candidates(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    computation: DeltaComputation,
    lowering: DeltaLowering | None,
    slot: SourceValueSlot,
    config: SynthesisConfig | None = None,
) -> Iterable[dict[str, ast.expr]]:
    index_symbols = _semantic_index_symbols(computation, lowering)
    yield from _index_binding_candidates_for_symbols(
        inputs,
        source_bindings,
        computation,
        lowering,
        slot,
        index_symbols,
        config=config,
    )


def _index_binding_candidates_for_symbols(
    inputs: SynthesisInputs,
    source_bindings: SourceBindingContext,
    computation: DeltaComputation,
    lowering: DeltaLowering | None,
    slot: SourceValueSlot,
    index_symbols: list[str],
    scope_node_id: SourceNodeId | None = None,
    config: SynthesisConfig | None = None,
) -> Iterable[dict[str, ast.expr]]:
    config = config or SynthesisConfig()
    del computation
    if not index_symbols:
        yield {}
        return

    slot_snapshot = _snapshot_for_source_node(inputs.source_runtime.capture.snapshots, slot.producer_node_id)
    if slot_snapshot is None:
        raise UnsupportedSynthesisError(f"no runtime snapshot for source slot {slot.producer_node_id!r}")

    if len(slot_snapshot.shape) > len(index_symbols):
        raise UnsupportedSynthesisError(
            f"source slot rank {len(slot_snapshot.shape)} exceeds {len(index_symbols)} delta indexes"
        )

    scope_id = scope_node_id or slot.producer_node_id
    prefix_symbol_count = len(index_symbols) - len(slot_snapshot.shape)
    if config.ablation == "no_affine_index_binding":
        if prefix_symbol_count:
            raise UnsupportedSynthesisError("affine index binding disabled for rank-expanding delta indexes")
        scalar_candidates: list[ast.expr] = []
    else:
        scalar_candidates = [
            candidate.expr for candidate in source_bindings.scalar_index_candidates(scope_id)
        ]
    candidate_lists: list[list[ast.expr]] = []
    candidate_lists.extend([list(scalar_candidates) for _ in range(prefix_symbol_count)])
    candidate_lists.extend(
        [
            [
                candidate.expr
                for candidate in source_bindings.index_candidates_for_slot_axis(
                    slot_snapshot,
                    axis,
                    scope_node_id=scope_node_id,
                )
                if config.ablation != "no_affine_index_binding"
                or _is_trivial_index_binding_expr(candidate.expr)
            ]
            for axis in range(len(slot_snapshot.shape))
        ]
    )
    missing = [symbol for symbol, candidates in zip(index_symbols, candidate_lists, strict=True) if not candidates]
    if missing:
        raise UnsupportedSynthesisError("no source coordinate candidates for delta indexes: " + ", ".join(missing))

    for candidate_tuple in product(*candidate_lists):
        if len({ast.dump(expr, include_attributes=False) for expr in candidate_tuple}) != len(candidate_tuple):
            continue
        yield {
            _index_placeholder(symbol): expr
            for symbol, expr in zip(index_symbols, candidate_tuple, strict=True)
        }


def _is_trivial_index_binding_expr(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Name)


def _source_holes_for_bindings(slot: SourceValueSlot, computation: DeltaComputation):
    for buffer in sorted(_collect_load_buffers(computation.value)):
        yield SourceValueHole(
            _load_placeholder(buffer),
            source_node_id=slot.slot_node_id or slot.producer_node_id,
            value_name=slot.value_name,
        )
    for symbol in sorted(_collect_index_symbols(computation.value)):
        yield SourceValueHole(_index_placeholder(symbol), value_name=symbol)
    for symbol in sorted(_collect_scalar_symbols(computation.value)):
        yield SourceValueHole(_scalar_placeholder(symbol), value_name=symbol)


def _semantic_index_symbols(computation: DeltaComputation, lowering: DeltaLowering | None) -> list[str]:
    symbols = _collect_index_symbols(computation.value)
    if not symbols:
        return []
    return _ordered_index_symbols(symbols, lowering)


def _output_tail_index_symbols(computation: DeltaComputation, lowering: DeltaLowering) -> list[str]:
    symbols = _collect_index_symbols(computation.value)
    symbols.update(_load_index_symbols_for_buffers(computation.value, _collect_load_buffers(computation.value)))
    return _ordered_index_symbols(symbols, lowering)


def _ordered_index_symbols(symbols: set[str], lowering: DeltaLowering | None) -> list[str]:
    if not symbols:
        return []
    if lowering is None or lowering.loop_body is None:
        return sorted(symbols)
    ordered_loop_symbols = sorted(lowering.loop_body.var_ranges, key=_loop_symbol_sort_key)
    ordered = [symbol for symbol in ordered_loop_symbols if symbol in symbols]
    ordered.extend(symbol for symbol in sorted(symbols) if symbol not in ordered)
    return ordered


def _load_index_symbols_for_buffers(expr: DeltaExpr | object, buffers: set[str]) -> set[str]:
    symbols: set[str] = set()
    if not buffers:
        return symbols

    def visit(value: DeltaExpr | object) -> None:
        if not isinstance(value, DeltaExpr):
            return
        if value.op == "load" and len(value.args) == 2:
            if str(value.args[0]) in buffers:
                symbols.update(_collect_index_symbols_deep(value.args[1]))
            return
        for arg in value.args:
            visit(arg)

    visit(expr)
    return symbols


def _collect_index_symbols_deep(expr: DeltaExpr | object) -> set[str]:
    if not isinstance(expr, DeltaExpr):
        return set()
    symbols = {str(expr.args[0])} if expr.op == "index" and expr.args else set()
    for arg in expr.args:
        symbols.update(_collect_index_symbols_deep(arg))
    return symbols


def _loop_symbol_sort_key(symbol: str) -> tuple[int, str]:
    if len(symbol) > 1 and symbol[0] == "p" and symbol[1:].isdigit():
        return int(symbol[1:]), symbol
    return 10_000, symbol


def _snapshot_for_source_node(snapshots: list[ValueSnapshot], source_node_id: SourceNodeId) -> ValueSnapshot | None:
    return next((snapshot for snapshot in snapshots if snapshot.source_node_id == source_node_id), None)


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

    if expr.op == "scalar" and len(expr.args) == 1:
        placeholder = _scalar_placeholder(str(expr.args[0]))
        if placeholder not in bindings:
            raise UnsupportedSynthesisError(f"no source binding for delta scalar {expr.args[0]!r}")
        return copy.deepcopy(bindings[placeholder])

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

    if expr.op == "to_dtype" and len(expr.args) == 2:
        return ast.Call(
            func=ast.Attribute(value=_delta_expr_to_ast(expr.args[0], bindings), attr="to", ctx=ast.Load()),
            args=[_delta_dtype_to_ast(expr.args[1])],
            keywords=[],
        )

    if expr.op in {"tanh", "sigmoid", "exp", "erf", "relu"} and len(expr.args) == 1:
        return _unary_math_expr_to_ast(expr.op, _delta_expr_to_ast(expr.args[0], bindings))

    if expr.op in {"maximum", "minimum"} and len(expr.args) == 2:
        return ast.Call(
            func=_parse_expr("tl.maximum" if expr.op == "maximum" else "tl.minimum"),
            args=[
                _delta_expr_to_ast(expr.args[0], bindings),
                _delta_expr_to_ast(expr.args[1], bindings),
            ],
            keywords=[],
        )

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


def _collect_scalar_symbols(expr: DeltaExpr | object) -> set[str]:
    if not isinstance(expr, DeltaExpr):
        return set()
    symbols = {str(expr.args[0])} if expr.op == "scalar" and expr.args else set()
    for arg in expr.args:
        symbols.update(_collect_scalar_symbols(arg))
    return symbols


def _load_placeholder(buffer: str) -> str:
    return f"__load_{_identifier_suffix(buffer)}"


def _index_placeholder(symbol: str) -> str:
    return f"__index_{_identifier_suffix(symbol)}"


def _scalar_placeholder(symbol: str) -> str:
    return symbol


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


def _statements_in_execution_order(statements: list[ast.stmt]) -> Iterable[ast.stmt]:
    for stmt in statements:
        yield stmt
        for body in _nested_statement_lists(stmt):
            yield from _statements_in_execution_order(body)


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


def _delta_dtype_to_ast(value: object) -> ast.expr:
    text = str(value)
    mapping = {
        "torch.float32": "tl.float32",
        "torch.float16": "tl.float16",
        "torch.bfloat16": "tl.bfloat16",
        "torch.int8": "tl.int8",
        "torch.int16": "tl.int16",
        "torch.int32": "tl.int32",
        "torch.int64": "tl.int64",
    }
    target = mapping.get(text)
    if target is None:
        raise UnsupportedSynthesisError(f"unsupported compiled delta dtype: {text}")
    return _parse_expr(target)


def _literal_expr(value: object) -> ast.expr:
    if value == float("-inf"):
        return _parse_expr('-float("inf")')
    if isinstance(value, torch.dtype):
        return _parse_expr(str(value))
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


def _require_single_access_per_buffer(computation: DeltaComputation) -> None:
    """A by-value helper argument cannot represent two different memory reads.

    Reject unsupported access multiplicity before replacing loads with helper
    parameters. Keep repeated uses of the exact same access legal.
    """
    for buffer in sorted(_collect_load_buffers(computation.value)):
        indexes = _load_index_exprs_for_buffer(computation.value, buffer)
        if any(index != indexes[0] for index in indexes[1:]):
            raise UnsupportedSynthesisError(
                f"unsupported load access: buffer {buffer!r} has distinct indexes; "
                "by-value helper binding requires one access per buffer")


def _require_identity_anchor_access(computation: DeltaComputation, buffer: str) -> None:
    _require_single_access_per_buffer(computation)
    indexes = _load_index_exprs_for_buffer(computation.value, buffer)
    if not indexes or any(index != computation.store_index for index in indexes):
        raise UnsupportedSynthesisError(
            f"unsupported anchor access: buffer {buffer!r} is reindexed; "
            "cannot substitute an existing source value without an access mapping")


def _region_binding_diagnostics(inputs, groups, failures):
    regions = []
    for index, lowering in enumerate(inputs.delta_lowerings):
        options = sum(len(group.options) for group in groups if group.lowering_index == index)
        regions.append({"index": index, "region": lowering.region.summary(),
                        "lowering_status": lowering.status,
                        "lowering_reason": lowering.reason,
                        "splice_options": options,
                        "status": "options_available" if options else "no_options"})
    return {"regions": regions, "binding_failures": list(failures),
            "regions_without_options": [r["index"] for r in regions if not r["splice_options"]],
            "scope": "Extracted regions and enumerated options, not a proof of semantic coverage."}


def _region_selection_diagnostics(inputs, selection):
    selected = sorted({item.group.lowering_index for item in selection})
    missing = sorted(set(range(len(inputs.delta_lowerings))) - set(selected))
    return {"selected_region_indexes": selected, "unselected_region_indexes": missing,
            "status": "partial_region_selection" if missing else "all_extracted_regions_selected",
            "scope": "Structural selection only; overlapping regions may be alternatives, "
                     "and selecting a region does not prove full target semantics. Validation is required."}
