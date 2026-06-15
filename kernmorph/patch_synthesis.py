from __future__ import annotations

import copy
import hashlib
import importlib.util
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any
from typing import Protocol

import torch

from kernmorph.pipeline_inputs import make_pipeline_example_inputs
from kernmorph.synthesis_inputs import SynthesisInputs


@dataclass(frozen=True)
class ProgramCandidate:
    """One concrete program proposed by a synthesis strategy."""

    name: str
    source: str
    # Strategy-specific evidence, e.g. region id, grammar rule, or patch text.
    metadata: dict[str, Any] | None = None

    def summary(self) -> dict:
        result: dict[str, Any] = {"name": self.name}
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass(frozen=True)
class VerificationConfig:
    """Controls candidate correctness checks during synthesis search."""

    dtype: str = "fp16"
    device: str = "auto"
    seq_len: int = 8
    seeds: tuple[int, ...] = (17,)
    stop_on_first_failure: bool = True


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
    verification: VerificationConfig = field(default_factory=VerificationConfig)


class CandidateGenerator(Protocol):
    """Enumerates candidate programs from synthesis inputs."""

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        ...


class SourcePatchCandidateGenerator:
    """Default synthesis strategy: turn collected evidence into candidate code."""

    def generate(self, inputs: SynthesisInputs, function_name: str) -> Iterable[ProgramCandidate]:
        candidate_source = synthesize_candidate_source(inputs, function_name=function_name)
        if candidate_source is None:
            return
        yield ProgramCandidate(
            name="source_patch",
            source=candidate_source,
            metadata={"strategy": "source_patch"},
        )


class CandidateVerifier:
    """Runs generated candidates against the task reference on small samples."""

    def __init__(self, config: VerificationConfig = VerificationConfig()) -> None:
        self.config = config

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

        cases: list[VerificationCaseResult] = []
        for seed in self.config.seeds:
            label = f"seed={seed},seq_len={self.config.seq_len},dtype={self.config.dtype}"
            try:
                task_inputs = make_pipeline_example_inputs(
                    inputs.task_dir,
                    device=self._device(),
                    dtype=self.config.dtype,
                    seed=seed,
                    seq_len=self.config.seq_len,
                )
                result = self._verify_case(candidate_fn, reference_fn, metrics, task_inputs, label)
            except Exception as exc:  # noqa: BLE001 - keep candidate failure local.
                result = VerificationCaseResult(status="error", label=label, reason=str(exc))
            cases.append(result)
            if self.config.stop_on_first_failure and not result.passed:
                break

        passed = bool(cases) and all(case.passed for case in cases)
        return CandidateVerification(status="passed" if passed else "failed", cases=tuple(cases))

    def _verify_case(self, candidate_fn, reference_fn, metrics, task_inputs: tuple[Any, ...], label: str):
        reference_inputs = _clone_task_inputs(task_inputs)
        candidate_inputs = _clone_task_inputs(task_inputs)
        with torch.no_grad():
            expected = reference_fn(*reference_inputs)
            actual = candidate_fn(*candidate_inputs)
        comparison = metrics.compare(actual, expected, self.config.dtype)
        status = "passed" if bool(comparison.get("passed")) else "failed"
        return VerificationCaseResult(label=label, status=status, comparison=comparison)

    def _device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        return "cuda" if torch.cuda.is_available() else "cpu"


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
        self.verifier = verifier or CandidateVerifier(self.config.verification)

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
                    candidate_source=candidate.source,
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


def synthesize_candidate_source(
    inputs: SynthesisInputs,
    function_name: str,
) -> str | None:
    """Synthesize a complete candidate module from collected evidence.

    This is the concrete synthesis hook. `inputs` already contains graph delta,
    FX values, source runtime values, execution correspondence, and Inductor
    lowerings. A real strategy should return Python source defining
    `function_name`; returning None means no candidate is available yet.
    """
    return None


def _load_candidate_function(source: str, function_name: str, candidate_name: str):
    digest = hashlib.sha1(f"{candidate_name}\n{source}".encode("utf-8")).hexdigest()[:12]
    module_name = f"_kernmorph_candidate_{digest}"
    module = ModuleType(module_name)
    module.__file__ = f"<{module_name}>"
    sys.modules[module_name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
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
