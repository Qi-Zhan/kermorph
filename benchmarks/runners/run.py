#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from copy import copy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.baselines import (  # noqa: E402
    BaselineSpec,
    baseline_candidate_root,
    candidate_callable_path,
    candidate_display_path,
    flex_attention_support,
    resolve_baselines,
    sampled_candidate_paths,
    task_candidate_path,
)
from benchmarks.lib.config import (  # noqa: E402
    list_tasks,
    load_model_config,
    load_models,
    load_shape_config,
    load_task_spec,
    resolve_items,
)
from benchmarks.lib.deps import require_torch  # noqa: E402
from benchmarks.lib.imports import load_callable  # noqa: E402
from benchmarks.lib.runtime import pick_device, unwrap_output  # noqa: E402
from benchmarks.lib.tasks import load_eager, load_inputs, load_metrics, load_reference  # noqa: E402
from benchmarks.runners.sweep import format_float, iter_sweep_points, resolve_seq_lens, write_record, write_table  # noqa: E402


PASS_THROUGH_STATUSES = {"ok", "missing", "unsupported", "skipped"}
DEFAULT_BASELINES = ["pytorch_eager", "torch_compile", "flex_attention", "vanilla_llm", "kernmorph"]
OOM_REASON_PATTERNS = (
    "out of memory",
    "tried to allocate",
)


def _time_cuda(fn: Callable, repeat: int) -> float:
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        unwrap_output(fn())
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / repeat)


def _time_cpu(fn: Callable, repeat: int) -> float:
    import time

    start = time.perf_counter()
    for _ in range(repeat):
        unwrap_output(fn())
    end = time.perf_counter()
    return float((end - start) * 1000.0 / repeat)


def _time_callable(fn: Callable, repeat: int, device: str) -> float:
    if device.startswith("cuda"):
        return _time_cuda(fn, repeat)
    return _time_cpu(fn, repeat)


def _compile_reference(torch, reference: Callable, mode: str):
    if mode == "default":
        return torch.compile(reference)
    return torch.compile(reference, mode=mode)


def _base_record(args, baseline: BaselineSpec, task: str, device: str) -> dict[str, Any]:
    return {
        "mode": args.mode,
        "baseline": baseline.id,
        "baseline_display": baseline.display_name,
        "baseline_kind": baseline.kind,
        "task": task,
        "model": args.model,
        "seq_len": args.seq_len,
        "dtype": args.dtype,
        "device": device,
        "warmup": args.warmup,
        "repeat": args.repeat,
    }


def _reason_is_oom(reason: Any) -> bool:
    if reason is None:
        return False
    text = str(reason).lower()
    return any(pattern in text for pattern in OOM_REASON_PATTERNS)


def _failure_kind(status: Any, reason: Any) -> str:
    if status == "ok":
        return "none"
    if status == "unsupported" or status == "unavailable":
        return "unsupported"
    if status == "missing":
        return "missing"
    if status == "skipped":
        return "skipped"
    if _reason_is_oom(reason):
        return "oom"
    if reason is not None and "timed out" in str(reason).lower():
        return "timeout"
    if status == "correctness_failed":
        return "numerical"
    return "runtime"


def _annotate_failure_kind(record: dict[str, Any]) -> dict[str, Any]:
    annotated = dict(record)
    if annotated.get("failure_kind") == "timeout":
        return annotated
    attempts = annotated.get("attempts")
    if isinstance(attempts, list):
        annotated_attempts = [
            _annotate_failure_kind(attempt) if isinstance(attempt, dict) else attempt
            for attempt in attempts
        ]
        annotated["attempts"] = annotated_attempts
        own_kind = _failure_kind(annotated.get("status"), annotated.get("reason"))
        if own_kind != "runtime":
            annotated["failure_kind"] = own_kind
            return annotated
        attempt_kinds = [attempt.get("failure_kind") for attempt in annotated_attempts if isinstance(attempt, dict)]
        if "oom" in attempt_kinds:
            annotated["failure_kind"] = "oom"
            return annotated
        if "unsupported" in attempt_kinds:
            annotated["failure_kind"] = "unsupported"
            return annotated
        if "missing" in attempt_kinds:
            annotated["failure_kind"] = "missing"
            return annotated
        if "numerical" in attempt_kinds:
            annotated["failure_kind"] = "numerical"
            return annotated
        if "runtime" in attempt_kinds:
            annotated["failure_kind"] = "runtime"
            return annotated
    annotated["failure_kind"] = _failure_kind(annotated.get("status"), annotated.get("reason"))
    return annotated


def _check_callable(torch, fn: Callable, reference: Callable, inputs: tuple[Any, ...], metrics, dtype: str, device: str) -> dict[str, Any]:
    with torch.no_grad():
        try:
            expected = reference(*inputs)
            actual = fn(*inputs)
            comparison = metrics.compare(actual, expected, dtype)
        except Exception as exc:  # noqa: BLE001 - one bad baseline should become one record.
            if device.startswith("cuda"):
                _clear_cuda_cache(torch, device)
            return {"status": "correctness_error", "reason": str(exc)}
    return {"status": "ok" if bool(comparison.get("passed")) else "correctness_failed", **comparison}


def _clear_cuda_cache(torch, device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        return


def _time_without_correctness(torch, args, fn: Callable, inputs: tuple[Any, ...], metrics, device: str) -> dict[str, Any]:
    def invoke():
        return fn(*inputs)

    with torch.no_grad():
        for _ in range(args.warmup):
            unwrap_output(invoke())
        latency_ms = _time_callable(invoke, args.repeat, device)
    return {
        "status": "ok",
        "correctness_checked": False,
        "latency_ms": float(latency_ms),
        **metrics.timing(latency_ms),
    }


def _evaluate_callable(
    torch,
    args,
    fn: Callable,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    device: str,
) -> dict[str, Any]:
    if args.mode == "benchmark" and getattr(args, "benchmark_speed_only", False):
        try:
            return _time_without_correctness(torch, args, fn, inputs, metrics, device)
        except Exception as exc:  # noqa: BLE001 - speed-only runs still report one row per baseline.
            _clear_cuda_cache(torch, device)
            return {"status": "error", "correctness_checked": False, "reason": str(exc)}

    correctness = _check_callable(torch, fn, reference, inputs, metrics, args.dtype, device)
    if args.mode == "correctness" or correctness.get("status") != "ok":
        if correctness.get("status") == "correctness_failed":
            correctness.setdefault("reason", "candidate failed correctness preflight")
        return correctness

    def invoke():
        return fn(*inputs)

    with torch.no_grad():
        for _ in range(args.warmup):
            unwrap_output(invoke())
        latency_ms = _time_callable(invoke, args.repeat, device)
    return {**correctness, "latency_ms": float(latency_ms), **metrics.timing(latency_ms)}


def _run_pytorch_eager(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    record = _base_record(args, baseline, task, device)
    eager = None if args.mode == "correctness" else load_eager(task)
    if eager is not None:
        record["eager_adapter"] = f"benchmarks.tasks.{task}.eager:eager"
    return {**record, **_evaluate_callable(torch, args, eager or reference, reference, inputs, metrics, device)}


def _run_torch_compile(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    record = _base_record(args, baseline, task, device)
    if not hasattr(torch, "compile"):
        return {**record, "status": "unavailable", "reason": "torch.compile is not available"}
    try:
        compiled = _compile_reference(torch, reference, args.torch_compile_mode)
        result = _evaluate_callable(torch, args, compiled, reference, inputs, metrics, device)
    except Exception as exc:  # noqa: BLE001 - report compiler failure as data.
        _clear_cuda_cache(torch, device)
        result = {"status": "error", "reason": str(exc)}
    return {**record, **result}


def _run_external_candidate(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
    candidate_path: Path,
    sample_label: str | None = None,
) -> dict[str, Any]:
    record = _base_record(args, baseline, task, device)
    record["candidate_path"] = candidate_display_path(candidate_path)
    record["candidate"] = candidate_callable_path(candidate_path)
    if sample_label is not None:
        record["sample"] = sample_label
    try:
        candidate = load_callable(record["candidate"])
        result = _evaluate_callable(torch, args, candidate, reference, inputs, metrics, device)
    except Exception as exc:  # noqa: BLE001 - each candidate should emit a result record.
        _clear_cuda_cache(torch, device)
        result = {"status": "error", "reason": str(exc)}
    return {**record, **result}


def _run_single_file_candidate(
    root_attr: str,
    missing_reason: str,
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    path = task_candidate_path(getattr(args, root_attr), task)
    if not path.is_file():
        return {
            **_base_record(args, baseline, task, device),
            "status": "missing",
            "candidate_path": candidate_display_path(path),
            "candidate": candidate_callable_path(path),
            "reason": missing_reason,
        }
    return _run_external_candidate(torch, args, task, device, reference, inputs, metrics, baseline, path)


def _run_kernmorph(torch, args, task, device, reference, inputs, metrics, baseline):
    return _run_single_file_candidate(
        "kernmorph_root",
        "missing KernMorph candidate",
        torch,
        args,
        task,
        device,
        reference,
        inputs,
        metrics,
        baseline,
    )


def _run_kernelagent(torch, args, task, device, reference, inputs, metrics, baseline):
    record = _base_record(args, baseline, task, device)
    if task == "quant_gemm_per_channel":
        return {
            **record,
            "status": "unsupported",
            "reason": "KernelAgent native evaluation failed on the mixed-dtype inputs.",
        }
    path = task_candidate_path(baseline_candidate_root(baseline.id), task)
    record["candidate_path"] = candidate_display_path(path)
    record["candidate"] = candidate_callable_path(path, "kernel_function")
    if not path.is_file():
        return {**record, "status": "missing", "reason": "missing frozen KernelAgent kernel"}

    # The native kernels take tensors only. The last argument configures the reference.
    try:
        native = load_callable(record["candidate"])

        def candidate(*args):
            return native(*args[:-1])

        # A frozen kernel can fail on other shapes, so always validate before timing.
        checked_args = copy(args)
        checked_args.benchmark_speed_only = False
        result = _evaluate_callable(torch, checked_args, candidate, reference, inputs, metrics, device)
    except Exception as exc:
        _clear_cuda_cache(torch, device)
        result = {"status": "error", "reason": str(exc)}
    return {**record, **result}


def _run_flex_attention(torch, args, task, device, reference, inputs, metrics, baseline):
    supported, reason = flex_attention_support(task)
    if not supported:
        return {**_base_record(args, baseline, task, device), "status": "unsupported", "reason": reason}
    return _run_single_file_candidate(
        "flex_attention_root",
        "missing FlexAttention candidate adapter",
        torch,
        args,
        task,
        device,
        reference,
        inputs,
        metrics,
        baseline,
    )


def _run_sampled_llm_baseline(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
    paths: tuple[Path, ...],
    provider: str,
    missing_path: Path,
    missing_reason: str,
    failure_reason: str,
) -> dict[str, Any]:
    if not paths:
        return {
            **_base_record(args, baseline, task, device),
            "status": "missing",
            "provider": provider,
            "candidate_path": candidate_display_path(missing_path),
            "reason": missing_reason,
        }

    attempts = []
    for path in paths:
        record = _run_external_candidate(
            torch,
            args,
            task,
            device,
            reference,
            inputs,
            metrics,
            baseline,
            path,
            sample_label=path.stem,
        )
        record["provider"] = provider
        attempts.append(record)

    passed = [record for record in attempts if record.get("status") == "ok"]
    if passed:
        selected = min(passed, key=lambda record: float(record.get("latency_ms", 0.0)))
        if args.mode == "correctness":
            selected = passed[0]
        selected = dict(selected)
        selected["selection"] = f"best_of_{len(attempts)}"
        selected["selected_sample"] = selected.get("sample")
        selected["attempts"] = [
            {
                "sample": record.get("sample"),
                "status": record.get("status"),
                "failure_kind": _failure_kind(record.get("status"), record.get("reason")),
                "latency_ms": record.get("latency_ms"),
                "reason": record.get("reason"),
                "candidate_path": record.get("candidate_path"),
            }
            for record in attempts
        ]
        return selected

    first_error = attempts[0]
    return {
        **_base_record(args, baseline, task, device),
        "status": "correctness_failed" if any(record.get("status") == "correctness_failed" for record in attempts) else "error",
        "provider": provider,
        "selection": f"best_of_{len(attempts)}",
        "reason": failure_reason,
        "candidate_path": first_error.get("candidate_path"),
        "attempts": [
            {
                "sample": record.get("sample"),
                "status": record.get("status"),
                "failure_kind": _failure_kind(record.get("status"), record.get("reason")),
                "reason": record.get("reason"),
                "candidate_path": record.get("candidate_path"),
            }
            for record in attempts
        ],
    }


def _run_vanilla_llm(torch, args, task, device, reference, inputs, metrics, baseline):
    paths = sampled_candidate_paths(args.vanilla_llm_root, args.vanilla_llm_provider, task, args.best_of_k)
    missing_dir = Path(args.vanilla_llm_root) / args.vanilla_llm_provider / task
    return _run_sampled_llm_baseline(
        torch,
        args,
        task,
        device,
        reference,
        inputs,
        metrics,
        baseline,
        paths,
        args.vanilla_llm_provider,
        missing_dir,
        "missing LLM Edit candidates",
        "no LLM Edit candidate passed correctness",
    )


BASELINE_RUNNERS: dict[str, Callable] = {
    "kernelagent": _run_kernelagent,
    "pytorch_eager": _run_pytorch_eager,
    "torch_compile": _run_torch_compile,
    "kernmorph": _run_kernmorph,
    "flex_attention": _run_flex_attention,
    "vanilla_llm": _run_vanilla_llm,
}


def run_one(args, task: str) -> list[dict[str, Any]]:
    task_spec = load_task_spec(task)
    baselines = resolve_baselines(args.baselines)
    if args.mode == "benchmark" and not bool(task_spec.get("benchmark", {}).get("speedup", True)):
        return [
            {
                **_base_record(args, baseline, task, args.device),
                "status": "skipped",
                "reason": "task does not report speedup",
            }
            for baseline in baselines
        ]

    torch = require_torch()
    model_config = load_model_config(args.model)
    device = pick_device(args.device, args.allow_cpu)
    make_inputs = load_inputs(task)
    inputs = make_inputs(task_spec, model_config, args.seq_len, args.dtype, device, args.seed)
    metrics = load_metrics(task)
    reference = load_reference(task)

    records: list[dict[str, Any]] = []
    for baseline in baselines:
        records.append(run_baseline_once(args, task, baseline, torch, device, reference, inputs, metrics))
    return records


def run_baseline_once(
    args,
    task: str,
    baseline: BaselineSpec,
    torch,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
) -> dict[str, Any]:
    runner = BASELINE_RUNNERS[baseline.id]
    record = runner(torch, args, task, device, reference, inputs, metrics, baseline)
    return _annotate_failure_kind(record)


def run_one_baseline(args, task: str, baseline: BaselineSpec) -> dict[str, Any]:
    task_spec = load_task_spec(task)
    if args.mode == "benchmark" and not bool(task_spec.get("benchmark", {}).get("speedup", True)):
        return _annotate_failure_kind(
            {
                **_base_record(args, baseline, task, args.device),
                "status": "skipped",
                "reason": "task does not report speedup",
            }
        )

    torch = require_torch()
    model_config = load_model_config(args.model)
    device = pick_device(args.device, args.allow_cpu)
    make_inputs = load_inputs(task)
    inputs = make_inputs(task_spec, model_config, args.seq_len, args.dtype, device, args.seed)
    metrics = load_metrics(task)
    reference = load_reference(task)
    return run_baseline_once(args, task, baseline, torch, device, reference, inputs, metrics)


def timeout_record(args, task: str, baseline: BaselineSpec, seconds: float) -> dict[str, Any]:
    return _annotate_failure_kind(
        {
            **_base_record(args, baseline, task, args.device),
            "status": "error",
            "failure_kind": "timeout",
            "reason": f"baseline timed out after {seconds:g}s",
        }
    )


def _single_baseline_command(args, task: str, model: str, seq_len: int, baseline: BaselineSpec) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        args.mode,
        "--tasks",
        task,
        "--models",
        model,
        "--seq-lens",
        str(seq_len),
        "--baselines",
        baseline.id,
        "--dtype",
        args.dtype,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--torch-compile-mode",
        args.torch_compile_mode,
        "--kernmorph-root",
        str(args.kernmorph_root),
        "--flex-attention-root",
        str(args.flex_attention_root),
        "--vanilla-llm-root",
        str(args.vanilla_llm_root),
        "--vanilla-llm-provider",
        args.vanilla_llm_provider,
        "--best-of-k",
        str(args.best_of_k),
        "--single-baseline",
    ]
    if args.allow_cpu:
        command.append("--allow-cpu")
    if getattr(args, "benchmark_speed_only", False):
        command.append("--benchmark-speed-only")
    return command


def _run_baseline_subprocess(args, point, baseline: BaselineSpec) -> dict[str, Any]:
    timeout_seconds = float(args.baseline_timeout_seconds)
    command = _single_baseline_command(args, point.task, point.model, point.seq_len, baseline)
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return timeout_record(args, point.task, baseline, timeout_seconds)

    records = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if records:
        return _annotate_failure_kind(records[-1])

    reason = result.stderr.strip() or result.stdout.strip() or f"baseline subprocess exited with code {result.returncode}"
    return _annotate_failure_kind(
        {
            **_base_record(args, baseline, point.task, args.device),
            "status": "error",
            "reason": reason,
        }
    )


def run_sweep(args) -> list[dict[str, Any]]:
    task_names = resolve_items(args.tasks, list_tasks())
    model_names = resolve_items(args.models, sorted(load_models()))
    seq_lens = resolve_seq_lens(args.seq_lens)
    baselines = resolve_baselines(args.baselines)
    records: list[dict[str, Any]] = []

    for point in iter_sweep_points(task_names, model_names, seq_lens):
        args.task = point.task
        args.model = point.model
        args.seq_len = point.seq_len
        if getattr(args, "baseline_timeout_seconds", 0) and not getattr(args, "single_baseline", False):
            point_records = [_run_baseline_subprocess(args, point, baseline) for baseline in baselines]
        else:
            try:
                point_records = run_one(args, point.task)
            except Exception as exc:  # noqa: BLE001 - sweeps should report the failing point.
                point_records = [
                    {
                        "mode": args.mode,
                        "status": "error",
                        "task": point.task,
                        "model": point.model,
                        "seq_len": point.seq_len,
                        "dtype": args.dtype,
                        "device": args.device,
                        "reason": str(exc),
                    }
                ]

        for record in point_records:
            record = _annotate_failure_kind(record)
            records.append(record)
            write_record(record, args.output)
        if not args.continue_on_error and any(record.get("status") not in PASS_THROUGH_STATUSES for record in point_records):
            break
    return records


def _markdown_table(records: list[dict[str, Any]]) -> str:
    columns = [
        "status",
        "failure_kind",
        "baseline",
        "task",
        "model",
        "seq_len",
        "dtype",
        "latency_ms",
        "selected_sample",
        "reason",
    ]
    rows = [columns, ["---"] * len(columns)]
    for record in records:
        rows.append(
            [
                str(record.get("status", "")),
                str(record.get("failure_kind", "")),
                str(record.get("baseline_display", record.get("baseline", ""))),
                str(record.get("task", "")),
                str(record.get("model", "")),
                str(record.get("seq_len", "")),
                str(record.get("dtype", "")),
                format_float(record.get("latency_ms")),
                str(record.get("selected_sample", "")),
                str(record.get("reason", "")),
            ]
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(columns))]
    return "\n".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run correctness and benchmark sweeps for all evaluation baselines.")
    default_dtype = str(load_shape_config().get("default_dtype", "fp16"))
    parser.add_argument("--mode", choices=["correctness", "benchmark"], default="benchmark")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seq-lens", nargs="+", default=None)
    parser.add_argument("--baselines", nargs="+", default=DEFAULT_BASELINES)
    parser.add_argument("--dtype", default=default_dtype, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--torch-compile-mode", default="default")
    parser.add_argument("--kernmorph-root", type=Path, default=baseline_candidate_root("kernmorph"))
    parser.add_argument("--flex-attention-root", type=Path, default=baseline_candidate_root("flex_attention"))
    parser.add_argument("--vanilla-llm-root", type=Path, default=baseline_candidate_root("vanilla_llm"))
    parser.add_argument("--vanilla-llm-provider", default="gpt5")
    parser.add_argument("--best-of-k", type=int, default=10)
    parser.add_argument("--output", default=None)
    parser.add_argument("--table-output", default=None)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--baseline-timeout-seconds", type=float, default=60.0)
    parser.add_argument(
        "--benchmark-speed-only",
        action="store_true",
        help="In benchmark mode, time baselines without running dense reference correctness preflight.",
    )
    parser.add_argument("--single-baseline", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single_baseline:
        baseline = resolve_baselines(args.baselines)[0]
        args.task = resolve_items(args.tasks, list_tasks())[0]
        args.model = resolve_items(args.models, sorted(load_models()))[0]
        args.seq_len = resolve_seq_lens(args.seq_lens)[0]
        record = run_one_baseline(args, args.task, baseline)
        write_record(record, args.output)
        return 0 if record.get("status") in PASS_THROUGH_STATUSES else 1

    records = run_sweep(args)
    write_table(records, args.table_output, _markdown_table)
    return 0 if all(record.get("status") in PASS_THROUGH_STATUSES for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
