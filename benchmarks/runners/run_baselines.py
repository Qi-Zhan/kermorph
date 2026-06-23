#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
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
    qimeng_attention_support,
    resolve_baselines,
    sampled_candidate_paths,
    task_candidate_path,
)
from benchmarks.lib.config import load_model_config, load_task_spec  # noqa: E402
from benchmarks.lib.deps import require_torch  # noqa: E402
from benchmarks.lib.imports import load_callable  # noqa: E402
from benchmarks.lib.runtime import pick_device, unwrap_output  # noqa: E402
from benchmarks.lib.tasks import load_inputs, load_metrics, load_reference  # noqa: E402
from benchmarks.runners.run_benchmark import _compile_reference, _time_callable  # noqa: E402


def _write_record(record: dict[str, Any], output_path: str | None) -> None:
    line = json.dumps(record, sort_keys=True)
    print(line, flush=True)
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _format_float(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(records: list[dict[str, Any]]) -> str:
    columns = [
        "status",
        "baseline",
        "task",
        "model",
        "seq_len",
        "dtype",
        "latency_ms",
        "speedup_vs_pytorch",
        "selected_sample",
        "reason",
    ]
    rows = [columns, ["---"] * len(columns)]
    for record in records:
        rows.append(
            [
                str(record.get("status", "")),
                str(record.get("baseline_display", record.get("baseline", ""))),
                str(record.get("task", "")),
                str(record.get("model", "")),
                str(record.get("seq_len", "")),
                str(record.get("dtype", "")),
                _format_float(record.get("latency_ms")),
                _format_float(record.get("speedup_vs_pytorch")),
                str(record.get("selected_sample", "")),
                str(record.get("reason", "")),
            ]
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(columns))]
    return "\n".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    )


def _write_table(records: list[dict[str, Any]], table_output: str | None) -> None:
    if not table_output:
        return
    output = Path(table_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_markdown_table(records) + "\n", encoding="utf-8")


def _base_record(args, baseline: BaselineSpec, task: str, device: str) -> dict[str, Any]:
    return {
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


def _benchmark_callable(
    torch,
    fn: Callable,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    dtype: str,
    device: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    def invoke():
        return fn(*inputs)

    with torch.no_grad():
        expected = reference(*inputs)
        actual = fn(*inputs)
        comparison = metrics.compare(actual, expected, dtype)
        if not bool(comparison.get("passed")):
            return {
                "status": "correctness_failed",
                "reason": "baseline failed correctness preflight",
                **comparison,
            }
        del expected, actual

        for _ in range(warmup):
            unwrap_output(invoke())
        latency_ms = _time_callable(invoke, repeat, device)

    return {
        "status": "ok",
        "latency_ms": float(latency_ms),
        **comparison,
        **metrics.timing(latency_ms),
    }


def _benchmark_external_candidate(
    torch,
    baseline: BaselineSpec,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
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
        result = _benchmark_callable(
            torch,
            candidate,
            reference,
            inputs,
            metrics,
            args.dtype,
            device,
            args.warmup,
            args.repeat,
        )
    except Exception as exc:  # noqa: BLE001 - each baseline should emit a record.
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        result = {"status": "error", "reason": str(exc)}
    return {**record, **result}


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

    def invoke_reference():
        return reference(*inputs)

    with torch.no_grad():
        for _ in range(args.warmup):
            unwrap_output(invoke_reference())
        latency_ms = _time_callable(invoke_reference, args.repeat, device)
    return {
        **record,
        "status": "ok",
        "latency_ms": float(latency_ms),
        **metrics.timing(latency_ms),
    }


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
    try:
        compiled = _compile_reference(torch, reference, args.torch_compile_mode)
        result = _benchmark_callable(
            torch,
            compiled,
            reference,
            inputs,
            metrics,
            args.dtype,
            device,
            args.warmup,
            args.repeat,
        )
    except Exception as exc:  # noqa: BLE001 - preserve baseline failure as a record.
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        result = {"status": "error", "reason": str(exc)}
    return {**record, **result}


def _run_kernmorph(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    path = task_candidate_path(args.kernmorph_root, task)
    if not path.is_file():
        return {
            **_base_record(args, baseline, task, device),
            "status": "missing",
            "candidate_path": candidate_display_path(path),
            "reason": "missing KernMorph candidate",
        }
    return _benchmark_external_candidate(torch, baseline, args, task, device, reference, inputs, metrics, path)


def _run_expert(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    path = task_candidate_path(args.expert_root, task)
    if not path.is_file():
        return {
            **_base_record(args, baseline, task, device),
            "status": "missing",
            "candidate_path": candidate_display_path(path),
            "reason": "missing expert candidate",
        }
    return _benchmark_external_candidate(torch, baseline, args, task, device, reference, inputs, metrics, path)


def _run_flex_attention(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    supported, reason = flex_attention_support(task)
    if not supported:
        return {
            **_base_record(args, baseline, task, device),
            "status": "unsupported",
            "reason": reason,
        }
    path = task_candidate_path(args.flex_attention_root, task)
    if not path.is_file():
        return {
            **_base_record(args, baseline, task, device),
            "status": "missing",
            "candidate_path": candidate_display_path(path),
            "reason": "missing FlexAttention candidate adapter",
        }
    return _benchmark_external_candidate(torch, baseline, args, task, device, reference, inputs, metrics, path)


def _run_qimeng_attention(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    supported, reason = qimeng_attention_support(task)
    if not supported:
        return {
            **_base_record(args, baseline, task, device),
            "status": "unsupported",
            "reason": reason,
        }
    paths = sampled_candidate_paths(args.qimeng_attention_root, args.qimeng_attention_provider, task, args.best_of_k)
    missing_dir = Path(args.qimeng_attention_root) / args.qimeng_attention_provider / task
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
        args.qimeng_attention_provider,
        missing_dir,
        "missing Qimeng-Attention candidates",
        "no Qimeng-Attention candidate passed correctness",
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
        record = _benchmark_external_candidate(
            torch,
            baseline,
            args,
            task,
            device,
            reference,
            inputs,
            metrics,
            path,
            sample_label=path.stem,
        )
        record["provider"] = provider
        attempts.append(record)

    passed = [record for record in attempts if record.get("status") == "ok"]
    if passed:
        selected = min(passed, key=lambda record: float(record["latency_ms"]))
        selected = dict(selected)
        selected["selection"] = f"best_of_{len(attempts)}"
        selected["selected_sample"] = selected.get("sample")
        selected["attempts"] = [
            {
                "sample": record.get("sample"),
                "status": record.get("status"),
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
                "reason": record.get("reason"),
                "candidate_path": record.get("candidate_path"),
            }
            for record in attempts
        ],
    }


def _run_vanilla_llm(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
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
        "missing Vanilla LLM candidates",
        "no Vanilla LLM candidate passed correctness",
    )


def _run_react_llm(
    torch,
    args,
    task: str,
    device: str,
    reference: Callable,
    inputs: tuple[Any, ...],
    metrics,
    baseline: BaselineSpec,
) -> dict[str, Any]:
    paths = sampled_candidate_paths(args.react_llm_root, args.react_llm_provider, task, args.best_of_k)
    missing_dir = Path(args.react_llm_root) / args.react_llm_provider / task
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
        args.react_llm_provider,
        missing_dir,
        "missing GPT-5 + ReAct candidates",
        "no GPT-5 + ReAct candidate passed correctness",
    )


def run_one(args, task: str) -> list[dict[str, Any]]:
    task_spec = load_task_spec(task)
    baselines = resolve_baselines(args.baselines)
    if not bool(task_spec.get("benchmark", {}).get("speedup", True)):
        return [
            {
                "status": "skipped",
                "baseline": baseline.id,
                "baseline_display": baseline.display_name,
                "baseline_kind": baseline.kind,
                "task": task,
                "model": args.model,
                "seq_len": args.seq_len,
                "dtype": args.dtype,
                "device": args.device,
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
    pytorch_latency_ms: float | None = None

    for baseline in baselines:
        if baseline.id == "pytorch_eager":
            record = _run_pytorch_eager(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "torch_compile":
            record = _run_torch_compile(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "kernmorph":
            record = _run_kernmorph(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "expert":
            record = _run_expert(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "flex_attention":
            record = _run_flex_attention(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "qimeng_attention":
            record = _run_qimeng_attention(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "vanilla_llm":
            record = _run_vanilla_llm(torch, args, task, device, reference, inputs, metrics, baseline)
        elif baseline.id == "react_llm":
            record = _run_react_llm(torch, args, task, device, reference, inputs, metrics, baseline)
        else:
            record = {
                **_base_record(args, baseline, task, device),
                "status": "error",
                "reason": f"baseline {baseline.id!r} has no runner",
            }

        if baseline.id == "pytorch_eager" and record.get("status") == "ok":
            pytorch_latency_ms = float(record["latency_ms"])
        if pytorch_latency_ms is not None and record.get("status") == "ok" and record.get("latency_ms"):
            record["speedup_vs_pytorch"] = float(pytorch_latency_ms / float(record["latency_ms"]))
        records.append(record)

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark multiple evaluation baselines for one task/configuration.")
    parser.add_argument("--task", required=True, help="Task directory name under benchmarks/tasks")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["pytorch_eager", "torch_compile", "flex_attention", "qimeng_attention", "vanilla_llm", "kernmorph"],
        help="Baselines to run. Defaults to the main paper baseline set.",
    )
    parser.add_argument("--model", default="llama2_7b")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--torch-compile-mode", default="default")
    parser.add_argument("--kernmorph-root", type=Path, default=baseline_candidate_root("kernmorph"))
    parser.add_argument("--expert-root", type=Path, default=baseline_candidate_root("expert"))
    parser.add_argument("--flex-attention-root", type=Path, default=baseline_candidate_root("flex_attention"))
    parser.add_argument("--qimeng-attention-root", type=Path, default=baseline_candidate_root("qimeng_attention"))
    parser.add_argument("--qimeng-attention-provider", default="gpt5")
    parser.add_argument("--vanilla-llm-root", type=Path, default=baseline_candidate_root("vanilla_llm"))
    parser.add_argument("--vanilla-llm-provider", default="gpt5")
    parser.add_argument("--react-llm-root", type=Path, default=baseline_candidate_root("react_llm"))
    parser.add_argument("--react-llm-provider", default="gpt5")
    parser.add_argument("--best-of-k", type=int, default=10)
    parser.add_argument("--output", default=None, help="Optional JSONL output path")
    parser.add_argument("--table-output", default=None, help="Optional markdown table output path")
    args = parser.parse_args()

    try:
        records = run_one(args, args.task)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for record in records:
        _write_record(record, args.output)
    _write_table(records, args.table_output)
    return 0 if all(record.get("status") in {"ok", "missing", "unsupported", "skipped"} for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
