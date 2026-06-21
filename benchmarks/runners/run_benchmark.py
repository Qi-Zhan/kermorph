#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.config import load_model_config, load_task_spec
from benchmarks.lib.deps import require_torch
from benchmarks.lib.imports import load_callable
from benchmarks.lib.runtime import pick_device, unwrap_output
from benchmarks.lib.tasks import load_inputs, load_metrics, load_reference


def _time_cuda(fn, repeat: int) -> float:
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


def _time_cpu(fn, repeat: int) -> float:
    start = time.perf_counter()
    for _ in range(repeat):
        unwrap_output(fn())
    end = time.perf_counter()
    return float((end - start) * 1000.0 / repeat)


def _time_callable(fn, repeat: int, device: str) -> float:
    if device.startswith("cuda"):
        return _time_cuda(fn, repeat)
    return _time_cpu(fn, repeat)


def _compile_reference(torch, reference, mode: str):
    if mode == "default":
        return torch.compile(reference)
    return torch.compile(reference, mode=mode)


def _benchmark_torch_compile_reference(torch, reference, inputs, device: str, warmup: int, repeat: int, mode: str) -> dict:
    if not hasattr(torch, "compile"):
        return {
            "torch_compile_status": "unavailable",
            "torch_compile_reason": "torch.compile is not available",
        }

    try:
        compiled_reference = _compile_reference(torch, reference, mode)

        def invoke_compiled_reference():
            return compiled_reference(*inputs)

        for _ in range(warmup):
            unwrap_output(invoke_compiled_reference())
        latency_ms = _time_callable(invoke_compiled_reference, repeat, device)
    except Exception as exc:  # noqa: BLE001 - benchmark result should preserve main timing.
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return {
            "torch_compile_status": "error",
            "torch_compile_reason": str(exc),
        }

    return {
        "torch_compile_status": "ok",
        "torch_compile_latency_ms": float(latency_ms),
    }


def run_one(args, task: str) -> dict:
    task_spec = load_task_spec(task)
    if not bool(task_spec.get("benchmark", {}).get("speedup", True)):
        return {
            "status": "skipped",
            "reason": "task does not report speedup",
            "task": task,
            "candidate": args.candidate,
            "reference": f"benchmarks.tasks.{task}.reference:reference",
            "model": args.model,
            "seq_len": args.seq_len,
            "dtype": args.dtype,
            "device": args.device,
            "warmup": args.warmup,
            "repeat": args.repeat,
        }

    torch = require_torch()
    model_config = load_model_config(args.model)
    device = pick_device(args.device, args.allow_cpu)
    make_inputs = load_inputs(task)
    inputs = make_inputs(task_spec, model_config, args.seq_len, args.dtype, device, args.seed)
    metrics = load_metrics(task)

    reference = load_reference(task)
    candidate = load_callable(args.candidate)

    def invoke_reference():
        return reference(*inputs)

    def invoke_candidate():
        return candidate(*inputs)

    with torch.no_grad():
        try:
            expected = reference(*inputs)
            actual = candidate(*inputs)
            comparison = metrics.compare(actual, expected, args.dtype)
        except Exception as exc:  # noqa: BLE001 - preserve benchmark sweep progress as JSON.
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            return {
                "status": "correctness_error",
                "reason": str(exc),
                "task": task,
                "candidate": args.candidate,
                "reference": f"benchmarks.tasks.{task}.reference:reference",
                "model": args.model,
                "seq_len": args.seq_len,
                "dtype": args.dtype,
                "device": device,
                "warmup": args.warmup,
                "repeat": args.repeat,
            }
        if not bool(comparison.get("passed")):
            return {
                "status": "correctness_failed",
                "reason": "candidate failed correctness preflight",
                "task": task,
                "candidate": args.candidate,
                "reference": f"benchmarks.tasks.{task}.reference:reference",
                "model": args.model,
                "seq_len": args.seq_len,
                "dtype": args.dtype,
                "device": device,
                "warmup": args.warmup,
                "repeat": args.repeat,
                **comparison,
            }
        del expected, actual

        for _ in range(args.warmup):
            unwrap_output(invoke_reference())
            unwrap_output(invoke_candidate())
        reference_latency_ms = _time_callable(invoke_reference, args.repeat, device)
        candidate_latency_ms = _time_callable(invoke_candidate, args.repeat, device)

        torch_compile_result = (
            _benchmark_torch_compile_reference(
                torch,
                reference,
                inputs,
                device,
                args.warmup,
                args.repeat,
                args.torch_compile_mode,
            )
            if args.torch_compile
            else {"torch_compile_status": "skipped"}
        )
    speedup = reference_latency_ms / candidate_latency_ms if candidate_latency_ms > 0 else float("inf")
    torch_compile_latency_ms = torch_compile_result.get("torch_compile_latency_ms")
    if torch_compile_latency_ms is not None and torch_compile_latency_ms > 0:
        torch_compile_result["torch_compile_speedup"] = float(reference_latency_ms / torch_compile_latency_ms)
        torch_compile_result["candidate_vs_torch_compile_speedup"] = float(torch_compile_latency_ms / candidate_latency_ms)

    return {
        "status": "ok",
        "task": task,
        "candidate": args.candidate,
        "reference": f"benchmarks.tasks.{task}.reference:reference",
        "model": args.model,
        "seq_len": args.seq_len,
        "dtype": args.dtype,
        "device": device,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "candidate_latency_ms": float(candidate_latency_ms),
        "reference_latency_ms": float(reference_latency_ms),
        "speedup": float(speedup),
        **comparison,
        **torch_compile_result,
        **metrics.timing(candidate_latency_ms),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark one generated implementation.")
    parser.add_argument("--task", required=True, help="Task directory name under benchmarks/tasks")
    parser.add_argument("--model", default="llama2_7b")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--candidate", required=True, help="Generated implementation callable path: module:function")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also benchmark torch.compile(reference). Enabled by default.",
    )
    parser.add_argument(
        "--torch-compile-mode",
        default="default",
        help="torch.compile mode for the reference baseline; use 'default' for torch.compile(...).",
    )
    parser.add_argument("--output", default=None, help="Optional JSONL output path")
    args = parser.parse_args()

    try:
        record = run_one(args, args.task)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    line = json.dumps(record, sort_keys=True)
    print(line)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return 0 if record.get("status") in {"ok", "skipped"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
