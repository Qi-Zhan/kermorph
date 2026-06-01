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


def run_one(args, task: str) -> dict:
    torch = require_torch()

    task_spec = load_task_spec(task)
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
        for _ in range(args.warmup):
            unwrap_output(invoke_reference())
            unwrap_output(invoke_candidate())
        if device.startswith("cuda"):
            reference_latency_ms = _time_cuda(invoke_reference, args.repeat)
            candidate_latency_ms = _time_cuda(invoke_candidate, args.repeat)
        else:
            reference_latency_ms = _time_cpu(invoke_reference, args.repeat)
            candidate_latency_ms = _time_cpu(invoke_candidate, args.repeat)
    speedup = reference_latency_ms / candidate_latency_ms if candidate_latency_ms > 0 else float("inf")

    return {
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
