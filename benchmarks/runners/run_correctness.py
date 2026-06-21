#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.config import load_model_config, load_task_spec
from benchmarks.lib.deps import require_torch
from benchmarks.lib.imports import load_callable
from benchmarks.lib.runtime import pick_device
from benchmarks.lib.tasks import load_inputs, load_metrics, load_reference


def run_one(args, task: str) -> dict:
    torch = require_torch()

    task_spec = load_task_spec(task)
    model_config = load_model_config(args.model)
    device = pick_device(args.device, args.allow_cpu)
    make_inputs = load_inputs(task)
    inputs = make_inputs(task_spec, model_config, args.seq_len, args.dtype, device, args.seed)

    reference = load_reference(task)
    metrics = load_metrics(task)
    candidate = load_callable(args.candidate)

    with torch.no_grad():
        try:
            expected = reference(*inputs)
            actual = candidate(*inputs)
            comparison = metrics.compare(actual, expected, args.dtype)
        except Exception as exc:  # noqa: BLE001 - correctness sweeps should keep emitting JSON.
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            return {
                "status": "correctness_error",
                "reason": str(exc),
                "task": task,
                "candidate": args.candidate,
                "model": args.model,
                "seq_len": args.seq_len,
                "dtype": args.dtype,
                "device": device,
            }

    return {
        "status": "ok" if bool(comparison.get("passed")) else "correctness_failed",
        "task": task,
        "candidate": args.candidate,
        "model": args.model,
        "seq_len": args.seq_len,
        "dtype": args.dtype,
        "device": device,
        **comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run correctness for one benchmark task.")
    parser.add_argument("--task", required=True, help="Task directory name under benchmarks/tasks")
    parser.add_argument("--model", default="llama2_7b")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--candidate", required=True, help="Generated implementation callable path: module:function")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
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
    return 0 if record.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
