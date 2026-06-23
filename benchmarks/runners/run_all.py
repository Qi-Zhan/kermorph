#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.baselines import baseline_candidate_root
from benchmarks.lib.config import list_tasks, load_models, load_shape_config, load_task_spec, resolve_items


def _default_candidate(task: str, candidate_root: Path) -> tuple[str, Path]:
    path = candidate_root / task / "candidate.py"
    try:
        module = ".".join(path.with_suffix("").resolve().relative_to(ROOT).parts)
        return f"{module}:generated_kernel", path
    except ValueError:
        return f"{path}:generated_kernel", path


def _write_record(record: dict, output_path: str | None) -> None:
    line = json.dumps(record, sort_keys=True)
    print(line, flush=True)
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _format_float(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(records: list[dict]) -> str:
    columns = [
        "status",
        "task",
        "model",
        "seq_len",
        "dtype",
        "candidate_ms",
        "reference_ms",
        "torch_compile_ms",
        "speedup",
        "torch_compile_speedup",
        "candidate_vs_compile",
        "torch_compile_status",
        "reason",
    ]
    rows = [columns, ["---"] * len(columns)]
    for record in records:
        rows.append(
            [
                str(record.get("status", "")),
                str(record.get("task", "")),
                str(record.get("model", "")),
                str(record.get("seq_len", "")),
                str(record.get("dtype", "")),
                _format_float(record.get("candidate_latency_ms")),
                _format_float(record.get("reference_latency_ms")),
                _format_float(record.get("torch_compile_latency_ms")),
                _format_float(record.get("speedup")),
                _format_float(record.get("torch_compile_speedup")),
                _format_float(record.get("candidate_vs_torch_compile_speedup")),
                str(record.get("torch_compile_status", "")),
                str(record.get("reason", "") or record.get("torch_compile_reason", "")),
            ]
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(columns))]
    return "\n".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    )


def _write_table(records: list[dict], table_output: str | None) -> None:
    if not table_output:
        return
    table = _markdown_table(records)
    output = Path(table_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table + "\n", encoding="utf-8")


def _resolve_seq_lens(items: list[str] | None) -> list[int]:
    if not items or items == ["all"]:
        return [int(item) for item in load_shape_config()["seq_lens"]]
    return [int(item) for item in items]


def _task_reports_speedup(task: str) -> bool:
    return bool(load_task_spec(task).get("benchmark", {}).get("speedup", True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep paper-style task/model/shape configurations.")
    parser.add_argument("--mode", choices=["correctness", "benchmark"], default="correctness")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="Tasks to run; defaults to all tasks.")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seq-lens", nargs="+", default=None)
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument(
        "--candidate",
        default=None,
        help="Generated implementation callable path: module:function. If omitted, use baselines/kernmorph/candidates/<task>/candidate.py.",
    )
    parser.add_argument(
        "--candidate-root",
        type=Path,
        default=baseline_candidate_root("kernmorph"),
        help="Root containing <task>/candidate.py files when --candidate is omitted.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=10, help="Benchmark warmup iterations.")
    parser.add_argument("--repeat", type=int, default=50, help="Benchmark timed iterations.")
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also benchmark torch.compile(reference) in benchmark mode. Enabled by default.",
    )
    parser.add_argument(
        "--torch-compile-mode",
        default="default",
        help="torch.compile mode for the reference baseline in benchmark mode.",
    )
    parser.add_argument("--output", default=None, help="Optional JSONL output path")
    parser.add_argument("--table-output", default=None, help="Optional markdown table for benchmark results.")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    task_names = resolve_items(args.tasks, list_tasks())
    model_names = resolve_items(args.models, sorted(load_models()))
    seq_lens = _resolve_seq_lens(args.seq_lens)
    runner = "run_correctness.py" if args.mode == "correctness" else "run_benchmark.py"
    runner_path = Path(__file__).resolve().parent / runner
    records: list[dict] = []
    return_code = 0

    for task in task_names:
        if args.mode == "benchmark" and not _task_reports_speedup(task):
            for model in model_names:
                for seq_len in seq_lens:
                    record = {
                        "status": "skipped",
                        "mode": args.mode,
                        "task": task,
                        "model": model,
                        "seq_len": seq_len,
                        "dtype": args.dtype,
                        "device": args.device,
                        "reason": "task does not report speedup",
                    }
                    records.append(record)
                    _write_record(record, args.output)
            continue

        candidate = args.candidate
        candidate_path = None
        if candidate is None:
            candidate, candidate_path = _default_candidate(task, args.candidate_root)
            if not candidate_path.is_file():
                for model in model_names:
                    for seq_len in seq_lens:
                        record = {
                            "status": "missing",
                            "mode": args.mode,
                            "task": task,
                            "candidate": candidate,
                            "candidate_path": _display_path(candidate_path),
                            "model": model,
                            "seq_len": seq_len,
                            "dtype": args.dtype,
                            "device": args.device,
                            "reason": "missing generated candidate",
                        }
                        records.append(record)
                        _write_record(record, args.output)
                continue
        for model in model_names:
            for seq_len in seq_lens:
                cmd = [
                    sys.executable,
                    str(runner_path),
                    "--task",
                    task,
                    "--model",
                    model,
                    "--seq-len",
                    str(seq_len),
                    "--dtype",
                    args.dtype,
                    "--device",
                    args.device,
                    "--seed",
                    str(args.seed),
                ]
                if args.allow_cpu:
                    cmd.append("--allow-cpu")
                cmd.extend(["--candidate", candidate])
                if args.mode == "benchmark":
                    cmd.extend(["--warmup", str(args.warmup), "--repeat", str(args.repeat)])
                    if not args.torch_compile:
                        cmd.append("--no-torch-compile")
                    if args.torch_compile_mode != "default":
                        cmd.extend(["--torch-compile-mode", args.torch_compile_mode])

                result = subprocess.run(cmd, cwd=ROOT, check=False, text=True, capture_output=True)
                if result.stderr:
                    print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")
                if result.stdout.strip():
                    try:
                        record = json.loads(result.stdout)
                    except json.JSONDecodeError:
                        record = {
                            "status": "error",
                            "mode": args.mode,
                            "task": task,
                            "candidate": candidate,
                            "model": model,
                            "seq_len": seq_len,
                            "dtype": args.dtype,
                            "device": args.device,
                            "reason": result.stdout.strip(),
                        }
                else:
                    record = {
                        "status": "error",
                        "mode": args.mode,
                        "task": task,
                        "candidate": candidate,
                        "model": model,
                        "seq_len": seq_len,
                        "dtype": args.dtype,
                        "device": args.device,
                        "reason": f"runner exited {result.returncode} without JSON output",
                    }
                record.setdefault("mode", args.mode)
                record.setdefault("status", "ok" if result.returncode == 0 else "error")
                records.append(record)
                _write_record(record, args.output)
                if result.returncode != 0:
                    return_code = result.returncode
                    if not args.continue_on_error:
                        _write_table(records, args.table_output)
                        return return_code
    _write_table(records, args.table_output)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
