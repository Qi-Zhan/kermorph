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

from benchmarks.lib.baselines import baseline_candidate_root  # noqa: E402
from benchmarks.lib.config import list_tasks, load_models, load_shape_config, resolve_items  # noqa: E402
from benchmarks.runners.run_baselines import _markdown_table, _write_record  # noqa: E402


def _resolve_seq_lens(items: list[str] | None) -> list[int]:
    if not items or items == ["all"]:
        return [int(item) for item in load_shape_config()["seq_lens"]]
    return [int(item) for item in items]


def _write_table(records: list[dict[str, Any]], table_output: str | None) -> None:
    if not table_output:
        return
    output = Path(table_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_markdown_table(records) + "\n", encoding="utf-8")


def _parse_runner_stdout(stdout: str, fallback: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            records.append({**fallback, "status": "error", "reason": line.strip()})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep baseline benchmarks across tasks, models, and sequence lengths.")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="Tasks to run; defaults to all tasks.")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seq-lens", nargs="+", default=None)
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["pytorch_eager", "torch_compile", "flex_attention", "qimeng_attention", "vanilla_llm", "kernmorph"],
    )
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
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    task_names = resolve_items(args.tasks, list_tasks())
    model_names = resolve_items(args.models, sorted(load_models()))
    seq_lens = _resolve_seq_lens(args.seq_lens)
    runner_path = Path(__file__).resolve().parent / "run_baselines.py"
    records: list[dict[str, Any]] = []
    return_code = 0

    for task in task_names:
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
                    "--warmup",
                    str(args.warmup),
                    "--repeat",
                    str(args.repeat),
                    "--torch-compile-mode",
                    args.torch_compile_mode,
                    "--kernmorph-root",
                    str(args.kernmorph_root),
                    "--expert-root",
                    str(args.expert_root),
                    "--flex-attention-root",
                    str(args.flex_attention_root),
                    "--qimeng-attention-root",
                    str(args.qimeng_attention_root),
                    "--qimeng-attention-provider",
                    args.qimeng_attention_provider,
                    "--vanilla-llm-root",
                    str(args.vanilla_llm_root),
                    "--vanilla-llm-provider",
                    args.vanilla_llm_provider,
                    "--react-llm-root",
                    str(args.react_llm_root),
                    "--react-llm-provider",
                    args.react_llm_provider,
                    "--best-of-k",
                    str(args.best_of_k),
                    "--baselines",
                    *args.baselines,
                ]
                if args.allow_cpu:
                    cmd.append("--allow-cpu")

                result = subprocess.run(cmd, cwd=ROOT, check=False, text=True, capture_output=True)
                if result.stderr:
                    print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")
                fallback = {
                    "task": task,
                    "model": model,
                    "seq_len": seq_len,
                    "dtype": args.dtype,
                    "device": args.device,
                }
                parsed_records = _parse_runner_stdout(result.stdout, fallback)
                if not parsed_records:
                    parsed_records = [
                        {
                            **fallback,
                            "status": "error",
                            "reason": f"run_baselines.py exited {result.returncode} without JSON output",
                        }
                    ]
                for record in parsed_records:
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
