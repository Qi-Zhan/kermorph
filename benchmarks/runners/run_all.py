#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.config import list_tasks, load_models, load_shape_config, resolve_items


def _default_candidate(task: str) -> tuple[str, Path]:
    path = ROOT / "generated" / "kernmorph" / task / "candidate.py"
    return f"generated.kernmorph.{task}.candidate:generated_kernel", path


def _write_record(record: dict, output_path: str | None) -> None:
    line = json.dumps(record, sort_keys=True)
    print(line, flush=True)
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep paper-style task/model/shape configurations.")
    parser.add_argument("--mode", choices=["correctness", "benchmark"], default="correctness")
    parser.add_argument("--tasks", nargs="+", default=["all"], help="Tasks to run; defaults to all tasks.")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seq-lens", nargs="+", type=int, default=None)
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument(
        "--candidate",
        default=None,
        help="Generated implementation callable path: module:function. If omitted, use generated/kernmorph/<task>/candidate.py.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", default=None, help="Optional JSONL output path")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    task_names = resolve_items(args.tasks, list_tasks())
    model_names = resolve_items(args.models, sorted(load_models()))
    seq_lens = args.seq_lens or [int(item) for item in load_shape_config()["seq_lens"]]
    runner = "run_correctness.py" if args.mode == "correctness" else "run_benchmark.py"
    runner_path = Path(__file__).resolve().parent / runner

    for task in task_names:
        candidate = args.candidate
        candidate_path = None
        if candidate is None:
            candidate, candidate_path = _default_candidate(task)
            if not candidate_path.is_file():
                for model in model_names:
                    for seq_len in seq_lens:
                        _write_record(
                            {
                                "status": "missing",
                                "mode": args.mode,
                                "task": task,
                                "candidate": candidate,
                                "candidate_path": str(candidate_path.relative_to(ROOT)),
                                "model": model,
                                "seq_len": seq_len,
                                "dtype": args.dtype,
                                "device": args.device,
                                "reason": "missing generated candidate",
                            },
                            args.output,
                        )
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
                if args.output:
                    cmd.extend(["--output", args.output])

                result = subprocess.run(cmd, cwd=ROOT)
                if result.returncode != 0 and not args.continue_on_error:
                    return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
