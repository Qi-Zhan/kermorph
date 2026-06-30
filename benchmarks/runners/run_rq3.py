#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.config import TASK_ROOT, list_tasks, resolve_items  # noqa: E402
from benchmarks.runners.sweep import write_record  # noqa: E402
from kernmorph.pipeline import collect_synthesis_inputs_for_task  # noqa: E402
from kernmorph.synthesis import SynthesisConfig, synthesize_candidate_for_task  # noqa: E402


DOMAIN_TASKS = (
    "causal",
    "prefix_lm",
    "causal_blockwise_mask",
    "share_question_mask",
    "sliding_window",
    "global_sliding_window",
    "combo",
)
DOMAIN_ABLATIONS = (
    "full",
    "no_tile_domain_refinement",
    "no_union_split",
    "no_interval_canonicalization",
)
CAPABILITY_TASKS = (
    "quant_gemm_per_channel",
    "stencil_boundary_relu",
    "relative_position",
)
CAPABILITY_ABLATIONS = (
    "full",
    "no_composition",
    "no_scale_recovery",
    "no_shape_rank_filter",
)
SYNTHESIS_TASKS = (
    "causal",
    "prefix_lm",
    "causal_blockwise_mask",
    "share_question_mask",
    "sliding_window",
    "global_sliding_window",
    "combo",
    "softcap",
    "relative_position",
    "relu_attention",
    "sigmoid_attention",
    "matmul_bias_gelu",
    "quant_gemm_per_channel",
    "rmsnorm_residual_affine",
    "softmax_masked_log",
    "stencil_boundary_relu",
    "embedding_position_pool",
    "moe_grouped_gemm_gate",
)
SYNTHESIS_ABLATIONS = (
    "full",
    "insertion_only",
    "no_affine_index_binding",
    "no_external_dependency_binding",
    "no_composition",
)
EXPERIMENTS = ("domain", "capability", "synthesis")
ABLATIONS = tuple(dict.fromkeys((*DOMAIN_ABLATIONS, *CAPABILITY_ABLATIONS, *SYNTHESIS_ABLATIONS)))


def run_one(
    task: str,
    ablation: str,
    max_candidates: int,
    experiment: str,
    candidate_root: Path | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    task_dir = TASK_ROOT / task
    base = {
        "experiment": experiment,
        "task": task,
        "ablation": ablation,
        "max_candidates": max_candidates,
    }
    try:
        inputs = collect_synthesis_inputs_for_task(task_dir)
        synthesis = synthesize_candidate_for_task(
            inputs,
            config=SynthesisConfig(
                max_candidates=max_candidates,
                ablation=ablation,
                collect_stats=True,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - RQ3 records unavailable cases as data.
        return {
            **base,
            "status": "error",
            "time_s": time.perf_counter() - start,
            "reason": str(exc),
        }

    elapsed = time.perf_counter() - start
    summary = synthesis.summary()
    stats = dict(summary.get("stats") or {})
    record = {
        **base,
        "status": "available" if synthesis.status == "available" else synthesis.status,
        "time_s": elapsed,
        "attempts": len(synthesis.attempts),
        "verified_candidates": stats.get("verified_candidates", len(synthesis.attempts)),
        "accepted_rank": stats.get("accepted_rank"),
        "groups": stats.get("delta_groups", 0),
        "splice_options": stats.get("splice_options", 0),
        "rendered_candidates": stats.get("rendered_candidates", 0),
        "limit_reached": bool(stats.get("limit_reached", False)),
    }
    if synthesis.reason:
        record["reason"] = synthesis.reason
    if synthesis.candidate_source:
        patch = _accepted_patch(summary)
        record.update(_patch_quality(task_dir / "source.py", synthesis.candidate_source, patch))
        if candidate_root is not None:
            candidate_path = candidate_root / experiment / ablation / task / "candidate.py"
            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_path.write_text(synthesis.candidate_source, encoding="utf-8")
            record["candidate_path"] = str(candidate_path)
    return record


def _accepted_patch(summary: dict[str, Any]) -> dict[str, Any]:
    attempts = summary.get("attempts") or []
    for attempt in attempts:
        verification = attempt.get("verification", {})
        if verification.get("status") != "passed":
            continue
        candidate = attempt.get("candidate", {})
        metadata = candidate.get("metadata", {})
        patch = metadata.get("patch")
        return patch if isinstance(patch, dict) else {}
    return {}


def _patch_quality(source_path: Path, candidate_source: str, patch: dict[str, Any]) -> dict[str, Any]:
    source_text = source_path.read_text(encoding="utf-8")
    source_lines = source_text.splitlines()
    candidate_lines = candidate_source.splitlines()
    grouped = list(difflib.SequenceMatcher(None, source_lines, candidate_lines).get_grouped_opcodes(n=0))
    changed_lines = 0
    for group in grouped:
        for tag, _i1, _i2, j1, j2 in group:
            if tag != "equal":
                changed_lines += j2 - j1

    patch_splices = patch.get("splices") or []
    patch_helpers = patch.get("helper_functions") or []
    patch_args = patch.get("kernel_arguments") or []
    patch_refinements = patch.get("loop_refinements") or []
    loop_intervals = sum(len(refinement.get("intervals") or []) for refinement in patch_refinements)
    ast_helpers = _helper_count(source_text, candidate_source)
    ast_new_args = _new_generated_kernel_args(source_text, candidate_source)
    return {
        "changed_lines": changed_lines,
        "changed_hunks": len(grouped),
        "splice_sites": len(patch_splices),
        "accepted_splices": len(patch_splices),
        "helpers": max(len(patch_helpers), ast_helpers),
        "new_args": max(len(patch_args), ast_new_args),
        "loop_refinements": len(patch_refinements),
        "loop_intervals": loop_intervals,
        "split_loop_refinements": sum(1 for refinement in patch_refinements if len(refinement.get("intervals") or []) > 1),
    }


def _helper_count(source_text: str, candidate_source: str) -> int:
    source_functions = _top_level_function_names(source_text)
    candidate_functions = _top_level_function_names(candidate_source)
    return len([name for name in candidate_functions - source_functions if name != "generated_kernel"])


def _new_generated_kernel_args(source_text: str, candidate_source: str) -> int:
    source_args = _function_args(source_text, "run_kernmorph_source")
    candidate_args = _function_args(candidate_source, "generated_kernel")
    if source_args is None or candidate_args is None:
        return 0
    return max(0, len(candidate_args) - len(source_args))


def _top_level_function_names(source: str) -> set[str]:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return set()
    return {node.name for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _function_args(source: str, name: str) -> list[str] | None:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return None
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return [arg.arg for arg in node.args.args]
    return None


def run_sweep(args) -> list[dict[str, Any]]:
    experiments = _resolve_experiments(args.experiments)
    records: list[dict[str, Any]] = []
    for experiment in experiments:
        tasks = _resolve_tasks(args.tasks, experiment)
        ablations = _resolve_ablations(args.ablations, experiment)
        for task in tasks:
            for ablation in ablations:
                if args.case_timeout_seconds and args.case_timeout_seconds > 0:
                    record = _run_one_subprocess(args, task, ablation, experiment)
                else:
                    record = run_one(task, ablation, args.max_candidates, experiment, args.candidate_root)
                records.append(record)
                write_record(record, args.output)
                if record.get("status") != "available" and not args.continue_on_error:
                    return records
    return records


def _resolve_experiments(items: list[str]) -> list[str]:
    if items == ["all"]:
        return list(EXPERIMENTS)
    return resolve_items(items, list(EXPERIMENTS))


def _resolve_tasks(items: list[str], experiment: str) -> list[str]:
    if items == ["rq3"]:
        if experiment == "domain":
            return list(DOMAIN_TASKS)
        if experiment == "capability":
            return list(CAPABILITY_TASKS)
        return list(SYNTHESIS_TASKS)
    return resolve_items(items, list_tasks())


def _resolve_ablations(items: list[str], experiment: str) -> list[str]:
    if items == ["rq3"]:
        if experiment == "domain":
            return list(DOMAIN_ABLATIONS)
        if experiment == "capability":
            return list(CAPABILITY_ABLATIONS)
        return list(SYNTHESIS_ABLATIONS)
    return resolve_items(items, list(ABLATIONS))


def _run_one_subprocess(args, task: str, ablation: str, experiment: str) -> dict[str, Any]:
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="rq3_case_", suffix=".jsonl", dir=output_dir, delete=False) as handle:
        tmp_output = Path(handle.name)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--experiments",
        experiment,
        "--tasks",
        task,
        "--ablations",
        ablation,
        "--max-candidates",
        str(args.max_candidates),
        "--output",
        str(tmp_output),
        "--case-timeout-seconds",
        "0",
        "--continue-on-error",
    ]
    if args.candidate_root is not None:
        command.extend(["--candidate-root", str(args.candidate_root)])
    start = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        _stdout, stderr = process.communicate(timeout=args.case_timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        try:
            _stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            _stdout, stderr = process.communicate()

    try:
        if tmp_output.exists():
            rows = [json.loads(line) for line in tmp_output.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            rows = []
    finally:
        tmp_output.unlink(missing_ok=True)
    if rows:
        return rows[-1]
    if timed_out:
        return {
            "experiment": experiment,
            "task": task,
            "ablation": ablation,
            "max_candidates": args.max_candidates,
            "status": "timeout",
            "time_s": time.perf_counter() - start,
            "reason": f"case timeout after {args.case_timeout_seconds:g}s",
        }
    return {
        "experiment": experiment,
        "task": task,
        "ablation": ablation,
        "max_candidates": args.max_candidates,
        "status": "error",
        "time_s": time.perf_counter() - start,
        "reason": (stderr or "case subprocess failed without writing a record")[:4000],
    }


def _markdown_table(records: list[dict[str, Any]]) -> str:
    columns = [
        "experiment",
        "task",
        "ablation",
        "status",
        "time_s",
        "verified_candidates",
        "accepted_rank",
        "groups",
        "splice_options",
        "changed_lines",
        "changed_hunks",
        "splice_sites",
        "helpers",
        "new_args",
        "loop_refinements",
        "loop_intervals",
        "split_loop_refinements",
        "candidate_path",
        "reason",
    ]
    rows = [columns, ["---"] * len(columns)]
    for record in records:
        rows.append([_format_cell(record.get(column)) for column in columns])
    widths = [max(len(row[index]) for row in rows) for index in range(len(columns))]
    return "\n".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    )


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value).replace("\n", " ")
    return text[:160]


def write_table(records: list[dict[str, Any]], output_path: str | None) -> None:
    if not output_path:
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_markdown_table(records) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ3 synthesis ablation and patch-quality experiments.")
    parser.add_argument("--experiments", nargs="+", default=["all"], help="Experiment groups: all, domain, capability, synthesis.")
    parser.add_argument("--tasks", nargs="+", default=["rq3"], help="Task names, all, or rq3 for the curated RQ3 task set.")
    parser.add_argument("--ablations", nargs="+", default=["rq3"], help="Ablation names, all, or rq3 for each experiment group.")
    parser.add_argument("--max-candidates", type=int, default=64)
    parser.add_argument("--output", default="results/rq3_synthesis.jsonl")
    parser.add_argument("--table-output", default=None)
    parser.add_argument("--candidate-root", type=Path, default=None, help="Optional root for generated candidates by experiment/ablation/task.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--case-timeout-seconds",
        type=float,
        default=0.0,
        help="Optional wall-clock timeout per task/ablation case. A timed-out case is recorded and the sweep continues.",
    )
    args = parser.parse_args()

    records = run_sweep(args)
    write_table(records, args.table_output)
    return 0 if all(record.get("status") == "available" for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
