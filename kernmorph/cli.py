from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from benchmarks.lib.baselines import baseline_candidate_root, baseline_generation_result_root
from benchmarks.lib.config import TASK_ROOT
from kernmorph.pipeline import KernMorph, SynthesisUnavailableError
from kernmorph.synthesis import SynthesisConfig
from kernmorph.tasks import resolve_task_dir


def generate(args) -> int:
    task_dir = resolve_task_dir(args.task, args.tasks_root)
    json_output = args.json_output or _default_json_output(args.output_dir, task_dir.name)
    method = KernMorph()
    if args.summary_only:
        _write_evidence_summary(method, task_dir, args, default_print=True)
        return 0

    evidence_summary = _write_evidence_summary(method, task_dir, args)

    try:
        result = method.generate(
            task_dir=task_dir,
            output_dir=args.output_dir,
            function_name=args.function_name,
            force=args.force,
            synthesis_config=SynthesisConfig(
                assume_finite_math=getattr(
                    args, "assume_finite_math", SynthesisConfig().assume_finite_math
                )
            ),
        )
    except FileExistsError as exc:
        _write_json_output(json_output, {"status": "error", "reason": str(exc)})
        print(f"error: {exc}", file=sys.stderr)
        print("hint: pass --force to overwrite, or use --summary-only to inspect evidence.", file=sys.stderr)
        return 2
    except SynthesisUnavailableError as exc:
        pipeline = getattr(exc, "pipeline", None)
        error_record = {"status": "error", "reason": str(exc)}
        if pipeline is not None:
            error_record["pipeline"] = pipeline
        _write_json_output(json_output, error_record)
        print(f"error: {exc}", file=sys.stderr)
        return 1

    visualization = _write_overlay_visualization(method, task_dir, args)
    if visualization:
        result["overlay_visualization"] = visualization
    if evidence_summary:
        result["evidence_summary"] = evidence_summary
    _write_json_output(json_output, result)
    if not (args.print_overlay_dot or args.print_evidence_summary):
        print(f"output {result['candidate_path']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a KernMorph candidate package.")
    parser.add_argument("--task", required=True, help="Task directory name under benchmarks/tasks.")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=TASK_ROOT,
        help="Directory containing benchmark task subdirectories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=baseline_candidate_root("kernmorph"),
        help="Output directory for generated candidates.",
    )
    parser.add_argument("--function-name", default="generated_kernel")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--assume-finite-math", action=argparse.BooleanOptionalAction,
        default=SynthesisConfig().assume_finite_math,
        help=("Enable zero-contribution loop elision (default: enabled); "
              "requires finite operands/intermediates and unobservable signed zero. "
              "Use --no-assume-finite-math to disable this analysis only."),
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print collected synthesis evidence without writing a generated candidate.",
    )
    parser.add_argument(
        "--print-evidence-summary",
        action="store_true",
        help="Print a human-readable synthesis evidence summary.",
    )
    parser.add_argument(
        "--evidence-summary",
        type=Path,
        help="Write a human-readable synthesis evidence summary.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Write the full generation result JSON to this path.",
    )
    parser.add_argument(
        "--print-overlay-dot",
        action="store_true",
        help="Print the inferred overlay graph as Graphviz DOT instead of printing the JSON result.",
    )
    parser.add_argument(
        "--overlay-dot",
        type=Path,
        help="Write the inferred overlay graph as Graphviz DOT.",
    )
    parser.add_argument(
        "--overlay-svg",
        type=Path,
        help="Render the inferred overlay graph to SVG using the Graphviz dot executable.",
    )
    parser.add_argument(
        "--overlay-name",
        help="DOT graph name for overlay visualization. Defaults to <task>_overlay.",
    )
    parser.add_argument(
        "--overlay-detail",
        choices=("compact", "fx"),
        default="compact",
        help="Overlay label detail. compact keeps the delta readable; fx includes users and tensor metadata.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return generate(args)


def _default_json_output(output_dir: Path, task: str) -> Path | None:
    if Path(output_dir).resolve() != baseline_candidate_root("kernmorph").resolve():
        return None
    return baseline_generation_result_root("kernmorph") / task / "result.json"


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if not isinstance(value, (str, int, float, bool, type(None), dict, list, tuple)):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _write_json_output(path: Path | None, record: dict) -> None:
    if path is None:
        return
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(record), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_overlay_visualization(method: KernMorph, task_dir: Path, args) -> dict | None:
    if not (args.print_overlay_dot or args.overlay_dot or args.overlay_svg):
        return None

    name = args.overlay_name or f"{task_dir.name}_overlay"
    dot = method.infer_graph_delta_for_task(task_dir).to_dot(name=name, detail=args.overlay_detail)
    result: dict[str, str | bool] = {"name": name, "detail": args.overlay_detail}

    if args.overlay_dot:
        dot_path = Path(args.overlay_dot).resolve()
        dot_path.parent.mkdir(parents=True, exist_ok=True)
        dot_path.write_text(dot, encoding="utf-8")
        result["dot_path"] = str(dot_path)

    if args.overlay_svg:
        svg_path = Path(args.overlay_svg).resolve()
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        _render_svg(dot, svg_path)
        result["svg_path"] = str(svg_path)

    if args.print_overlay_dot:
        print(dot, end="")
        result["printed_dot"] = True

    return result


def _write_evidence_summary(method: KernMorph, task_dir: Path, args, default_print: bool = False) -> dict | None:
    if not (default_print or args.print_evidence_summary or args.evidence_summary):
        return None

    text = method.collect_pipeline_evidence_for_task(task_dir).to_text()
    result: dict[str, str | bool] = {}

    if args.evidence_summary:
        summary_path = Path(args.evidence_summary).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text, encoding="utf-8")
        result["path"] = str(summary_path)

    should_print = args.print_evidence_summary or (default_print and not args.evidence_summary)
    if should_print:
        print(text, end="")
        result["printed"] = True

    return result


def _render_svg(dot: str, svg_path: Path) -> None:
    if shutil.which("dot") is None:
        raise RuntimeError("Graphviz dot executable is required for --overlay-svg")
    completed = subprocess.run(
        ["dot", "-Tsvg"],
        input=dot,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"dot failed while rendering overlay SVG: {completed.stderr.strip()}")
    svg_path.write_text(completed.stdout, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
