from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from benchmarks.lib.config import TASK_ROOT
from kernmorph.engine import KernMorph
from kernmorph.tasks import resolve_task_dir


def _print_json(record: dict) -> None:
    print(json.dumps(record, indent=2, sort_keys=True))


def generate(args) -> int:
    task_dir = resolve_task_dir(args.task, args.tasks_root)
    method = KernMorph()
    result = method.generate(
        task_dir=task_dir,
        output_dir=args.output_dir,
        function_name=args.function_name,
        force=args.force,
    )
    visualization = _write_overlay_visualization(method, task_dir, args)
    if visualization:
        result["overlay_visualization"] = visualization
    if not args.print_overlay_dot:
        _print_json(result)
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
        default=Path("generated/kernmorph"),
        help="Output directory for generated candidates.",
    )
    parser.add_argument("--function-name", default="generated_kernel")
    parser.add_argument("--force", action="store_true")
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
