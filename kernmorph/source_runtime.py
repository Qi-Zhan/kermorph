from __future__ import annotations

import importlib.util
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from kernmorph.source_ir import SourceProgram, parse_source_program
from kernmorph.triton import ValueCapture, interpret_callable_with_values


class SourceRuntimeCaptureError(RuntimeError):
    pass


@dataclass
class SourceRuntimeCaptureResult:
    """Result wrapper for executing source.py under the Triton interpreter."""

    capture: ValueCapture
    source_program: SourceProgram

    def summary(self) -> dict:
        names = Counter(snapshot.name for snapshot in self.capture.snapshots)
        functions = Counter(snapshot.fn_name for snapshot in self.capture.snapshots)
        values: dict[tuple[str, tuple[int, ...], str], int] = Counter(
            (
                snapshot.source_node_id,
                snapshot.shape,
                snapshot.dtype,
            )
            for snapshot in self.capture.snapshots
            if snapshot.source_node_id is not None
        )
        debug_by_node = {
            snapshot.source_node_id: snapshot
            for snapshot in self.capture.snapshots
            if snapshot.source_node_id is not None
        }
        return {
            "status": "available",
            "snapshots": len(self.capture.snapshots),
            "names": dict(sorted(names.items())),
            "functions": {str(key): value for key, value in sorted(functions.items(), key=lambda item: str(item[0]))},
            "values": [
                {
                    "source_node_id": source_node_id,
                    "debug": _snapshot_debug(debug_by_node[source_node_id]),
                    "shape": list(shape),
                    "dtype": dtype,
                    "count": count,
                }
                for (source_node_id, shape, dtype), count in sorted(values.items(), key=lambda item: str(item[0]))
            ],
        }


def capture_source_triton_values_for_task(
    task_dir: Path,
    example_inputs: tuple[Any, ...],
) -> SourceRuntimeCaptureResult:
    """Execute source.py's task-local entry point under the Triton interpreter."""
    source_path = Path(task_dir).resolve() / "source.py"
    source_program = parse_source_program(source_path)
    capture = _capture_source_entrypoint(source_path, example_inputs)
    _require_source_node_ids(capture)
    return SourceRuntimeCaptureResult(capture=capture, source_program=source_program)


def _capture_source_entrypoint(source_path: Path, example_inputs: tuple[Any, ...]) -> ValueCapture:
    """Run run_kernmorph_source under the Triton interpreter value recorder."""
    source_module = _load_source_module(source_path)
    entrypoint = getattr(source_module, "run_kernmorph_source", None)
    if entrypoint is None:
        raise SourceRuntimeCaptureError("source.py must define run_kernmorph_source(*task_inputs)")
    return interpret_callable_with_values(entrypoint, *example_inputs)


def _require_source_node_ids(capture: ValueCapture) -> None:
    for snapshot in capture.snapshots:
        if snapshot.source_node_id is None:
            location = f"{snapshot.fn_name}:{snapshot.line}" if snapshot.line is not None else str(snapshot.fn_name)
            raise SourceRuntimeCaptureError(
                f"Triton value capture missing SourceNodeId for {snapshot.name!r} at {location}"
            )


def _snapshot_debug(snapshot) -> dict[str, Any]:
    return {
        "assigned_name": snapshot.assigned_name,
        "fn_name": snapshot.fn_name,
        "line": snapshot.line,
        "source_expr_id": snapshot.source_expr_id,
    }


def _load_source_module(path: Path) -> ModuleType:
    if not path.is_file():
        raise SourceRuntimeCaptureError(f"missing source file: {path}")
    module_name = f"_kernmorph_source_{hashlib.sha1(str(path).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SourceRuntimeCaptureError(f"could not load source module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
