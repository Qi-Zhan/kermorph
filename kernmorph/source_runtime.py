from __future__ import annotations

import importlib.util
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from kernmorph.triton import ValueCapture, interpret_callable_with_values


class SourceRuntimeCaptureError(RuntimeError):
    pass


@dataclass
class SourceRuntimeCaptureResult:
    """Result wrapper for executing source.py under the Triton interpreter."""

    capture: ValueCapture

    def summary(self) -> dict:
        names = Counter(snapshot.name for snapshot in self.capture.snapshots)
        functions = Counter(snapshot.fn_name for snapshot in self.capture.snapshots)
        values: dict[tuple[str | None, str, int | None, tuple[int, ...], str], int] = Counter(
            (
                snapshot.fn_name,
                snapshot.name,
                snapshot.line,
                snapshot.shape,
                snapshot.dtype,
            )
            for snapshot in self.capture.snapshots
        )
        return {
            "status": "available",
            "snapshots": len(self.capture.snapshots),
            "names": dict(sorted(names.items())),
            "functions": {str(key): value for key, value in sorted(functions.items(), key=lambda item: str(item[0]))},
            "values": [
                {
                    "fn": fn_name,
                    "name": name,
                    "line": line,
                    "shape": list(shape),
                    "dtype": dtype,
                    "count": count,
                }
                for (fn_name, name, line, shape, dtype), count in sorted(values.items(), key=lambda item: str(item[0]))
            ],
        }


def capture_source_triton_values_for_task(
    task_dir: Path,
    example_inputs: tuple[Any, ...],
) -> SourceRuntimeCaptureResult:
    """Execute source.py's task-local entry point under the Triton interpreter."""
    return SourceRuntimeCaptureResult(capture=_capture_source_entrypoint(task_dir, example_inputs))


def _capture_source_entrypoint(task_dir: Path, example_inputs: tuple[Any, ...]) -> ValueCapture:
    """Run run_kernmorph_source under the Triton interpreter value recorder."""
    source_module = _load_source_module(Path(task_dir).resolve() / "source.py")
    entrypoint = getattr(source_module, "run_kernmorph_source", None)
    if entrypoint is None:
        raise SourceRuntimeCaptureError("source.py must define run_kernmorph_source(*task_inputs)")
    return interpret_callable_with_values(entrypoint, *example_inputs)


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
