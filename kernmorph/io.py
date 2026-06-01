from __future__ import annotations

from pathlib import Path


METHOD_INPUT_FILES = ("source.py", "source_reference.py", "reference.py", "inputs.py")
NON_INPUT_FILES = ("spec.py", "metrics.py")


def read_method_inputs(task_dir: Path) -> dict[str, str]:
    task_dir = Path(task_dir).resolve()
    if not task_dir.is_dir():
        raise FileNotFoundError(f"task directory does not exist: {task_dir}")

    missing = [filename for filename in METHOD_INPUT_FILES if not (task_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"{task_dir} is missing method inputs: {missing}")

    return {filename: (task_dir / filename).read_text(encoding="utf-8") for filename in METHOD_INPUT_FILES}
