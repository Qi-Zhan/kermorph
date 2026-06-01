from __future__ import annotations

from pathlib import Path

from benchmarks.lib.config import TASK_ROOT


def resolve_task_dir(task: str, tasks_root: Path = TASK_ROOT) -> Path:
    tasks_root = Path(tasks_root).resolve()
    task_dir = (tasks_root / task).resolve()
    try:
        task_dir.relative_to(tasks_root)
    except ValueError as exc:
        raise ValueError(f"task must resolve under {tasks_root}: {task}") from exc
    if not task_dir.is_dir():
        raise KeyError(f"unknown task {task!r}")
    return task_dir
