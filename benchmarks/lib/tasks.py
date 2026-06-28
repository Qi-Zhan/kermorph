from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

from benchmarks.lib.config import load_task_module


def load_reference(task: str) -> Callable:
    module = load_task_module(task, "reference")
    func = getattr(module, "reference")
    if not callable(func):
        raise TypeError(f"benchmarks.tasks.{task}.reference:reference is not callable")
    return func


def load_eager(task: str) -> Callable | None:
    try:
        module = load_task_module(task, "eager")
    except ModuleNotFoundError as exc:
        if exc.name == f"benchmarks.tasks.{task}.eager":
            return None
        raise
    func = getattr(module, "eager")
    if not callable(func):
        raise TypeError(f"benchmarks.tasks.{task}.eager:eager is not callable")
    return func


def load_inputs(task: str) -> Callable:
    module = load_task_module(task, "inputs")
    func = getattr(module, "make_inputs")
    if not callable(func):
        raise TypeError(f"benchmarks.tasks.{task}.inputs:make_inputs is not callable")
    return func


def load_metrics(task: str) -> ModuleType:
    return load_task_module(task, "metrics")
