from __future__ import annotations

import importlib
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml


BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARK_ROOT.parent
CONFIG_ROOT = BENCHMARK_ROOT / "configs"
TASK_ROOT = BENCHMARK_ROOT / "tasks"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def load_models() -> dict[str, dict[str, Any]]:
    return load_yaml(CONFIG_ROOT / "paper_models.yaml")["models"]


def load_model_config(model: str) -> dict[str, Any]:
    models = load_models()
    if model not in models:
        raise KeyError(f"unknown model {model!r}; choices: {sorted(models)}")
    return dict(models[model])


def load_shape_config() -> dict[str, Any]:
    return load_yaml(CONFIG_ROOT / "paper_shapes.yaml")


def list_tasks() -> list[str]:
    return sorted(
        path.name
        for path in TASK_ROOT.iterdir()
        if path.is_dir() and (path / "spec.py").exists()
    )


def load_task_module(task: str, module_name: str) -> ModuleType:
    if task not in list_tasks():
        raise KeyError(f"unknown task {task!r}; choices: {list_tasks()}")
    return importlib.import_module(f"benchmarks.tasks.{task}.{module_name}")


def load_task_spec(task: str) -> dict[str, Any]:
    module = load_task_module(task, "spec")
    spec = deepcopy(getattr(module, "SPEC"))
    spec.setdefault("id", task)
    return spec


def resolve_items(items: list[str] | None, choices: list[str]) -> list[str]:
    if not items or items == ["all"]:
        return list(choices)
    unknown = sorted(set(items) - set(choices))
    if unknown:
        raise KeyError(f"unknown items {unknown}; choices: {choices}")
    return items
