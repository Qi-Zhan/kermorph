from __future__ import annotations

import hashlib
import importlib.util
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import torch

from kernmorph.graph_diff import OverlayGraph, diff_fx_graphs


DEFAULT_EXAMPLE_MODEL = {
    "q_heads": 2,
    "kv_heads": 2,
    "head_dim": 16,
    "attention": "MHA",
}


class TaskGraphExportError(RuntimeError):
    """Raised when a task cannot be exported to FX from method inputs alone."""


@dataclass(frozen=True)
class TaskFxGraphs:
    """FX exports for one benchmark task under a single input sample."""

    source_graph_module: Any
    target_graph_module: Any
    # Full task input tuple, including non-tensor params that torch.export does
    # not see directly but references still close over through the adapter.
    example_inputs: tuple[Any, ...]
    # Number of top-level tensor inputs passed to the exported GraphModules.
    tensor_arg_count: int


def export_task_graphs(
    task_dir: Path,
    device: str = "cpu",
    dtype: str = "fp32",
    seed: int = 17,
    seq_len: int = 8,
    model: dict[str, Any] | None = None,
    example_inputs: tuple[Any, ...] | None = None,
) -> TaskFxGraphs:
    """Load task-local references and export both to FX from the same inputs."""
    task_dir = Path(task_dir).resolve()
    source_fn = _load_callable(task_dir / "source_reference.py", "source_reference")
    target_fn = _load_callable(task_dir / "reference.py", "reference")
    if example_inputs is None:
        example_inputs = make_example_inputs(
            task_dir,
            device=device,
            dtype=dtype,
            seed=seed,
            seq_len=seq_len,
            model=model,
        )

    source_graph = export_function_to_fx(source_fn, example_inputs, name="source_reference")
    target_graph = export_function_to_fx(target_fn, example_inputs, name="reference")
    tensor_arg_count = sum(1 for value in example_inputs if torch.is_tensor(value))
    return TaskFxGraphs(
        source_graph_module=source_graph,
        target_graph_module=target_graph,
        example_inputs=example_inputs,
        tensor_arg_count=tensor_arg_count,
    )


def diff_task_fx_graphs(
    task_dir: Path,
    device: str = "cpu",
    dtype: str = "fp32",
    seed: int = 17,
    seq_len: int = 8,
    model: dict[str, Any] | None = None,
    example_inputs: tuple[Any, ...] | None = None,
) -> OverlayGraph:
    """Convenience wrapper for the common export-then-overlay path."""
    graphs = export_task_graphs(
        task_dir,
        device=device,
        dtype=dtype,
        seed=seed,
        seq_len=seq_len,
        model=model,
        example_inputs=example_inputs,
    )
    return diff_fx_graphs(graphs.source_graph_module, graphs.target_graph_module)


def make_example_inputs(
    task_dir: Path,
    device: str = "cpu",
    dtype: str = "fp32",
    seed: int = 17,
    seq_len: int = 8,
    model: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    """Build example inputs without reading spec.py or other evaluation files."""
    inputs_module = _load_module(Path(task_dir).resolve() / "inputs.py")
    if hasattr(inputs_module, "make_kernmorph_inputs"):
        result = _call_with_supported_kwargs(
            getattr(inputs_module, "make_kernmorph_inputs"),
            {
                "device": device,
                "dtype": dtype,
                "seed": seed,
                "seq_len": seq_len,
                "model": model,
            },
        )
        return _normalize_inputs(result, "make_kernmorph_inputs")

    if hasattr(inputs_module, "make_inputs"):
        try:
            result = getattr(inputs_module, "make_inputs")(
                {},
                model or dict(DEFAULT_EXAMPLE_MODEL),
                seq_len,
                dtype,
                device,
                seed,
            )
        except Exception as exc:  # noqa: BLE001 - preserve task-local failure context.
            raise TaskGraphExportError(
                "inputs.py does not define make_kernmorph_inputs, and legacy "
                "make_inputs could not run without spec.py. Add a task-local "
                "make_kernmorph_inputs hook to sample method inputs without "
                "reading spec.py."
            ) from exc
        return _normalize_inputs(result, "make_inputs")

    raise TaskGraphExportError(
        f"{Path(task_dir).resolve() / 'inputs.py'} must define make_kernmorph_inputs or make_inputs"
    )


def export_function_to_fx(
    fn: Callable[..., Any],
    example_inputs: tuple[Any, ...],
    name: str,
) -> Any:
    """Trace a task function while keeping non-tensor task inputs fixed."""
    tensor_args = tuple(value for value in example_inputs if torch.is_tensor(value))
    if not tensor_args:
        raise TaskGraphExportError(f"{name} has no top-level tensor inputs to export")

    module = _TaskFunctionModule(fn, example_inputs).eval()
    try:
        with torch.no_grad():
            return torch.export.export(module, tensor_args, strict=False).graph_module
    except Exception as exc:  # noqa: BLE001 - torch.export raises several internal exception types.
        raise TaskGraphExportError(f"failed to export {name} with torch.export") from exc


class _TaskFunctionModule(torch.nn.Module):
    """Adapter that lets torch.export see only tensor arguments."""

    def __init__(self, fn: Callable[..., Any], example_inputs: tuple[Any, ...]):
        super().__init__()
        self._fn = fn
        self._fixed_args = tuple(example_inputs)
        self._tensor_positions = [
            index for index, value in enumerate(example_inputs) if torch.is_tensor(value)
        ]

    def forward(self, *tensor_args):
        args = list(self._fixed_args)
        for position, value in zip(self._tensor_positions, tensor_args, strict=True):
            args[position] = value
        return self._fn(*args)


def _load_callable(path: Path, function_name: str) -> Callable[..., Any]:
    module = _load_module(path)
    try:
        fn = getattr(module, function_name)
    except AttributeError as exc:
        raise TaskGraphExportError(f"{path} must define {function_name}()") from exc
    if not callable(fn):
        raise TaskGraphExportError(f"{path}:{function_name} is not callable")
    return fn


def _load_module(path: Path) -> ModuleType:
    if not path.is_file():
        raise TaskGraphExportError(f"missing task file: {path}")

    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_kernmorph_task_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise TaskGraphExportError(f"could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - import errors should retain original cause.
        raise TaskGraphExportError(f"failed to import {path}") from exc
    return module


def _call_with_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    signature = inspect.signature(fn)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return fn(**kwargs)
    supported = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return fn(**supported)


def _normalize_inputs(value: Any, producer: str) -> tuple[Any, ...]:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise TaskGraphExportError(f"{producer} must return a tuple or list of task inputs")
