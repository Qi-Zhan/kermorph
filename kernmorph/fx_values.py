from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.fx import Interpreter


@dataclass(frozen=True)
class FxValueSnapshot:
    """Copied value produced by one FX node during interpreter execution."""

    node_name: str
    op: str
    target: str
    shape: tuple[int, ...]
    dtype: str
    # Numpy/scalar copy, never a live tensor. This keeps later matching side-effect free.
    value: Any


@dataclass
class FxValueCapture:
    """All value snapshots from one FX GraphModule run."""

    snapshots: list[FxValueSnapshot] = field(default_factory=list)

    def by_name(self, node_name: str) -> list[FxValueSnapshot]:
        return [snapshot for snapshot in self.snapshots if snapshot.node_name == node_name]

    def summary(self) -> dict:
        names = Counter(snapshot.node_name for snapshot in self.snapshots)
        values = {}
        for snapshot in self.snapshots:
            values[snapshot.node_name] = {
                "op": snapshot.op,
                "target": snapshot.target,
                "shape": list(snapshot.shape),
                "dtype": snapshot.dtype,
            }
        return {
            "status": "available",
            "snapshots": len(self.snapshots),
            "names": dict(sorted(names.items())),
            "values": values,
        }


def capture_fx_values(graph_module: Any, example_inputs: tuple[Any, ...]) -> FxValueCapture:
    tensor_args = tuple(value for value in example_inputs if torch.is_tensor(value))
    interpreter = _ValueCapturingInterpreter(graph_module)
    with torch.no_grad():
        interpreter.run(*tensor_args)
    return interpreter.capture


class _ValueCapturingInterpreter(Interpreter):
    def __init__(self, graph_module: Any):
        super().__init__(graph_module)
        self.capture = FxValueCapture()

    def run_node(self, node):  # noqa: ANN001 - torch.fx signature
        result = super().run_node(node)
        copied = _copy_value(result)
        if copied is not None:
            self.capture.snapshots.append(
                FxValueSnapshot(
                    node_name=str(node.name),
                    op=str(node.op),
                    target=_target_name(node.target),
                    shape=_value_shape(copied),
                    dtype=_value_dtype(result, copied),
                    value=copied,
                )
            )
        return result


def _copy_value(value: Any) -> Any | None:
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        try:
            return tensor.numpy().copy()
        except TypeError:
            return tensor.float().numpy().copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bool, int, float, str)):
        return value
    return None


def _value_shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, np.ndarray):
        return tuple(int(dim) for dim in value.shape)
    return ()


def _value_dtype(original: Any, copied: Any) -> str:
    if torch.is_tensor(original):
        return str(original.dtype)
    if isinstance(copied, np.ndarray):
        return str(copied.dtype)
    return type(copied).__name__


def _target_name(target: Any) -> str:
    if hasattr(target, "_name"):
        try:
            return str(target._name)
        except TypeError:
            pass
    if hasattr(target, "__module__") and hasattr(target, "__name__"):
        return f"{target.__module__}.{target.__name__}"
    return str(target)
