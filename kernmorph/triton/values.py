from __future__ import annotations

import inspect
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ExecutionContext:
    """Current interpreted Triton program instance."""

    grid: tuple[int, int, int] | None = None
    program_id: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class ValueSnapshot:
    """Copied value assigned inside an interpreted Triton function."""

    source_node_id: str | None
    source_expr_id: str | None
    assigned_name: str | None
    fn_name: str | None
    filename: str | None
    line: int | None
    name: str
    # Which program instance produced this tile/scalar.
    program_id: tuple[int, int, int] | None
    grid: tuple[int, int, int] | None
    # Scalar locals such as loop indices and constexprs captured near assignment.
    loop_vars: dict[str, Any]
    shape: tuple[int, ...]
    dtype: str
    # Numpy/scalar copy of the runtime value.
    value: Any


@dataclass
class ValueCapture:
    """All Triton assignment snapshots collected during one interpreted launch."""

    snapshots: list[ValueSnapshot] = field(default_factory=list)
    # ContextVar token used to restore the previous active capture.
    _token: Any = field(default=None, repr=False, compare=False)

    def by_name(self, name: str) -> list[ValueSnapshot]:
        return [snapshot for snapshot in self.snapshots if snapshot.name == name]

    def by_function(self, fn_name: str) -> list[ValueSnapshot]:
        return [snapshot for snapshot in self.snapshots if snapshot.fn_name == fn_name]


_CURRENT_CAPTURE: ContextVar[ValueCapture | None] = ContextVar("kernmorph_value_capture", default=None)
_EXECUTION_CONTEXT: ContextVar[ExecutionContext] = ContextVar(
    "kernmorph_triton_execution_context",
    default=ExecutionContext(),
)


def start_capture() -> ValueCapture:
    capture = ValueCapture()
    capture._token = _CURRENT_CAPTURE.set(capture)
    return capture


def stop_capture(capture: ValueCapture | None = None) -> ValueCapture | None:
    active = capture or _CURRENT_CAPTURE.get()
    if active is not None and active._token is not None:
        _CURRENT_CAPTURE.reset(active._token)
        active._token = None
    return active


def current_capture() -> ValueCapture | None:
    return _CURRENT_CAPTURE.get()


def set_execution_context(
    grid: tuple[int, int, int] | None = None,
    program_id: tuple[int, int, int] | None = None,
) -> None:
    previous = _EXECUTION_CONTEXT.get()
    _EXECUTION_CONTEXT.set(
        ExecutionContext(
            grid=grid if grid is not None else previous.grid,
            program_id=program_id if program_id is not None else previous.program_id,
        )
    )


def clear_execution_context() -> None:
    _EXECUTION_CONTEXT.set(ExecutionContext())


def capture_value(
    name: str,
    value: Any,
    line: int | None = None,
    fn_name: str | None = None,
    filename: str | None = None,
    source_node_id: str | None = None,
    source_expr_id: str | None = None,
    assigned_name: str | None = None,
) -> None:
    """Copy one interpreter assignment into the active capture, if any."""
    capture = current_capture()
    if capture is None:
        return

    copied = _copy_runtime_value(value)
    if copied is None:
        return

    context = _EXECUTION_CONTEXT.get()
    snapshot = ValueSnapshot(
        source_node_id=source_node_id,
        source_expr_id=source_expr_id,
        assigned_name=assigned_name or name,
        fn_name=fn_name,
        filename=filename,
        line=line,
        name=name,
        program_id=context.program_id,
        grid=context.grid,
        loop_vars=_scalar_locals_from_caller(),
        shape=_value_shape(copied),
        dtype=_value_dtype(value, copied),
        value=copied,
    )
    capture.snapshots.append(snapshot)


def _copy_runtime_value(value: Any) -> Any | None:
    if hasattr(value, "handle") and hasattr(value.handle, "data"):
        return value.handle.data.copy()
    if hasattr(value, "data") and isinstance(value.data, np.ndarray):
        return value.data.copy()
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
    if hasattr(original, "dtype"):
        return str(original.dtype)
    if isinstance(copied, np.ndarray):
        return str(copied.dtype)
    return type(copied).__name__


def _scalar_locals_from_caller() -> dict[str, Any]:
    frame = inspect.currentframe()
    if frame is None:
        return {}
    caller = frame.f_back
    if caller is not None:
        caller = caller.f_back
    if caller is None:
        return {}
    return {
        name: scalar
        for name, value in caller.f_locals.items()
        if (scalar := _scalar_value(value)) is not None
    }


def _scalar_value(value: Any) -> Any | None:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (bool, int, float, str)):
        return value
    constexpr_value = getattr(value, "value", None)
    if isinstance(constexpr_value, (bool, int, float, str)):
        return constexpr_value
    if hasattr(value, "handle") and hasattr(value.handle, "data"):
        data = value.handle.data
        if isinstance(data, np.ndarray) and data.size == 1:
            return data.reshape(-1)[0].item()
    return None
