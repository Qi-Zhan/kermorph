from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import Any, Iterator

from triton.runtime.autotuner import Autotuner, Heuristics
from triton.runtime.jit import JITFunction

from kernmorph.triton.interpreter import InterpretedFunction
from kernmorph.triton.values import start_capture, stop_capture


_TRITON_KERNEL_TYPES = (JITFunction, Autotuner, Heuristics)


class KernelUnwrapError(TypeError):
    pass


def unwrap_python_kernel(kernel: Any):
    """Return the original Python function under Triton jit/autotune wrappers."""
    obj = kernel
    seen: set[int] = set()
    while not inspect.isfunction(obj):
        obj_id = id(obj)
        if obj_id in seen:
            break
        seen.add(obj_id)

        base_fn = getattr(obj, "base_fn", None)
        if inspect.isfunction(base_fn):
            return base_fn

        nested = getattr(obj, "fn", None)
        if nested is None:
            break
        obj = nested

    if inspect.isfunction(obj):
        return obj
    raise KernelUnwrapError(f"cannot unwrap Triton kernel object of type {type(kernel).__name__}")


def to_interpreted_function(kernel: Any) -> Any:
    if isinstance(kernel, InterpretedFunction):
        return kernel
    if isinstance(kernel, Autotuner):
        return InterpretedAutotunedFunction(kernel)
    return InterpretedFunction(unwrap_python_kernel(kernel))


def interpret_kernel(kernel: Any, grid, *args, **kwargs):
    """Execute a Triton kernel through KernMorph's local numpy-handle interpreter."""
    raw_fn = unwrap_python_kernel(kernel)
    with interpreted_globals(raw_fn):
        return to_interpreted_function(raw_fn)[grid](*args, **kwargs)


def interpret_kernel_with_values(kernel: Any, grid, *args, **kwargs):
    """Execute a Triton kernel and return copied runtime assignment values."""
    capture = start_capture()
    try:
        interpret_kernel(kernel, grid, *args, **kwargs)
    finally:
        stop_capture(capture)
    return capture


def interpret_callable(fn, *args, **kwargs):
    """Execute a Python source wrapper with Triton kernels interpreted locally."""
    with interpreted_globals(fn):
        return fn(*args, **kwargs)


def interpret_callable_with_values(fn, *args, **kwargs):
    """Execute a source wrapper and return copied Triton assignment values."""
    capture = start_capture()
    try:
        interpret_callable(fn, *args, **kwargs)
    finally:
        stop_capture(capture)
    return capture


def is_triton_kernel_object(value: Any) -> bool:
    return isinstance(value, _TRITON_KERNEL_TYPES)


class InterpretedAutotunedFunction:
    """Interpreter facade for a Triton autotuned kernel.

    Real CUDA execution should still go through Triton's Autotuner. The local
    interpreter only needs a deterministic meta-parameter assignment so source
    value capture can execute wrappers whose launch relies on autotune configs.
    """

    def __init__(self, kernel: Autotuner) -> None:
        self.kernel = kernel
        self.fn = unwrap_python_kernel(kernel)
        self.interpreted = InterpretedFunction(self.fn)
        self.meta = dict(kernel.configs[0].kwargs)

        def run(*args, **kwargs):
            grid = kwargs["grid"]
            return self[grid](*args, **kwargs)

        self.run = run

    @property
    def __name__(self):
        return self.fn.__name__

    def __getitem__(self, grid):
        executor = self.interpreted[grid]

        def configured_executor(*args, **kwargs):
            return executor(*args, **{**self.meta, **kwargs})

        return configured_executor

    def __call__(self, *args, **kwargs):
        return self.interpreted(*args, **{**self.meta, **kwargs})


@contextmanager
def interpreted_globals(fn) -> Iterator[None]:
    """Temporarily replace jit/autotune globals with local interpreted functions."""
    globals_dict = fn.__globals__
    replacements: dict[str, Any] = {}
    # Wrappers such as run_kernmorph_source call Triton kernels by their module
    # globals. Replacing those globals keeps the wrapper code unchanged.
    for name, value in list(globals_dict.items()):
        if is_triton_kernel_object(value):
            replacements[name] = value
            globals_dict[name] = to_interpreted_function(value)

    try:
        yield
    finally:
        for name, value in replacements.items():
            globals_dict[name] = value
