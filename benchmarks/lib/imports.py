from __future__ import annotations

import importlib
from collections.abc import Callable


def load_callable(path: str) -> Callable:
    if ":" not in path:
        raise ValueError("callable path must have the form 'module.submodule:function'")
    module_name, func_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    func = getattr(module, func_name)
    if not callable(func):
        raise TypeError(f"{path!r} does not resolve to a callable")
    return func

