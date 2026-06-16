from __future__ import annotations

import hashlib
import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path


def load_callable(path: str) -> Callable:
    if ":" not in path:
        raise ValueError("callable path must have the form 'module.submodule:function'")
    module_name, func_name = path.split(":", 1)
    module = _load_module(module_name)
    func = getattr(module, func_name)
    if not callable(func):
        raise TypeError(f"{path!r} does not resolve to a callable")
    return func


def _load_module(module_name: str):
    module_path = Path(module_name)
    if module_name.endswith(".py") or module_path.is_file():
        if not module_path.is_file():
            raise ModuleNotFoundError(f"candidate file does not exist: {module_name}")
        unique = hashlib.sha1(str(module_path.resolve()).encode("utf-8")).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(f"_benchmark_candidate_{unique}", module_path)
        if spec is None or spec.loader is None:
            raise ModuleNotFoundError(f"could not load candidate file: {module_name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return importlib.import_module(module_name)
