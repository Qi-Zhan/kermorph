from __future__ import annotations


def require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyTorch is required; install dependencies with `uv sync`.") from exc
    return torch
