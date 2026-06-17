from __future__ import annotations

import ast as py_ast
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ArtifactWrapperContext:
    """Context exposed to benchmark-specific artifact wrapper adapters."""

    public_args: tuple[str, ...]
    required_args: tuple[str, ...]
    optional_args: tuple[str, ...]
    call_args: tuple[py_ast.expr, ...]
    apply_name: str
    function_name: str


class ArtifactAdapter(Protocol):
    """Hook for benchmark/task-specific public artifact wrapper setup."""

    def setup_statements(self, context: ArtifactWrapperContext) -> tuple[py_ast.stmt, ...]:
        """Return setup statements inserted before the public apply call."""
        ...
