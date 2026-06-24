from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.lib.config import load_shape_config


@dataclass(frozen=True)
class SweepPoint:
    """One task/model/sequence-length configuration in a benchmark sweep."""

    task: str
    model: str
    seq_len: int


def iter_sweep_points(tasks: Iterable[str], models: Iterable[str], seq_lens: Iterable[int]) -> list[SweepPoint]:
    return [SweepPoint(task, model, seq_len) for task in tasks for model in models for seq_len in seq_lens]


def resolve_seq_lens(items: list[str] | None) -> list[int]:
    if not items or items == ["all"]:
        return [int(item) for item in load_shape_config()["seq_lens"]]
    return [int(item) for item in items]


def format_float(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def write_record(record: dict[str, Any], output_path: str | None) -> None:
    line = json.dumps(record, sort_keys=True)
    print(line, flush=True)
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def write_table(
    records: list[dict[str, Any]],
    table_output: str | None,
    render: Callable[[list[dict[str, Any]]], str],
) -> None:
    if not table_output:
        return
    output = Path(table_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(records) + "\n", encoding="utf-8")
