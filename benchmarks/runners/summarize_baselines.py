#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


STATUS_COLUMNS = ("ok", "missing", "unsupported", "skipped")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL record") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected object record")
            records.append(record)
    return records


def read_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(_read_jsonl(path))
    return records


def _as_positive_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(math.exp(sum(math.log(value) for value in values) / len(values)))


def _format_number(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def _format_ratio(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def summarize_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("baseline", "unknown"))].append(record)

    rows: list[dict[str, Any]] = []
    for baseline in sorted(grouped):
        group = grouped[baseline]
        display = next((record.get("baseline_display") for record in group if record.get("baseline_display")), baseline)
        statuses = Counter(str(record.get("status", "unknown")) for record in group)
        speedups = [
            value
            for record in group
            if record.get("status") == "ok"
            for value in [_as_positive_float(record.get("speedup_vs_pytorch"))]
            if value is not None
        ]
        latencies = [
            value
            for record in group
            if record.get("status") == "ok"
            for value in [_as_positive_float(record.get("latency_ms"))]
            if value is not None
        ]
        failed = len(group) - sum(statuses.get(status, 0) for status in STATUS_COLUMNS)
        evaluated = statuses.get("ok", 0) + failed
        attempts_by_record = [
            attempts
            for record in group
            for attempts in [record.get("attempts")]
            if isinstance(attempts, list) and attempts
        ]
        attempt_statuses = Counter(
            str(attempt.get("status", "unknown"))
            for attempts in attempts_by_record
            for attempt in attempts
            if isinstance(attempt, dict)
        )
        selected_samples = Counter(
            str(record.get("selected_sample"))
            for record in group
            if record.get("selected_sample") is not None
        )
        rows.append(
            {
                "baseline": baseline,
                "baseline_display": str(display),
                "total": len(group),
                "ok": statuses.get("ok", 0),
                "missing": statuses.get("missing", 0),
                "unsupported": statuses.get("unsupported", 0),
                "skipped": statuses.get("skipped", 0),
                "failed": failed,
                "evaluated": evaluated,
                "pass_rate": statuses.get("ok", 0) / evaluated if evaluated else None,
                "speedup_count": len(speedups),
                "geomean_speedup_vs_pytorch": _geomean(speedups),
                "best_speedup_vs_pytorch": max(speedups) if speedups else None,
                "median_latency_ms": float(statistics.median(latencies)) if latencies else None,
                "status_counts": dict(sorted(statuses.items())),
                "sampled_configs": len(attempts_by_record),
                "sample_attempts": sum(attempt_statuses.values()),
                "sample_ok": attempt_statuses.get("ok", 0),
                "sample_pass_rate": attempt_statuses.get("ok", 0) / sum(attempt_statuses.values())
                if attempt_statuses
                else None,
                "pass_at_1": _pass_at_k(attempts_by_record, 1),
                "pass_at_5": _pass_at_k(attempts_by_record, 5),
                "pass_at_10": _pass_at_k(attempts_by_record, 10),
                "selected_samples": dict(sorted(selected_samples.items())),
            }
        )
    return rows


def _pass_at_k(attempts_by_record: list[list[Any]], k: int) -> float | None:
    if not attempts_by_record:
        return None
    passed = 0
    for attempts in attempts_by_record:
        first_k = [attempt for attempt in attempts[:k] if isinstance(attempt, dict)]
        if any(attempt.get("status") == "ok" for attempt in first_k):
            passed += 1
    return passed / len(attempts_by_record)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    columns = [
        "baseline",
        "total",
        "ok",
        "missing",
        "unsupported",
        "failed",
        "skipped",
        "pass_rate",
        "pass@1",
        "pass@5",
        "pass@10",
        "sample_ok",
        "sample_attempts",
        "speedups",
        "geomean_speedup_vs_pytorch",
        "median_latency_ms",
        "best_speedup_vs_pytorch",
    ]
    table_rows = [columns, ["---"] * len(columns)]
    for row in rows:
        table_rows.append(
            [
                str(row.get("baseline_display", row.get("baseline", ""))),
                str(row.get("total", "")),
                str(row.get("ok", "")),
                str(row.get("missing", "")),
                str(row.get("unsupported", "")),
                str(row.get("failed", "")),
                str(row.get("skipped", "")),
                _format_ratio(row.get("pass_rate")),
                _format_ratio(row.get("pass_at_1")),
                _format_ratio(row.get("pass_at_5")),
                _format_ratio(row.get("pass_at_10")),
                str(row.get("sample_ok", "")),
                str(row.get("sample_attempts", "")),
                str(row.get("speedup_count", "")),
                _format_number(row.get("geomean_speedup_vs_pytorch")),
                _format_number(row.get("median_latency_ms")),
                _format_number(row.get("best_speedup_vs_pytorch")),
            ]
        )
    widths = [max(len(row[index]) for row in table_rows) for index in range(len(columns))]
    return "\n".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in table_rows
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize baseline JSONL results.")
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="One or more baseline JSONL files.")
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    args = parser.parse_args()

    try:
        rows = summarize_records(read_records(args.input))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    markdown = render_markdown(rows)
    print(markdown)
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown + "\n", encoding="utf-8")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
