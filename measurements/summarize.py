"""Recompute the paper's matched comparisons and cost summaries using the standard library."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean, median

DATA = Path(__file__).resolve().parent


def records(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def comparisons():
    workloads = json.loads((DATA / "workloads.json").read_text())
    points = {(p["task"], p["model"], p["seq_len"]): {} for p in workloads["points"]}
    for row in records("cross-architecture.csv"):
        key = row["task"], row["model"], int(row["seq_len"])
        methods = points[key]
        method = row["method"]
        if method in methods:
            raise ValueError(f"Duplicate measurement for {key}, {method}")
        methods[method] = row

    baselines = ["pytorch_eager", "torch_compile", "vanilla_llm", "kernelagent", "flex_attention"]
    if any(set(methods) != set(baselines + ["kmorph"]) for methods in points.values()):
        raise ValueError("Incomplete method coverage")
    print("Table III: geometric mean of baseline latency / KMORPH latency")
    print("Workload        Baseline           N   Ampere  RTX 5090")
    for group in ("attention", "non_attention"):
        tasks = workloads[group + "_tasks"]
        for method in baselines:
            ratios = {"ampere": [], "rtx5090": []}
            for (task, _, _), methods in points.items():
                if task not in tasks:
                    continue
                baseline, kmorph = methods[method], methods["kmorph"]
                if any(row[gpu + "_status"] != "ok" for gpu in ratios for row in (baseline, kmorph)):
                    continue
                for gpu, values in ratios.items():
                    column = gpu + "_ms"
                    values.append(float(baseline[column]) / float(kmorph[column]))
            if ratios["ampere"]:
                print(
                    f"{group:15} {method:16} {len(ratios['ampere']):3} "
                    f"{geometric_mean(ratios['ampere']):7.2f} {geometric_mean(ratios['rtx5090']):8.2f}"
                )


def costs():
    runs = defaultdict(list)
    for row in records("synthesis-all-repetitions.csv"):
        runs[row["task"]].append(row)
    selected = []
    for task, rows in runs.items():
        if sorted(r["repetition"] for r in rows) != ["1", "2", "3"]:
            raise ValueError(f"Expected three repetitions for {task}")
        selected.append(sorted(rows, key=lambda r: float(r["total_s"]))[1])
    times = [float(r["total_s"]) for r in selected]
    attempts = [int(r["attempts"]) for r in selected]
    print(
        f"RQ4: {len(times)} tasks, median {median(times):.2f} s, "
        f"range {min(times):.2f}–{max(times):.2f} s, median {median(attempts):g} candidates"
    )
    for key in ("attempts", "accepted", "numerical_rejection", "type_or_execution_error"):
        print(f"  {key}: {sum(int(r[key]) for r in selected)}")
    for key in ("compilation_s", "tuning_s", "validation_s"):
        print(f"  {key}: {sum(float(r[key]) for r in selected) / sum(times):.1%}")
    analysis_search = sum(float(r["analysis_s"]) + float(r["search_s"]) for r in selected)
    print(f"  analysis and search: {analysis_search / sum(times):.1%}")
    usage = records("kernelagent-cost.csv")
    print(
        f"KernelAgent: {len(usage)} productive searches, "
        f"{mean(int(r['total_tokens']) for r in usage):,.0f} reported tokens and "
        f"{mean(int(r['logical_call_starts']) for r in usage):.1f} initiated calls per task"
    )


if __name__ == "__main__":
    comparisons()
    costs()
