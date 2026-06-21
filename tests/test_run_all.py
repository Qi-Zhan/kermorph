import json
import subprocess
import sys
from pathlib import Path

from benchmarks.lib.imports import load_callable
from benchmarks.runners.run_all import _markdown_table


ROOT = Path(__file__).resolve().parents[1]


def test_run_all_reports_missing_default_candidate(tmp_path):
    output = tmp_path / "missing.jsonl"
    candidate_root = tmp_path / "missing-candidates"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run_all.py"),
            "--mode",
            "correctness",
            "--tasks",
            "baseline",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "128",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--candidate-root",
            str(candidate_root),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    record = json.loads(result.stdout)
    assert record["status"] == "missing"
    assert record["task"] == "baseline"
    assert record["candidate"] == f"{candidate_root / 'baseline' / 'candidate.py'}:generated_kernel"
    assert record["candidate_path"] == str(candidate_root / "baseline" / "candidate.py")
    assert output.read_text(encoding="utf-8").strip() == result.stdout.strip()


def test_run_all_benchmark_writes_missing_records_and_table(tmp_path):
    json_output = tmp_path / "benchmark.jsonl"
    table_output = tmp_path / "benchmark.md"
    candidate_root = tmp_path / "missing-candidates"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run_all.py"),
            "--mode",
            "benchmark",
            "--tasks",
            "causal",
            "relu_attention",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "128",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--candidate-root",
            str(candidate_root),
            "--output",
            str(json_output),
            "--table-output",
            str(table_output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    records = [json.loads(line) for line in json_output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert {record["status"] for record in records} == {"missing"}
    assert records[0]["task"] == "causal"
    assert records[1]["task"] == "relu_attention"
    table = table_output.read_text(encoding="utf-8")
    assert "| status" in table
    assert "missing generated candidate" in table
    assert all(str(candidate_root) in record["candidate_path"] for record in records)


def test_run_all_benchmark_seq_lens_all_uses_shape_config(tmp_path):
    json_output = tmp_path / "all-seq.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run_all.py"),
            "--mode",
            "benchmark",
            "--tasks",
            "baseline",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "all",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--candidate-root",
            str(tmp_path / "missing-candidates"),
            "--output",
            str(json_output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    records = [json.loads(line) for line in json_output.read_text(encoding="utf-8").splitlines()]
    assert [record["seq_len"] for record in records] == [1024, 2048, 4096, 8192]
    assert {record["status"] for record in records} == {"skipped"}
    assert {record["reason"] for record in records} == {"task does not report speedup"}


def test_load_callable_accepts_candidate_file_path(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        """
def generated_kernel(x):
    return x + 1
""",
        encoding="utf-8",
    )

    fn = load_callable(f"{candidate}:generated_kernel")

    assert fn(2) == 3


def test_markdown_table_includes_torch_compile_columns():
    table = _markdown_table(
        [
            {
                "status": "ok",
                "task": "causal",
                "model": "llama2_7b",
                "seq_len": 128,
                "dtype": "bf16",
                "candidate_latency_ms": 1.0,
                "reference_latency_ms": 4.0,
                "torch_compile_latency_ms": 2.0,
                "speedup": 4.0,
                "torch_compile_speedup": 2.0,
                "candidate_vs_torch_compile_speedup": 2.0,
                "torch_compile_status": "ok",
            }
        ]
    )

    assert "torch_compile_ms" in table
    assert "torch_compile_speedup" in table
    assert "candidate_vs_compile" in table
    assert "2" in table
