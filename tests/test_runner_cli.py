import json
import subprocess
import sys
from pathlib import Path

from benchmarks.lib.imports import load_callable
from benchmarks.runners.run import _markdown_table


ROOT = Path(__file__).resolve().parents[1]


def test_runner_reports_missing_default_candidate(tmp_path):
    output = tmp_path / "missing.jsonl"
    candidate_root = tmp_path / "missing-candidates"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run.py"),
            "--mode",
            "correctness",
            "--tasks",
            "causal",
            "--baselines",
            "kernmorph",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "128",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--kernmorph-root",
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
    assert record["baseline"] == "kernmorph"
    assert record["task"] == "causal"
    assert record["candidate"] == f"{candidate_root / 'causal' / 'candidate.py'}:generated_kernel"
    assert record["candidate_path"] == str(candidate_root / "causal" / "candidate.py")
    assert output.read_text(encoding="utf-8").strip() == result.stdout.strip()


def test_runner_benchmark_writes_missing_records_and_table(tmp_path):
    json_output = tmp_path / "benchmark.jsonl"
    table_output = tmp_path / "benchmark.md"
    candidate_root = tmp_path / "missing-candidates"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run.py"),
            "--mode",
            "benchmark",
            "--tasks",
            "causal",
            "relu_attention",
            "--baselines",
            "kernmorph",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "128",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--kernmorph-root",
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
    assert "missing KernMorph candidate" in table
    assert all(str(candidate_root) in record["candidate_path"] for record in records)


def test_runner_benchmark_seq_lens_all_uses_shape_config(tmp_path):
    json_output = tmp_path / "all-seq.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run.py"),
            "--mode",
            "benchmark",
            "--tasks",
            "causal",
            "--baselines",
            "kernmorph",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "all",
            "--dtype",
            "fp16",
            "--device",
            "cuda",
            "--kernmorph-root",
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
    assert [record["seq_len"] for record in records] == [1024, 2048, 4096]
    assert {record["status"] for record in records} == {"missing"}
    assert {record["reason"] for record in records} == {"missing KernMorph candidate"}


def test_runner_writes_timeout_record_for_subprocess_baseline(tmp_path):
    json_output = tmp_path / "timeout.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "run.py"),
            "--mode",
            "benchmark",
            "--tasks",
            "causal",
            "--baselines",
            "pytorch_eager",
            "--models",
            "llama2_7b",
            "--seq-lens",
            "128",
            "--dtype",
            "fp16",
            "--device",
            "cpu",
            "--allow-cpu",
            "--baseline-timeout-seconds",
            "0.001",
            "--output",
            str(json_output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    records = [json.loads(line) for line in json_output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["baseline"] == "pytorch_eager"
    assert records[0]["status"] == "error"
    assert records[0]["failure_kind"] == "timeout"
    assert "timed out" in records[0]["reason"]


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
                "baseline_display": "KernMorph",
                "task": "causal",
                "model": "llama2_7b",
                "seq_len": 128,
                "dtype": "bf16",
                "latency_ms": 1.0,
            }
        ]
    )

    assert "baseline" in table
    assert "latency_ms" in table
    assert "KernMorph" in table
    assert "1" in table
