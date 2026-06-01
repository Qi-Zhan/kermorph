import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_run_all_reports_missing_default_candidate(tmp_path):
    output = tmp_path / "missing.jsonl"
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
    assert record["candidate"] == "generated.kernmorph.baseline.candidate:generated_kernel"
    assert record["candidate_path"] == "generated/kernmorph/baseline/candidate.py"
    assert output.read_text(encoding="utf-8").strip() == result.stdout.strip()
