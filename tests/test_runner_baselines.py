from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
from types import SimpleNamespace

from benchmarks.lib.baselines import (
    baseline_candidate_root,
    baseline_generation_result_root,
    baseline_prompt_root,
    flex_attention_support,
    sampled_candidate_paths,
)
from baselines.flex_attention import common as flex_common
from benchmarks.runners import render_vanilla_llm_prompt
from benchmarks.runners import materialize_llm_candidate
from benchmarks.runners import generate_llm_response
from benchmarks.runners import run as runner
from benchmarks.runners import summarize_baselines


ROOT = Path(__file__).resolve().parents[1]


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeTorch:
    @staticmethod
    def no_grad():
        return _NoGrad()


class _Metrics:
    def compare(self, actual, expected, dtype: str):
        del dtype
        diff = abs(float(actual) - float(expected))
        passed = diff == 0.0
        return {
            "passed": passed,
            "finite": True,
            "max_abs_err": diff,
            "max_rel_err": 0.0,
            "atol": 0.0,
            "rtol": 0.0,
        }

    def timing(self, latency_ms: float):
        return {"latency_ms": float(latency_ms)}


class _FakeTensor:
    def __init__(self, shape, repeated: int | None = None):
        self.shape = shape
        self.repeated = repeated

    def repeat_interleave(self, repeats: int, dim: int):
        assert dim == 1
        return _FakeTensor(
            (self.shape[0], self.shape[1] * repeats, *self.shape[2:]),
            repeated=repeats,
        )


def test_sampled_candidate_paths_are_sorted_and_limited_under_candidate_root(tmp_path):
    candidate_root = tmp_path / "vanilla_llm" / "candidates"
    task_dir = candidate_root / "gpt5" / "causal"
    task_dir.mkdir(parents=True)
    (task_dir / "candidate_01.py").write_text("", encoding="utf-8")
    (task_dir / "candidate_00.py").write_text("", encoding="utf-8")
    (task_dir / "candidate.py").write_text("", encoding="utf-8")

    paths = sampled_candidate_paths(candidate_root, "gpt5", "causal", limit=2)

    assert [path.name for path in paths] == ["candidate.py", "candidate_00.py"]


def test_baseline_artifact_roots_separate_generation_from_testing():
    assert baseline_prompt_root("vanilla_llm").name == "prompts"
    assert baseline_generation_result_root("vanilla_llm").name == "generation_results"
    assert baseline_candidate_root("vanilla_llm").name == "candidates"
    assert baseline_candidate_root("vanilla_llm") != baseline_generation_result_root("vanilla_llm")


def test_flex_attention_support_marks_non_softmax_variants_unsupported():
    supported, reason = flex_attention_support("relu_attention")

    assert supported is False
    assert "non-softmax" in reason


def test_flex_attention_gqa_fallback_expands_kv_without_replacing_q():
    def fake_flex(q, k, v):
        del q, k, v

    q = _FakeTensor((1, 4, 8, 16))
    k = _FakeTensor((1, 2, 8, 16))
    v = _FakeTensor((1, 2, 8, 16))

    out_q, out_k, out_v, enable_gqa = flex_common._prepare_gqa_inputs(fake_flex, q, k, v)

    assert out_q is q
    assert out_k.shape == (1, 4, 8, 16)
    assert out_v.shape == (1, 4, 8, 16)
    assert out_k.repeated == 2
    assert enable_gqa is False


def test_flex_attention_gqa_uses_enable_gqa_when_available():
    def fake_flex(q, k, v, enable_gqa=False):
        del q, k, v, enable_gqa

    q = _FakeTensor((1, 4, 8, 16))
    k = _FakeTensor((1, 2, 8, 16))
    v = _FakeTensor((1, 2, 8, 16))

    out_q, out_k, out_v, enable_gqa = flex_common._prepare_gqa_inputs(fake_flex, q, k, v)

    assert out_q is q
    assert out_k is k
    assert out_v is v
    assert enable_gqa is True


def test_runner_records_missing_vanilla_llm_candidates(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["vanilla_llm"])
    _patch_common_runner_deps(monkeypatch)

    records = runner.run_one(args, "causal")

    assert len(records) == 1
    assert records[0]["baseline"] == "vanilla_llm"
    assert records[0]["baseline_display"] == "Vanilla LLM"
    assert records[0]["status"] == "missing"
    assert records[0]["reason"] == "missing Vanilla LLM candidates"


def test_runner_selects_fastest_correct_vanilla_llm_candidate(monkeypatch, tmp_path):
    candidate_root = tmp_path / "vanilla_llm" / "candidates"
    task_dir = candidate_root / "gpt5" / "causal"
    task_dir.mkdir(parents=True)
    candidate_0 = task_dir / "candidate_00.py"
    candidate_1 = task_dir / "candidate_01.py"
    candidate_0.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    candidate_1.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    args = _args(tmp_path, baselines=["pytorch_eager", "vanilla_llm"], vanilla_llm_root=candidate_root)
    _patch_common_runner_deps(monkeypatch)

    def fake_load_callable(path):
        if str(candidate_0) in path:
            return lambda x: x
        if str(candidate_1) in path:
            return lambda x: x
        raise AssertionError(f"unexpected candidate path {path}")

    timings = iter([10.0, 5.0, 2.5])
    monkeypatch.setattr(runner, "load_callable", fake_load_callable)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: next(timings))

    records = runner.run_one(args, "causal")

    assert [record["baseline"] for record in records] == ["pytorch_eager", "vanilla_llm"]
    assert records[0]["latency_ms"] == 10.0
    assert records[1]["status"] == "ok"
    assert records[1]["selected_sample"] == "candidate_01"
    assert records[1]["selection"] == "best_of_2"
    assert records[1]["latency_ms"] == 2.5
    assert "speedup_vs_pytorch" not in records[1]
    assert len(records[1]["attempts"]) == 2
    assert records[1]["failure_kind"] == "none"


def test_runner_records_actual_candidate_filename_as_sample(monkeypatch, tmp_path):
    candidate_root = tmp_path / "vanilla_llm" / "candidates"
    task_dir = candidate_root / "gpt5" / "causal"
    task_dir.mkdir(parents=True)
    candidate = task_dir / "candidate_03.py"
    candidate.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    args = _args(tmp_path, baselines=["pytorch_eager", "vanilla_llm"], vanilla_llm_root=candidate_root)
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_callable", lambda path: (lambda x: x))
    timings = iter([10.0, 2.0])
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: next(timings))

    records = runner.run_one(args, "causal")

    assert records[1]["selected_sample"] == "candidate_03"
    assert records[1]["attempts"][0]["sample"] == "candidate_03"


def test_runner_marks_sampled_candidate_oom_failure_kind(monkeypatch, tmp_path):
    candidate_root = tmp_path / "vanilla_llm" / "candidates"
    task_dir = candidate_root / "gpt5" / "causal"
    task_dir.mkdir(parents=True)
    candidate = task_dir / "candidate_00.py"
    candidate.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    args = _args(tmp_path, baselines=["vanilla_llm"], vanilla_llm_root=candidate_root)
    _patch_common_runner_deps(monkeypatch)

    def fail_with_oom(_path):
        def candidate_fn(_x):
            raise RuntimeError("CUDA out of memory. Tried to allocate 8.00 GiB")

        return candidate_fn

    monkeypatch.setattr(runner, "load_callable", fail_with_oom)

    records = runner.run_one(args, "causal")

    assert records[0]["status"] == "error"
    assert records[0]["failure_kind"] == "oom"
    assert records[0]["attempts"][0]["failure_kind"] == "oom"


def test_runner_keeps_selected_llm_success_failure_kind_none(monkeypatch, tmp_path):
    candidate_root = tmp_path / "vanilla_llm" / "candidates"
    task_dir = candidate_root / "gpt5" / "causal"
    task_dir.mkdir(parents=True)
    bad = task_dir / "candidate_00.py"
    good = task_dir / "candidate_01.py"
    bad.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    good.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    args = _args(tmp_path, baselines=["vanilla_llm"], vanilla_llm_root=candidate_root)
    _patch_common_runner_deps(monkeypatch)

    def fake_load_callable(path):
        if str(bad) in path:
            return lambda x: (_ for _ in ()).throw(RuntimeError("compiler failed"))
        if str(good) in path:
            return lambda x: x
        raise AssertionError(path)

    monkeypatch.setattr(runner, "load_callable", fake_load_callable)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: 2.0)

    records = runner.run_one(args, "causal")

    assert records[0]["status"] == "ok"
    assert records[0]["failure_kind"] == "none"
    assert records[0]["selected_sample"] == "candidate_01"
    assert [attempt["failure_kind"] for attempt in records[0]["attempts"]] == ["runtime", "none"]


def test_runner_flex_attention_unsupported_record(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["flex_attention"])
    _patch_common_runner_deps(monkeypatch)

    records = runner.run_one(args, "relu_attention")

    assert records == [
        {
            "mode": "benchmark",
            "baseline": "flex_attention",
            "baseline_display": "FlexAttention",
            "baseline_kind": "compiler",
            "task": "relu_attention",
            "model": "toy_model",
            "seq_len": 8,
            "dtype": "fp32",
            "device": "cpu",
            "warmup": 1,
            "repeat": 2,
            "status": "unsupported",
            "reason": "FlexAttention does not model this non-softmax attention normalization in this baseline.",
            "failure_kind": "unsupported",
        }
    ]


def test_runner_runs_flex_attention_candidate(monkeypatch, tmp_path):
    flex_root = tmp_path / "flex_attention" / "candidates"
    task_dir = flex_root / "causal"
    task_dir.mkdir(parents=True)
    (task_dir / "candidate.py").write_text("def generated_kernel(q, k, v, params):\n    return q\n", encoding="utf-8")
    args = _args(tmp_path, baselines=["flex_attention"], flex_attention_root=flex_root)
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_callable", lambda path: (lambda x: x))
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: 3.0)

    records = runner.run_one(args, "causal")

    assert records[0]["baseline"] == "flex_attention"
    assert records[0]["status"] == "ok"
    assert records[0]["candidate_path"].endswith("flex_attention/candidates/causal/candidate.py")


def test_runner_qimeng_attention_uses_candidate_root(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["qimeng_attention"])
    _patch_common_runner_deps(monkeypatch)

    records = runner.run_one(args, "relu_attention")
    record = records[0]

    assert record["status"] == "missing"
    assert record["candidate_path"].endswith("qimeng_attention/candidates/gpt5/relu_attention")
    assert record["reason"] == "missing Qimeng-Attention candidates"


def test_markdown_table_includes_baseline_names_and_selection():
    table = runner._markdown_table(
        [
            {
                "status": "ok",
                "baseline_display": "Vanilla LLM",
                "task": "causal",
                "model": "llama2_7b",
                "seq_len": 1024,
                "dtype": "bf16",
                "latency_ms": 1.25,
                "selected_sample": "candidate_03",
            }
        ]
    )

    assert "Vanilla LLM" in table
    assert "candidate_03" in table
    assert "latency_ms" in table


def test_render_vanilla_llm_prompt_reads_method_inputs_only(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "source.py").write_text("def run_kernmorph_source(x):\n    return x\n", encoding="utf-8")
    (task_dir / "source_reference.py").write_text("def source_reference(x):\n    return x\n", encoding="utf-8")
    (task_dir / "reference.py").write_text("def reference(x):\n    return x + 1\n", encoding="utf-8")
    (task_dir / "inputs.py").write_text("def make_inputs(*args):\n    return (1,)\n", encoding="utf-8")
    (task_dir / "spec.py").write_text("SHOULD_NOT_APPEAR = True\n", encoding="utf-8")

    prompt = render_vanilla_llm_prompt.render_prompt(task_dir)

    assert "expert Triton GPU kernel engineer" in prompt
    assert "def generated_kernel(*task_inputs):" in prompt
    assert "def reference(x):" in prompt
    assert "SHOULD_NOT_APPEAR" not in prompt


def test_render_vanilla_llm_prompt_cli_writes_default_path(tmp_path):
    output = tmp_path / "prompt.txt"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "render_vanilla_llm_prompt.py"),
            "--task",
            "causal",
            "--provider",
            "gpt5",
            "--sample",
            "2",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == str(output)
    prompt = output.read_text(encoding="utf-8")
    assert "## source.py" in prompt
    assert "## reference.py" in prompt


def test_render_vanilla_llm_prompt_cli_writes_multiple_tasks_and_samples(tmp_path):
    prompt_root = tmp_path / "prompts"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "render_vanilla_llm_prompt.py"),
            "--tasks",
            "causal",
            "prefix_lm",
            "--provider",
            "gpt5",
            "--samples",
            "2",
            "--prompt-root",
            str(prompt_root),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    expected = [
        prompt_root / "gpt5" / "causal" / "prompt_00.txt",
        prompt_root / "gpt5" / "causal" / "prompt_01.txt",
        prompt_root / "gpt5" / "prefix_lm" / "prompt_00.txt",
        prompt_root / "gpt5" / "prefix_lm" / "prompt_01.txt",
    ]
    assert result.returncode == 0
    assert result.stdout.splitlines() == [str(path) for path in expected]
    assert all(path.is_file() for path in expected)
    assert "## source.py" in expected[0].read_text(encoding="utf-8")


def test_materialize_llm_candidate_extracts_generated_kernel_from_json(tmp_path):
    response = tmp_path / "sample_00.json"
    candidate = tmp_path / "candidate_00.py"
    response.write_text(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": "```python\nimport torch\n\ndef generated_kernel(x):\n    return x\n```"
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    output = materialize_llm_candidate.materialize_candidate(response, candidate)

    assert output == candidate
    assert candidate.read_text(encoding="utf-8").startswith("import torch")
    assert "def generated_kernel" in candidate.read_text(encoding="utf-8")


def test_materialize_llm_candidate_cli_writes_default_candidate_path(tmp_path):
    response = tmp_path / "generation_results" / "gpt5" / "causal" / "sample_03.txt"
    response.parent.mkdir(parents=True)
    response.write_text(
        "```python\ndef generated_kernel(x):\n    return x\n```\n",
        encoding="utf-8",
    )
    output = tmp_path / "candidates" / "gpt5" / "causal" / "candidate_03.py"

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "materialize_llm_candidate.py"),
            "--baseline",
            "vanilla_llm",
            "--provider",
            "gpt5",
            "--task",
            "causal",
            "--sample",
            "3",
            "--response",
            str(response),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == str(output)
    assert output.read_text(encoding="utf-8") == "def generated_kernel(x):\n    return x\n"


def test_materialize_llm_candidate_batch_uses_json_over_txt_for_same_sample(tmp_path):
    response_dir = tmp_path / "generation_results" / "gpt5" / "causal"
    candidate_dir = tmp_path / "candidates" / "gpt5" / "causal"
    response_dir.mkdir(parents=True)
    (response_dir / "sample_00.txt").write_text(
        "```python\ndef generated_kernel(x):\n    return 'txt'\n```\n",
        encoding="utf-8",
    )
    (response_dir / "sample_00.json").write_text(
        json.dumps({"content": "```python\ndef generated_kernel(x):\n    return 'json'\n```"}),
        encoding="utf-8",
    )
    (response_dir / "sample_02.txt").write_text(
        "```python\ndef generated_kernel(x):\n    return 'two'\n```\n",
        encoding="utf-8",
    )

    outputs = materialize_llm_candidate.materialize_candidate_batch(response_dir, candidate_dir)

    assert [path.name for path in outputs] == ["candidate_00.py", "candidate_02.py"]
    assert "return 'json'" in (candidate_dir / "candidate_00.py").read_text(encoding="utf-8")
    assert "return 'two'" in (candidate_dir / "candidate_02.py").read_text(encoding="utf-8")


def test_materialize_llm_candidate_cli_all_writes_multiple_candidates(tmp_path):
    response_dir = tmp_path / "generation_results" / "gpt5" / "causal"
    output_dir = tmp_path / "candidates" / "gpt5" / "causal"
    response_dir.mkdir(parents=True)
    for index in (0, 1):
        (response_dir / f"sample_{index:02d}.txt").write_text(
            f"```python\ndef generated_kernel(x):\n    return x + {index}\n```\n",
            encoding="utf-8",
        )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "materialize_llm_candidate.py"),
            "--baseline",
            "vanilla_llm",
            "--provider",
            "gpt5",
            "--task",
            "causal",
            "--all",
            "--response-dir",
            str(response_dir),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        str(output_dir / "candidate_00.py"),
        str(output_dir / "candidate_01.py"),
    ]
    assert (output_dir / "candidate_00.py").is_file()
    assert (output_dir / "candidate_01.py").is_file()


def test_generate_llm_response_saves_raw_response_and_materializes_candidate(monkeypatch, tmp_path):
    prompt = tmp_path / "prompts" / "gpt5" / "causal" / "prompt_00.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("write a candidate", encoding="utf-8")
    response = tmp_path / "generation_results" / "gpt5" / "causal" / "sample_00.json"

    def fake_chat_completion(base_url, api_key, payload, timeout):
        assert base_url == "https://example.test/v1"
        assert api_key == "secret"
        assert payload["messages"][-1]["content"] == "write a candidate"
        assert timeout == 12
        return {
            "choices": [
                {
                    "message": {
                        "content": "```python\ndef generated_kernel(x):\n    return x\n```"
                    }
                }
            ]
        }

    monkeypatch.setattr(generate_llm_response, "create_chat_completion", fake_chat_completion)

    output = generate_llm_response.generate_response_file(
        "vanilla_llm",
        "gpt5",
        "causal",
        0,
        prompt,
        response,
        "gpt-test",
        "https://example.test/v1",
        "secret",
        0.0,
        128,
        12,
    )
    candidate = tmp_path / "candidate.py"
    materialize_llm_candidate.materialize_candidate(output, candidate)

    record = json.loads(response.read_text(encoding="utf-8"))
    assert record["request"]["model"] == "gpt-test"
    assert record["response"]["choices"][0]["message"]["content"].startswith("```python")
    assert candidate.read_text(encoding="utf-8") == "def generated_kernel(x):\n    return x\n"


def test_summarize_baselines_computes_status_counts_and_latency():
    rows = summarize_baselines.summarize_records(
        [
            {
                "baseline": "vanilla_llm",
                "baseline_display": "Vanilla LLM",
                "status": "ok",
                "latency_ms": 4.0,
            },
            {
                "baseline": "vanilla_llm",
                "baseline_display": "Vanilla LLM",
                "status": "ok",
                "latency_ms": 1.0,
            },
            {
                "baseline": "vanilla_llm",
                "baseline_display": "Vanilla LLM",
                "status": "correctness_failed",
            },
            {
                "baseline": "flex_attention",
                "baseline_display": "FlexAttention",
                "status": "unsupported",
            },
        ]
    )

    vanilla = next(row for row in rows if row["baseline"] == "vanilla_llm")
    assert vanilla["total"] == 3
    assert vanilla["ok"] == 2
    assert vanilla["failed"] == 1
    assert vanilla["evaluated"] == 3
    assert vanilla["pass_rate"] == 2 / 3
    assert vanilla["median_latency_ms"] == 2.5
    table = summarize_baselines.render_markdown(rows)
    assert "Vanilla LLM" in table
    assert "FlexAttention" in table
    assert "median_latency_ms" in table


def test_summarize_baselines_reports_llm_pass_at_k_and_sample_stats():
    rows = summarize_baselines.summarize_records(
        [
            {
                "baseline": "vanilla_llm",
                "baseline_display": "Vanilla LLM",
                "status": "ok",
                "selected_sample": "candidate_05",
                "attempts": [
                    {"sample": "candidate_00", "status": "correctness_failed"},
                    {"sample": "candidate_01", "status": "error"},
                    {"sample": "candidate_05", "status": "ok", "latency_ms": 3.0},
                ],
            },
            {
                "baseline": "vanilla_llm",
                "baseline_display": "Vanilla LLM",
                "status": "correctness_failed",
                "attempts": [
                    {"sample": "candidate_00", "status": "correctness_failed"},
                    {"sample": "candidate_01", "status": "correctness_failed"},
                ],
            },
        ]
    )

    row = rows[0]
    assert row["sampled_configs"] == 2
    assert row["sample_attempts"] == 5
    assert row["sample_ok"] == 1
    assert row["sample_pass_rate"] == 0.2
    assert row["pass_at_1"] == 0.0
    assert row["pass_at_5"] == 0.5
    assert row["pass_at_10"] == 0.5
    assert row["selected_samples"] == {"candidate_05": 1}
    table = summarize_baselines.render_markdown(rows)
    assert "pass@1" in table
    assert "sample_attempts" in table


def test_summarize_baselines_cli_writes_markdown_and_json(tmp_path):
    input_path = tmp_path / "baselines.jsonl"
    markdown_path = tmp_path / "summary.md"
    json_path = tmp_path / "summary.json"
    input_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "baseline": "pytorch_eager",
                        "baseline_display": "PyTorch",
                        "status": "ok",
                        "latency_ms": 10.0,
                    }
                ),
                json.dumps(
                    {
                        "baseline": "vanilla_llm",
                        "baseline_display": "Vanilla LLM",
                        "status": "missing",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "runners" / "summarize_baselines.py"),
            "--input",
            str(input_path),
            "--markdown-output",
            str(markdown_path),
            "--json-output",
            str(json_path),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0
    assert "PyTorch" in result.stdout
    assert "Vanilla LLM" in markdown_path.read_text(encoding="utf-8")
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert {row["baseline"] for row in rows} == {"pytorch_eager", "vanilla_llm"}


def _args(tmp_path: Path, baselines, **overrides):
    values = {
        "mode": "benchmark",
        "baselines": baselines,
        "model": "toy_model",
        "seq_len": 8,
        "dtype": "fp32",
        "device": "cpu",
        "allow_cpu": True,
        "seed": 17,
        "warmup": 1,
        "repeat": 2,
        "torch_compile_mode": "default",
        "kernmorph_root": tmp_path / "kernmorph" / "candidates",
        "flex_attention_root": tmp_path / "flex_attention" / "candidates",
        "qimeng_attention_root": tmp_path / "qimeng_attention" / "candidates",
        "qimeng_attention_provider": "gpt5",
        "vanilla_llm_root": tmp_path / "vanilla_llm" / "candidates",
        "vanilla_llm_provider": "gpt5",
        "react_llm_root": tmp_path / "react_llm" / "candidates",
        "react_llm_provider": "gpt5",
        "best_of_k": 10,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_common_runner_deps(monkeypatch):
    monkeypatch.setattr(runner, "load_task_spec", lambda task: {"id": task})
    monkeypatch.setattr(runner, "require_torch", lambda: _FakeTorch())
    monkeypatch.setattr(runner, "load_model_config", lambda model: {"id": model})
    monkeypatch.setattr(runner, "pick_device", lambda device, allow_cpu: "cpu")
    monkeypatch.setattr(runner, "load_inputs", lambda task: _make_inputs)
    monkeypatch.setattr(runner, "load_metrics", lambda task: _Metrics())
    monkeypatch.setattr(runner, "load_reference", lambda task: (lambda x: x))


def _make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    del spec, model, seq_len, dtype, device, seed
    return (1.0,)
