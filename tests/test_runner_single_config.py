from types import SimpleNamespace

import torch

from benchmarks.runners import run as runner


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeTorch:
    @staticmethod
    def no_grad():
        return _NoGrad()

    @staticmethod
    def compile(fn):
        return fn


class _Metrics:
    def __init__(self, passed: bool = True) -> None:
        self.passed = passed

    def compare(self, actual, expected, dtype: str):
        del actual, expected, dtype
        return {
            "passed": self.passed,
            "finite": True,
            "max_abs_err": 0.0 if self.passed else 1.0,
            "max_rel_err": 0.0 if self.passed else 1.0,
            "atol": 0.01,
            "rtol": 0.01,
        }

    def timing(self, latency_ms: float):
        return {"latency_ms": float(latency_ms)}


def test_torch_compile_baseline_records_latency(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["torch_compile"])
    _patch_common_runner_deps(monkeypatch, torch_module=_FakeTorch())
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: 3.5)

    records = runner.run_one(args, "toy")

    assert records[0]["baseline"] == "torch_compile"
    assert records[0]["status"] == "ok"
    assert records[0]["latency_ms"] == 3.5


def test_torch_compile_baseline_preserves_compile_errors(monkeypatch, tmp_path):
    class FakeCuda:
        @staticmethod
        def empty_cache():
            return None

    class FailingTorch(_FakeTorch):
        cuda = FakeCuda()

        @staticmethod
        def compile(_fn):
            raise RuntimeError("compile failed")

    args = _args(tmp_path, baselines=["torch_compile"], device="cuda")
    _patch_common_runner_deps(monkeypatch, torch_module=FailingTorch(), device="cuda")

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "error"
    assert records[0]["reason"] == "compile failed"


def test_benchmark_returns_correctness_failed_before_timing(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["kernmorph"])
    _write_candidate(args.kernmorph_root, "toy")
    _patch_common_runner_deps(monkeypatch, metrics=_Metrics(passed=False))
    monkeypatch.setattr(runner, "load_callable", lambda candidate: lambda x: x + 1)

    def fail_time(*args, **kwargs):
        raise AssertionError("benchmark timing should not run after correctness failure")

    monkeypatch.setattr(runner, "_time_callable", fail_time)

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "correctness_failed"
    assert records[0]["reason"] == "candidate failed correctness preflight"
    assert records[0]["passed"] is False
    assert "latency_ms" not in records[0]


def test_benchmark_skips_tasks_without_speedup(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["kernmorph"])
    monkeypatch.setattr(runner, "load_task_spec", lambda task: {"id": task, "benchmark": {"speedup": False}})

    def fail_require_torch():
        raise AssertionError("skipped benchmark should not initialize torch")

    monkeypatch.setattr(runner, "require_torch", fail_require_torch)

    records = runner.run_one(args, "toy_no_speedup")

    assert records[0]["status"] == "skipped"
    assert records[0]["reason"] == "task does not report speedup"
    assert "latency_ms" not in records[0]


def test_benchmark_times_only_after_correctness_passes(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["pytorch_eager", "kernmorph"])
    _write_candidate(args.kernmorph_root, "toy")
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_callable", lambda candidate: lambda x: x)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: 2.0)

    records = runner.run_one(args, "toy")

    assert [record["baseline"] for record in records] == ["pytorch_eager", "kernmorph"]
    assert all(record["status"] == "ok" for record in records)
    assert all(record["latency_ms"] == 2.0 for record in records)
    assert all("speedup_vs_pytorch" not in record for record in records)


def test_benchmark_speed_only_skips_reference_preflight(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["pytorch_eager"])
    args.benchmark_speed_only = True
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: float(fn()))

    def fail_reference(_x):
        raise AssertionError("speed-only benchmark should not run reference")

    monkeypatch.setattr(runner, "load_reference", lambda task: fail_reference)
    monkeypatch.setattr(runner, "load_eager", lambda task: lambda x: x + 1)

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "ok"
    assert records[0]["correctness_checked"] is False
    assert records[0]["latency_ms"] == 2.0


def test_single_baseline_command_forwards_benchmark_speed_only(tmp_path):
    args = _args(tmp_path, baselines=["pytorch_eager"])
    args.benchmark_speed_only = True
    baseline = runner.resolve_baselines(["pytorch_eager"])[0]

    command = runner._single_baseline_command(args, "toy", "toy_model", 8, baseline)

    assert "--benchmark-speed-only" in command


def test_pytorch_eager_benchmark_uses_task_eager_adapter(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["pytorch_eager"])
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(runner, "load_eager", lambda task: lambda x: x + 1)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: float(fn()))

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "ok"
    assert records[0]["latency_ms"] == 2.0
    assert records[0]["eager_adapter"] == "benchmarks.tasks.toy.eager:eager"


def test_pytorch_eager_correctness_mode_ignores_task_eager_adapter(monkeypatch, tmp_path):
    args = _args(tmp_path, mode="correctness", baselines=["pytorch_eager"])
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_reference", lambda task: lambda x: x)

    def fail_load_eager(_task):
        raise AssertionError("correctness mode should keep using reference")

    monkeypatch.setattr(runner, "load_eager", fail_load_eager)

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "ok"
    assert "eager_adapter" not in records[0]
    assert "latency_ms" not in records[0]


def test_pytorch_eager_benchmark_falls_back_to_reference_without_adapter(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["pytorch_eager"])
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(runner, "load_eager", lambda task: None)
    monkeypatch.setattr(runner, "_time_callable", lambda fn, repeat, device: float(fn()))

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "ok"
    assert records[0]["latency_ms"] == 1.0
    assert "eager_adapter" not in records[0]


def test_correctness_mode_returns_json_record_for_candidate_errors(monkeypatch, tmp_path):
    args = _args(tmp_path, mode="correctness", baselines=["kernmorph"])
    _write_candidate(args.kernmorph_root, "toy")
    _patch_common_runner_deps(monkeypatch)

    def candidate(_x):
        raise RuntimeError("candidate exploded")

    monkeypatch.setattr(runner, "load_callable", lambda candidate_path: candidate)

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "correctness_error"
    assert records[0]["reason"] == "candidate exploded"
    assert records[0]["task"] == "toy"


def test_error_records_get_failure_kind_runtime(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["kernmorph"])
    _write_candidate(args.kernmorph_root, "toy")
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_callable", lambda candidate: lambda x: (_ for _ in ()).throw(RuntimeError("boom")))

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "correctness_error"
    assert records[0]["failure_kind"] == "runtime"


def test_error_records_get_failure_kind_oom(monkeypatch, tmp_path):
    args = _args(tmp_path, baselines=["kernmorph"])
    _write_candidate(args.kernmorph_root, "toy")
    _patch_common_runner_deps(monkeypatch)
    monkeypatch.setattr(runner, "load_callable", lambda candidate: lambda x: (_ for _ in ()).throw(RuntimeError("CUDA out of memory. Tried to allocate 8.00 GiB")))

    records = runner.run_one(args, "toy")

    assert records[0]["status"] == "correctness_error"
    assert records[0]["failure_kind"] == "oom"


def _args(tmp_path, mode="benchmark", baselines=None, device="cpu"):
    return SimpleNamespace(
        mode=mode,
        baselines=baselines or ["kernmorph"],
        model="toy_model",
        seq_len=8,
        dtype="fp32",
        device=device,
        allow_cpu=True,
        seed=17,
        warmup=1,
        repeat=2,
        torch_compile_mode="default",
        kernmorph_root=tmp_path / "kernmorph" / "candidates",
        flex_attention_root=tmp_path / "flex_attention" / "candidates",
        vanilla_llm_root=tmp_path / "vanilla_llm" / "candidates",
        vanilla_llm_provider="gpt5",
        best_of_k=10,
        benchmark_speed_only=False,
    )


def _patch_common_runner_deps(monkeypatch, torch_module=torch, metrics=None, device="cpu"):
    monkeypatch.setattr(runner, "load_task_spec", lambda task: {"id": task})
    monkeypatch.setattr(runner, "require_torch", lambda: torch_module)
    monkeypatch.setattr(runner, "load_model_config", lambda model: {"id": model})
    monkeypatch.setattr(runner, "pick_device", lambda requested, allow_cpu: device)
    monkeypatch.setattr(runner, "load_inputs", lambda task: _make_inputs)
    monkeypatch.setattr(runner, "load_metrics", lambda task: metrics or _Metrics())
    monkeypatch.setattr(runner, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(runner, "load_eager", lambda task: None)


def _write_candidate(root, task):
    path = root / task / "candidate.py"
    path.parent.mkdir(parents=True)
    path.write_text("def generated_kernel(x):\n    return x\n", encoding="utf-8")
    return path


def _make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    del spec, model, seq_len, dtype, device, seed
    return (torch.tensor([1.0]),)
