from types import SimpleNamespace

import torch

from benchmarks.runners import run_benchmark


class _Metrics:
    def __init__(self, passed: bool) -> None:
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


def test_torch_compile_reference_result_records_latency(monkeypatch):
    class FakeTorch:
        @staticmethod
        def compile(fn):
            return fn

    monkeypatch.setattr(run_benchmark, "_time_callable", lambda fn, repeat, device: 3.5)

    result = run_benchmark._benchmark_torch_compile_reference(
        FakeTorch(),
        lambda x: x + 1,
        (1,),
        device="cpu",
        warmup=1,
        repeat=2,
        mode="default",
    )

    assert result == {
        "torch_compile_status": "ok",
        "torch_compile_latency_ms": 3.5,
    }


def test_torch_compile_reference_result_preserves_compile_errors():
    class FakeCuda:
        @staticmethod
        def empty_cache():
            return None

    class FakeTorch:
        cuda = FakeCuda()

        @staticmethod
        def compile(_fn):
            raise RuntimeError("compile failed")

    result = run_benchmark._benchmark_torch_compile_reference(
        FakeTorch(),
        lambda x: x,
        (1,),
        device="cuda",
        warmup=1,
        repeat=2,
        mode="default",
    )

    assert result["torch_compile_status"] == "error"
    assert result["torch_compile_reason"] == "compile failed"


def test_benchmark_returns_correctness_failed_before_timing(monkeypatch):
    args = _args()
    monkeypatch.setattr(run_benchmark, "require_torch", lambda: torch)
    monkeypatch.setattr(run_benchmark, "load_task_spec", lambda task: {"id": task})
    monkeypatch.setattr(run_benchmark, "load_model_config", lambda model: {"id": model})
    monkeypatch.setattr(run_benchmark, "pick_device", lambda device, allow_cpu: "cpu")
    monkeypatch.setattr(run_benchmark, "load_inputs", lambda task: _make_inputs)
    monkeypatch.setattr(run_benchmark, "load_metrics", lambda task: _Metrics(passed=False))
    monkeypatch.setattr(run_benchmark, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(run_benchmark, "load_callable", lambda candidate: lambda x: x + 1)

    def fail_time(*args, **kwargs):
        raise AssertionError("benchmark timing should not run after correctness failure")

    monkeypatch.setattr(run_benchmark, "_time_callable", fail_time)

    result = run_benchmark.run_one(args, "toy")

    assert result["status"] == "correctness_failed"
    assert result["reason"] == "candidate failed correctness preflight"
    assert result["passed"] is False
    assert "candidate_latency_ms" not in result


def test_benchmark_skips_tasks_without_speedup(monkeypatch):
    args = _args()
    monkeypatch.setattr(run_benchmark, "load_task_spec", lambda task: {"id": task, "benchmark": {"speedup": False}})

    def fail_require_torch():
        raise AssertionError("skipped benchmark should not initialize torch")

    monkeypatch.setattr(run_benchmark, "require_torch", fail_require_torch)

    result = run_benchmark.run_one(args, "toy_no_speedup")

    assert result["status"] == "skipped"
    assert result["reason"] == "task does not report speedup"
    assert "candidate_latency_ms" not in result


def test_benchmark_times_only_after_correctness_passes(monkeypatch):
    args = _args(torch_compile=False)
    monkeypatch.setattr(run_benchmark, "require_torch", lambda: torch)
    monkeypatch.setattr(run_benchmark, "load_task_spec", lambda task: {"id": task})
    monkeypatch.setattr(run_benchmark, "load_model_config", lambda model: {"id": model})
    monkeypatch.setattr(run_benchmark, "pick_device", lambda device, allow_cpu: "cpu")
    monkeypatch.setattr(run_benchmark, "load_inputs", lambda task: _make_inputs)
    monkeypatch.setattr(run_benchmark, "load_metrics", lambda task: _Metrics(passed=True))
    monkeypatch.setattr(run_benchmark, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(run_benchmark, "load_callable", lambda candidate: lambda x: x)
    monkeypatch.setattr(run_benchmark, "_time_callable", lambda fn, repeat, device: 2.0 if fn() is not None else 2.0)

    result = run_benchmark.run_one(args, "toy")

    assert result["status"] == "ok"
    assert result["passed"] is True
    assert result["candidate_latency_ms"] == 2.0
    assert result["reference_latency_ms"] == 2.0
    assert result["latency_ms"] == 2.0


def _args(torch_compile: bool = False):
    return SimpleNamespace(
        model="toy_model",
        seq_len=8,
        dtype="fp32",
        candidate="toy.candidate:generated_kernel",
        device="cpu",
        allow_cpu=True,
        seed=17,
        warmup=1,
        repeat=2,
        torch_compile=torch_compile,
        torch_compile_mode="default",
    )


def _make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    del spec, model, seq_len, dtype, device, seed
    return (torch.tensor([1.0]),)
