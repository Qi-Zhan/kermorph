from benchmarks.runners import run_benchmark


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
