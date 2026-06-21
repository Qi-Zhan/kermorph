from types import SimpleNamespace

import torch

from benchmarks.runners import run_correctness


class _Metrics:
    def compare(self, actual, expected, dtype: str):
        del actual, expected, dtype
        return {"passed": True}


def test_correctness_runner_returns_json_record_for_candidate_errors(monkeypatch):
    args = SimpleNamespace(
        model="toy_model",
        seq_len=8,
        dtype="fp32",
        candidate="toy.candidate:generated_kernel",
        device="cpu",
        allow_cpu=True,
        seed=17,
    )
    monkeypatch.setattr(run_correctness, "require_torch", lambda: torch)
    monkeypatch.setattr(run_correctness, "load_task_spec", lambda task: {"id": task})
    monkeypatch.setattr(run_correctness, "load_model_config", lambda model: {"id": model})
    monkeypatch.setattr(run_correctness, "pick_device", lambda device, allow_cpu: "cpu")
    monkeypatch.setattr(run_correctness, "load_inputs", lambda task: _make_inputs)
    monkeypatch.setattr(run_correctness, "load_reference", lambda task: lambda x: x)
    monkeypatch.setattr(run_correctness, "load_metrics", lambda task: _Metrics())

    def candidate(_x):
        raise RuntimeError("candidate exploded")

    monkeypatch.setattr(run_correctness, "load_callable", lambda candidate_path: candidate)

    result = run_correctness.run_one(args, "toy")

    assert result["status"] == "correctness_error"
    assert result["reason"] == "candidate exploded"
    assert result["task"] == "toy"


def _make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    del spec, model, seq_len, dtype, device, seed
    return (torch.tensor([1.0]),)
