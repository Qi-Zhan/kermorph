from __future__ import annotations

import importlib

import pytest
import torch

from benchmarks.lib.eager_attention import eager_attention


ATTENTION_TASKS = [
    "causal",
    "prefix_lm",
    "share_question_mask",
    "softcap",
    "relative_position",
    "relu_attention",
    "sigmoid_attention",
    "combo",
    "sliding_window",
    "global_sliding_window",
    "causal_blockwise_mask",
]


@pytest.mark.parametrize("task", ATTENTION_TASKS)
def test_eager_attention_matches_reference_for_gqa(task):
    spec = importlib.import_module(f"benchmarks.tasks.{task}.spec").SPEC.copy()
    params = _resolve_auto(spec, seq_len=16)
    params["seq_len"] = 16
    params["batch"] = 2
    q, k, v = _inputs(batch=2, q_heads=4, kv_heads=2, seq_len=16, head_dim=8)
    reference = importlib.import_module(f"benchmarks.tasks.{task}.reference").reference

    actual = eager_attention(q, k, v, params)
    expected = reference(q, k, v, params)

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


def test_eager_attention_does_not_repeat_interleave_grouped_kv(monkeypatch):
    q, k, v = _inputs(batch=1, q_heads=4, kv_heads=2, seq_len=8, head_dim=8)
    params = {
        "score": {"type": "scaled_dot"},
        "mask": {"type": "causal"},
        "norm": {"type": "softmax"},
    }

    def fail_repeat(*_args, **_kwargs):
        raise AssertionError("GQA eager path should not materialize repeat_interleave")

    monkeypatch.setattr(k, "repeat_interleave", fail_repeat)
    monkeypatch.setattr(v, "repeat_interleave", fail_repeat)

    out = eager_attention(q, k, v, params)

    assert out.shape == q.shape


def _inputs(batch: int, q_heads: int, kv_heads: int, seq_len: int, head_dim: int):
    torch.manual_seed(0)
    q = torch.randn(batch, q_heads, seq_len, head_dim, dtype=torch.float16)
    k = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=torch.float16)
    v = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=torch.float16)
    return q, k, v


def _resolve_auto(value, seq_len: int):
    if value == "auto_quarter":
        return max(1, seq_len // 4)
    if value == "auto_half":
        return max(1, seq_len // 2)
    if value == "auto_eighth":
        return max(1, seq_len // 8)
    if isinstance(value, dict):
        return {key: _resolve_auto(item, seq_len) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_auto(item, seq_len) for item in value]
    return value
