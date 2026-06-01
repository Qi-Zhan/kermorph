from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from kernmorph.fx_export import make_example_inputs


DEFAULT_PIPELINE_MODEL = {
    "q_heads": 2,
    "kv_heads": 2,
    "head_dim": 16,
    "attention": "MHA",
}


def make_pipeline_example_inputs(
    task_dir: Path,
    *,
    device: str = "cpu",
    dtype: str = "fp16",
    seed: int = 17,
    seq_len: int = 8,
    model: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    """Make a small method-input sample shared by FX and Triton runtime stages."""
    example_inputs = make_example_inputs(
        task_dir,
        device=device,
        dtype=dtype,
        seed=seed,
        seq_len=seq_len,
        model=model or DEFAULT_PIPELINE_MODEL,
    )
    return _shrink_attention_inputs(example_inputs)


def _shrink_attention_inputs(example_inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    if len(example_inputs) < 4:
        return example_inputs
    q, k, v, params = example_inputs[:4]
    if not (
        torch.is_tensor(q)
        and torch.is_tensor(k)
        and torch.is_tensor(v)
        and q.ndim == k.ndim == v.ndim == 4
        and isinstance(params, dict)
    ):
        return example_inputs

    q_small = q[:1, :1].contiguous()
    k_small = k[:1, :1].contiguous()
    v_small = v[:1, :1].contiguous()
    params_small = deepcopy(params)
    params_small["batch"] = 1
    params_small["seq_len"] = int(q_small.shape[2])
    params_small["model"] = {
        **dict(params_small.get("model", {})),
        "q_heads": 1,
        "kv_heads": 1,
        "head_dim": int(q_small.shape[-1]),
    }
    return (q_small, k_small, v_small, params_small, *example_inputs[4:])
