from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any


_BLOCK_MASK_CACHE: dict[tuple[Any, ...], Any] = {}


def flex_attention_candidate(task_id: str, q, k, v, params):
    """Run the task's target semantics through PyTorch FlexAttention.

    This is an evaluation baseline adapter, not a KernMorph method input. It may
    inspect task ids and task params because it represents the baseline system's
    public interface, not synthesis logic.
    """
    flex_attention, create_block_mask = _load_flex_attention()
    q, k, v, enable_gqa = _prepare_gqa_inputs(flex_attention, q, k, v)
    mask_mod = _mask_mod_for_task(task_id, params)
    score_mod = _score_mod_for_task(task_id, params)
    block_mask = _cached_block_mask(create_block_mask, task_id, mask_mod, q, k, params)

    kwargs: dict[str, Any] = {
        "block_mask": block_mask,
        "score_mod": score_mod,
    }
    signature = inspect.signature(flex_attention)
    if "scale" in signature.parameters:
        kwargs["scale"] = 1.0 / math.sqrt(q.shape[-1])
    if enable_gqa and "enable_gqa" in signature.parameters:
        kwargs["enable_gqa"] = True
    return flex_attention(q, k, v, **kwargs).to(dtype=q.dtype)


def _load_flex_attention():
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception as exc:  # noqa: BLE001 - report unavailable baseline cleanly.
        raise RuntimeError("PyTorch FlexAttention is not available in this environment") from exc
    return flex_attention, create_block_mask


def _prepare_gqa_inputs(flex_attention: Callable, q, k, v):
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    if q_heads == kv_heads:
        return q, k, v, False

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if "enable_gqa" in inspect.signature(flex_attention).parameters:
        return q, k, v, True

    repeats = q_heads // kv_heads
    return q, k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1), False


def _cached_block_mask(create_block_mask: Callable, task_id: str, mask_mod: Callable, q, k, params):
    key = (
        task_id,
        str(q.device),
        int(q.shape[0]),
        int(q.shape[1]),
        int(q.shape[-2]),
        int(k.shape[-2]),
        _freeze(params.get("mask", {})),
    )
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is None:
        block_mask = create_block_mask(
            mask_mod,
            B=int(q.shape[0]),
            H=int(q.shape[1]),
            Q_LEN=int(q.shape[-2]),
            KV_LEN=int(k.shape[-2]),
            device=q.device,
        )
        _BLOCK_MASK_CACHE[key] = block_mask
    return block_mask


def _mask_mod_for_task(task_id: str, params) -> Callable:
    if task_id in {"causal", "softcap", "relative_position"}:
        return lambda b, h, q_idx, kv_idx: kv_idx <= q_idx

    if task_id == "prefix_lm":
        prefix_length = int(params["mask"]["prefix_length"])
        return lambda b, h, q_idx, kv_idx: (kv_idx < prefix_length) | (kv_idx <= q_idx)

    if task_id == "causal_blockwise_mask":
        block_size = int(params["mask"]["block_size"])
        return lambda b, h, q_idx, kv_idx: ((q_idx // block_size) == (kv_idx // block_size)) & (kv_idx <= q_idx)

    if task_id == "share_question_mask":
        question_length = int(params["mask"]["question_length"])
        return lambda b, h, q_idx, kv_idx: (kv_idx < question_length) | (
            (q_idx >= question_length) & (kv_idx <= q_idx)
        )

    if task_id == "sliding_window":
        window_size = int(params["mask"]["window_size"])
        return lambda b, h, q_idx, kv_idx: (kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)

    if task_id == "global_sliding_window":
        window_size = int(params["mask"]["window_size"])
        global_tokens = int(params["mask"]["global_tokens"])
        return lambda b, h, q_idx, kv_idx: ((kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)) | (
            kv_idx < global_tokens
        )

    raise KeyError(f"FlexAttention baseline does not support task {task_id!r}")


def _score_mod_for_task(task_id: str, params) -> Callable:
    if task_id == "softcap":
        import torch

        cap = float(params["score"]["softcap"])
        return lambda score, b, h, q_idx, kv_idx: cap * torch.tanh(score / cap)

    if task_id == "relative_position":
        rel = params["score"]["relative_position"]
        slope = float(rel["slope"])
        mode = rel["mode"]
        if mode == "signed_distance":
            return lambda score, b, h, q_idx, kv_idx: score + (q_idx - kv_idx).to(score.dtype) * slope
        if mode == "absolute_distance":
            return lambda score, b, h, q_idx, kv_idx: score + (q_idx - kv_idx).abs().to(score.dtype) * slope
        raise KeyError(f"unsupported relative position mode {mode!r}")

    return lambda score, b, h, q_idx, kv_idx: score


def _freeze(value):
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
