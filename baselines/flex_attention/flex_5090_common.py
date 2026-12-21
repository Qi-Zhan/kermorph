from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any


_BLOCK_MASK_CACHE: dict[tuple[Any, ...], Any] = {}
_COMPILED_FLEX_CACHE: dict[tuple[Any, ...], Callable] = {}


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
    compiled = _cached_compiled_flex_attention(
        flex_attention,
        task_id,
        score_mod,
        block_mask,
        q,
        k,
        v,
        params,
        enable_gqa,
    )
    return compiled(q, k, v).to(dtype=q.dtype)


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
    mask_batch = None
    mask_heads = None
    key = (
        task_id,
        str(q.device),
        mask_batch,
        mask_heads,
        int(q.shape[-2]),
        int(k.shape[-2]),
        _freeze(params.get("mask", {})),
    )
    block_mask = _BLOCK_MASK_CACHE.get(key)
    if block_mask is None:
        block_mask = create_block_mask(
            mask_mod,
            B=mask_batch,
            H=mask_heads,
            Q_LEN=int(q.shape[-2]),
            KV_LEN=int(k.shape[-2]),
            device=q.device,
        )
        _BLOCK_MASK_CACHE[key] = block_mask
    return block_mask


def _cached_compiled_flex_attention(
    flex_attention: Callable,
    task_id: str,
    score_mod: Callable,
    block_mask,
    q,
    k,
    v,
    params,
    enable_gqa: bool,
) -> Callable:
    import torch

    scale = 1.0 / math.sqrt(q.shape[-1])
    key = (
        task_id,
        str(q.device),
        str(q.dtype),
        tuple(int(dim) for dim in q.shape),
        tuple(int(dim) for dim in k.shape),
        tuple(int(dim) for dim in v.shape),
        enable_gqa,
        _freeze(params.get("mask", {})),
        _freeze(params.get("score", {})),
    )
    compiled = _COMPILED_FLEX_CACHE.get(key)
    if compiled is not None:
        return compiled

    signature = inspect.signature(flex_attention)

    def run(query, key, value):
        kwargs: dict[str, Any] = {
            "block_mask": block_mask,
            "score_mod": score_mod,
        }
        if "scale" in signature.parameters:
            kwargs["scale"] = scale
        if enable_gqa and "enable_gqa" in signature.parameters:
            kwargs["enable_gqa"] = True
        return flex_attention(query, key, value, **kwargs)

    compiled = torch.compile(run, fullgraph=True, mode="max-autotune")
    _COMPILED_FLEX_CACHE[key] = compiled
    return compiled


def _mask_mod_for_task(task_id: str, params) -> Callable:
    if task_id in {"causal", "softcap", "relative_position"}:
        return lambda b, h, q_idx, kv_idx: kv_idx <= q_idx

    if task_id == "prefix_lm":
        prefix_length = int(params["mask"]["prefix_length"])
        return lambda b, h, q_idx, kv_idx, prefix_length=prefix_length: (kv_idx < prefix_length) | (kv_idx <= q_idx)

    if task_id == "causal_blockwise_mask":
        block_size = int(params["mask"]["block_size"])
        return lambda b, h, q_idx, kv_idx, block_size=block_size: (
            ((q_idx // block_size) == (kv_idx // block_size)) & (kv_idx <= q_idx)
        )

    if task_id == "share_question_mask":
        question_length = int(params["mask"]["question_length"])
        return lambda b, h, q_idx, kv_idx, question_length=question_length: (kv_idx < question_length) | (
            (q_idx >= question_length) & (kv_idx <= q_idx)
        )

    if task_id == "sliding_window":
        window_size = int(params["mask"]["window_size"])
        return lambda b, h, q_idx, kv_idx, window_size=window_size: (
            (kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)
        )

    if task_id == "global_sliding_window":
        window_size = int(params["mask"]["window_size"])
        global_tokens = int(params["mask"]["global_tokens"])
        return lambda b, h, q_idx, kv_idx, window_size=window_size, global_tokens=global_tokens: (
            ((kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)) | (kv_idx < global_tokens)
        )

    raise KeyError(f"FlexAttention baseline does not support task {task_id!r}")


def _score_mod_for_task(task_id: str, params) -> Callable:
    if task_id == "softcap":
        import torch

        cap = float(params["score"]["softcap"])
        return lambda score, b, h, q_idx, kv_idx, cap=cap: cap * torch.tanh(score / cap)

    if task_id == "relative_position":
        rel = params["score"]["relative_position"]
        slope = float(rel["slope"])
        mode = rel["mode"]
        if mode == "signed_distance":
            return lambda score, b, h, q_idx, kv_idx, slope=slope: (
                score + (q_idx - kv_idx).to(score.dtype) * slope
            )
        if mode == "absolute_distance":
            return lambda score, b, h, q_idx, kv_idx, slope=slope: (
                score + (q_idx - kv_idx).abs().to(score.dtype) * slope
            )
        raise KeyError(f"unsupported relative position mode {mode!r}")

    return lambda score, b, h, q_idx, kv_idx: score


def _freeze(value):
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
