from __future__ import annotations

import math
from typing import Any

import torch


_STATIC_CACHE: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}


def eager_attention(q, k, v, params):
    static = _cached_static_tensors(q, k, params)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = _gqa_scores(q, k, scale)
    scores = _apply_score_mod(scores, static, params)
    weights = _normalize(scores, static["mask"], params)
    return _gqa_weighted_value(weights, v).to(dtype=q.dtype)


def _gqa_scores(q, k, scale: float):
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    if q_heads == kv_heads:
        return torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    batch, _, q_len, head_dim = q.shape
    group_size = q_heads // kv_heads
    q_grouped = q.float().view(batch, kv_heads, group_size, q_len, head_dim)
    scores = torch.matmul(q_grouped, k.float().unsqueeze(2).transpose(-1, -2)) * scale
    return scores.reshape(batch, q_heads, q_len, int(k.shape[-2]))


def _gqa_weighted_value(weights, v):
    q_heads = int(weights.shape[1])
    kv_heads = int(v.shape[1])
    if q_heads == kv_heads:
        return torch.matmul(weights, v.float())
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    batch, _, q_len, kv_len = weights.shape
    group_size = q_heads // kv_heads
    weights_grouped = weights.view(batch, kv_heads, group_size, q_len, kv_len)
    out = torch.matmul(weights_grouped, v.float().unsqueeze(2))
    return out.reshape(batch, q_heads, q_len, int(v.shape[-1]))


def _apply_score_mod(scores, static: dict[str, torch.Tensor], params):
    score_cfg = params.get("score", {})
    if "softcap" in score_cfg:
        cap = float(score_cfg["softcap"])
        scores = cap * torch.tanh(scores / cap)
    rel = score_cfg.get("relative_position")
    if rel is not None:
        scores = scores + static["relative_position_bias"].to(scores.dtype)
    return scores


def _normalize(scores, mask: torch.Tensor, params):
    norm = params.get("norm", {})
    norm_type = norm.get("type", "softmax")
    if norm_type == "softmax":
        return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    if norm_type == "relu":
        return torch.relu(scores).masked_fill(~mask, 0.0) / scores.shape[-1]
    if norm_type == "sigmoid":
        return torch.sigmoid(scores).masked_fill(~mask, 0.0) / scores.shape[-1]
    raise KeyError(f"unsupported attention norm {norm_type!r}")


def _cached_static_tensors(q, k, params):
    q_len = int(q.shape[-2])
    kv_len = int(k.shape[-2])
    key = (
        str(q.device),
        q_len,
        kv_len,
        _freeze(params.get("mask", {})),
        _freeze(params.get("score", {}).get("relative_position")),
    )
    cached = _STATIC_CACHE.get(key)
    if cached is not None:
        return cached

    mask = _make_mask(q_len, kv_len, params.get("mask", {}), q.device)
    static = {"mask": mask}
    rel = params.get("score", {}).get("relative_position")
    if rel is not None:
        static["relative_position_bias"] = _relative_position_bias(
            q_len,
            kv_len,
            float(rel["slope"]),
            rel["mode"],
            q.device,
        )
    _STATIC_CACHE[key] = static
    return static


def _make_mask(q_len: int, kv_len: int, mask_cfg, device):
    mask_type = mask_cfg.get("type")
    q_idx = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
    if mask_type == "causal":
        return kv_idx <= q_idx
    if mask_type == "prefix_lm":
        prefix_length = int(mask_cfg["prefix_length"])
        return (kv_idx < prefix_length) | (kv_idx <= q_idx)
    if mask_type == "share_question":
        question_length = int(mask_cfg["question_length"])
        question_context = kv_idx < question_length
        response_history = (q_idx >= question_length) & (kv_idx <= q_idx)
        return question_context | response_history
    if mask_type == "sliding_window":
        window_size = int(mask_cfg["window_size"])
        return (kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)
    if mask_type == "global_sliding_window":
        window_size = int(mask_cfg["window_size"])
        global_tokens = int(mask_cfg["global_tokens"])
        local = (kv_idx <= q_idx) & ((q_idx - kv_idx) < window_size)
        return local | (kv_idx < global_tokens)
    if mask_type == "causal_blockwise":
        block_size = int(mask_cfg["block_size"])
        same_block = (q_idx // block_size) == (kv_idx // block_size)
        return same_block & (kv_idx <= q_idx)
    raise KeyError(f"unsupported attention mask {mask_type!r}")


def _relative_position_bias(q_len: int, kv_len: int, slope: float, mode: str, device):
    q_idx = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
    if mode == "signed_distance":
        return (slope * (q_idx - kv_idx)).to(torch.float32)
    if mode == "absolute_distance":
        return (slope * torch.abs(q_idx - kv_idx)).to(torch.float32)
    raise KeyError(f"unsupported relative position mode {mode!r}")


def _freeze(value):
    if isinstance(value, dict):
        return tuple((key, _freeze(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
