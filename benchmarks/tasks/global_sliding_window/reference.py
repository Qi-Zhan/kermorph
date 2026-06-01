import math

import torch


def _expand_kv(k, v, q_heads: int):
    if k.shape[1] == q_heads:
        return k, v
    if q_heads % k.shape[1] != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={k.shape[1]}")
    repeats = q_heads // k.shape[1]
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _global_sliding_window_mask(nq: int, nk: int, window_size: int, global_tokens: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    local = (k_idx <= q_idx) & ((q_idx - k_idx) < window_size)
    global_visible = k_idx < global_tokens
    return local | global_visible


def reference(q, k, v, params):
    k, v = _expand_kv(k, v, q.shape[1])
    scale = 1.0 / math.sqrt(q.shape[-1])
    mask_cfg = params["mask"]
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    mask = _global_sliding_window_mask(
        scores.shape[-2],
        scores.shape[-1],
        int(mask_cfg["window_size"]),
        int(mask_cfg["global_tokens"]),
        q.device,
    )
    probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return torch.matmul(probs, v.float()).to(dtype=q.dtype)

