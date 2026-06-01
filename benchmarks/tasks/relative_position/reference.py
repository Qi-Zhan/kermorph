import math

import torch


def _expand_kv(k, v, q_heads: int):
    if k.shape[1] == q_heads:
        return k, v
    if q_heads % k.shape[1] != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={k.shape[1]}")
    repeats = q_heads // k.shape[1]
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _causal_mask(nq: int, nk: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    return k_idx <= q_idx


def _relative_position_bias(nq: int, nk: int, slope: float, mode: str, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    if mode == "signed_distance":
        return slope * (q_idx - k_idx)
    if mode == "absolute_distance":
        return slope * torch.abs(q_idx - k_idx)
    raise KeyError(f"unsupported relative position mode {mode!r}")


def reference(q, k, v, params):
    k, v = _expand_kv(k, v, q.shape[1])
    scale = 1.0 / math.sqrt(q.shape[-1])
    rel = params["score"]["relative_position"]
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    scores = scores + _relative_position_bias(
        scores.shape[-2], scores.shape[-1], float(rel["slope"]), rel["mode"], q.device
    ).to(scores.dtype)
    probs = torch.softmax(scores.masked_fill(~_causal_mask(scores.shape[-2], scores.shape[-1], q.device), float("-inf")), dim=-1)
    return torch.matmul(probs, v.float()).to(dtype=q.dtype)

