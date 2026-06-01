import math

import torch


def _expand_kv(k, v, q_heads: int):
    if k.shape[1] == q_heads:
        return k, v
    if q_heads % k.shape[1] != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={k.shape[1]}")
    repeats = q_heads // k.shape[1]
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _causal_blockwise_mask(nq: int, nk: int, block_size: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    same_block = (q_idx // block_size) == (k_idx // block_size)
    return same_block & (k_idx <= q_idx)


def reference(q, k, v, params):
    k, v = _expand_kv(k, v, q.shape[1])
    scale = 1.0 / math.sqrt(q.shape[-1])
    block_size = int(params["mask"]["block_size"])
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    mask = _causal_blockwise_mask(scores.shape[-2], scores.shape[-1], block_size, q.device)
    probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return torch.matmul(probs, v.float()).to(dtype=q.dtype)

