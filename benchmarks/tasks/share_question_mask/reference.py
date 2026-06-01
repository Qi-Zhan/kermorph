import math

import torch


def _expand_kv(k, v, q_heads: int):
    if k.shape[1] == q_heads:
        return k, v
    if q_heads % k.shape[1] != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={k.shape[1]}")
    repeats = q_heads // k.shape[1]
    return k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)


def _share_question_mask(nq: int, nk: int, question_length: int, device):
    q_idx = torch.arange(nq, device=device).view(1, 1, nq, 1)
    k_idx = torch.arange(nk, device=device).view(1, 1, 1, nk)
    question_context = k_idx < question_length
    response_history = (q_idx >= question_length) & (k_idx <= q_idx)
    return question_context | response_history


def reference(q, k, v, params):
    k, v = _expand_kv(k, v, q.shape[1])
    scale = 1.0 / math.sqrt(q.shape[-1])
    question_length = int(params["mask"]["question_length"])
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    mask = _share_question_mask(scores.shape[-2], scores.shape[-1], question_length, q.device)
    probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
    return torch.matmul(probs, v.float()).to(dtype=q.dtype)

