import torch


def source_reference(x, expert_weight, expert_bias, expert_ids, gate, params):
    weights = expert_weight[expert_ids]
    out = torch.bmm(x.float().unsqueeze(1), weights.float()).squeeze(1)
    return out.to(x.dtype)
