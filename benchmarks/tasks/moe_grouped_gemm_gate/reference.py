import torch


def reference(x, expert_weight, expert_bias, expert_ids, gate, params):
    weights = expert_weight[expert_ids]
    out = torch.bmm(x.float().unsqueeze(1), weights.float()).squeeze(1)
    if bool(params["operation"]["bias"]):
        out = out + expert_bias[expert_ids].float()
    if bool(params["operation"]["gate_scaling"]):
        out = out * gate.float().unsqueeze(-1)
    return out.to(x.dtype)
