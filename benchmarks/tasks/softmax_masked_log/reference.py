import torch


def reference(x, mask, params):
    scale = float(params["operation"]["scale"])
    masked = x.float().mul(scale).masked_fill(~mask, -float("inf"))
    log_probs = torch.log_softmax(masked, dim=-1)
    masked_value = float(params["operation"]["masked_output"])
    return torch.where(mask, log_probs, torch.full_like(log_probs, masked_value)).to(x.dtype)
