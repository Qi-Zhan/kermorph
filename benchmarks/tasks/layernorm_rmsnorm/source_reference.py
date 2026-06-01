import torch


def source_reference(x, residual, weight, bias, params):
    eps = float(params["operation"]["eps"])
    y = x.float()
    mean = y.mean(dim=-1, keepdim=True)
    var = (y - mean).pow(2).mean(dim=-1, keepdim=True)
    y = (y - mean) * torch.rsqrt(var + eps)
    return (y * weight.float() + bias.float()).to(x.dtype)
