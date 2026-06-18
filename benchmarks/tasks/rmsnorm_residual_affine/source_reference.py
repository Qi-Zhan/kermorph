import torch


def source_reference(x, residual, weight, bias, params):
    eps = float(params["operation"]["eps"])
    y = x.float()
    rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * rms * weight.float()).to(x.dtype)
