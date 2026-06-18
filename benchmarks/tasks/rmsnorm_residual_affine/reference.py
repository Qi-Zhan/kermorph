import torch


def reference(x, residual, weight, bias, params):
    op = params["operation"]
    y = x.float() + residual.float() * float(op["residual_scale"])
    rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + float(op["eps"]))
    y = y * rms
    if bool(op["affine"]):
        y = y * weight.float() + bias.float()
    return y.to(x.dtype)
