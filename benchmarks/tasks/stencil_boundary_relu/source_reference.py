import torch


def source_reference(x, coeffs, params):
    left = torch.zeros_like(x)
    right = torch.zeros_like(x)
    left[:, 1:] = x[:, :-1]
    right[:, :-1] = x[:, 1:]
    out = coeffs[0].float() * left.float()
    out = out + coeffs[1].float() * x.float()
    out = out + coeffs[2].float() * right.float()
    return out.to(x.dtype)
