import torch
import torch.nn.functional as F


def reference(x, coeffs, params):
    dilation = int(params["operation"]["dilation"])
    left = torch.zeros_like(x)
    right = torch.zeros_like(x)
    if dilation < x.shape[1]:
        left[:, dilation:] = x[:, :-dilation]
        right[:, :-dilation] = x[:, dilation:]
    out = coeffs[0].float() * left.float()
    out = out + coeffs[1].float() * x.float()
    out = out + coeffs[2].float() * right.float()
    if params["operation"]["activation"] == "relu":
        out = F.relu(out)
    return out.to(x.dtype)
