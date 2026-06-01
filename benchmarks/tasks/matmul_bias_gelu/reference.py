import torch
import torch.nn.functional as F


def reference(a, b, bias, params):
    scale = float(params["operation"]["scale"])
    out = torch.matmul(a.float(), b.float())
    out = out * scale + bias.float()
    return F.gelu(out).to(a.dtype)
