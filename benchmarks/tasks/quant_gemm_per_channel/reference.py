import torch
import torch.nn.functional as F


def reference(a, qweight, scales, zero_points, bias, params):
    weight = (qweight.float() - zero_points.float().view(1, -1)) * scales.float().view(1, -1)
    out = torch.matmul(a.float(), weight) + bias.float()
    if "relu" in params["operation"]["epilogue"]:
        out = F.relu(out)
    return out.to(a.dtype)
