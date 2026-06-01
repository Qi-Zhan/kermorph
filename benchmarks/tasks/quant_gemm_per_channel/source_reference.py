import torch


def source_reference(a, qweight, scales, zero_points, bias, params):
    weight = qweight.float() * scales.float().view(1, -1)
    return torch.matmul(a.float(), weight).to(a.dtype)
