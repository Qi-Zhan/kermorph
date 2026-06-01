import torch


def source_reference(a, b, bias, params):
    return torch.matmul(a.float(), b.float()).to(a.dtype)
