import torch


def source_reference(x, mask, params):
    return torch.softmax(x.float(), dim=-1).to(x.dtype)
