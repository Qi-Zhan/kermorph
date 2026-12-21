import torch
import torch.nn.functional as F
def source_reference(z,params):
    return F.gelu(z.float(),approximate="none").to(z.dtype)
