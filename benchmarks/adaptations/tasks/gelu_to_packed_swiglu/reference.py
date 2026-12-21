import torch
import torch.nn.functional as F
def reference(z,params):
    d=z.shape[-1]//2
    return (F.silu(z[:,:d].float())*z[:,d:].float()).to(z.dtype)
