import torch
def source_reference(x,weight,bias,params):
    y=x.float()
    z=y-y.mean(dim=-1,keepdim=True)
    v=(z*z).mean(dim=-1,keepdim=True)
    return (z*torch.rsqrt(v+float(params["operation"]["eps"]))*weight.float()+bias.float()).to(x.dtype)
