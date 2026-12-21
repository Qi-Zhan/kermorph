import torch
def reference(x,weight,bias,params):
    y=x.float()
    rms=torch.rsqrt((y*y).mean(dim=-1,keepdim=True)+float(params["operation"]["eps"]))
    return (y*rms*weight.float()+bias.float()).to(x.dtype)
