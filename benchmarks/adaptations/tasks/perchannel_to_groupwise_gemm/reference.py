import torch
def reference(a,qweight,scales,zero_points,bias,params):
    groups=torch.arange(qweight.shape[0],device=qweight.device)//int(params["operation"]["group_size"])
    weight=qweight.float()*scales[groups].float()
    return torch.matmul(a.float(),weight).to(a.dtype)
