import torch
def reference(q,k,v,params):
    repeats=q.shape[1]//k.shape[1]
    if repeats != 1:
        k=k.repeat_interleave(repeats,dim=1); v=v.repeat_interleave(repeats,dim=1)
    qf=q.float(); kf=k.float()
    eps=float(params["operation"]["eps"]); tau=float(params["operation"]["tau"])
    qn=qf/torch.sqrt((qf*qf).sum(dim=-1,keepdim=True)).clamp_min(eps)
    kn=kf/torch.sqrt((kf*kf).sum(dim=-1,keepdim=True)).clamp_min(eps)
    scores=torch.matmul(qn,kn.transpose(-1,-2))*tau
    return torch.matmul(torch.softmax(scores,dim=-1),v.float()).to(q.dtype)
