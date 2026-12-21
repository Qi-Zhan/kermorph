import torch

CASE = 'attention_qknorm'
WITNESS = [1, 2, 2, 64, 32]
ACCEPTANCE = [1, 4, 4, 128, 64]

def make_inputs(spec, model, seq_len, dtype, device, seed):
    return make_case_inputs(ACCEPTANCE, dtype, device, seed)

def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=256, model=None):
    return make_case_inputs(WITNESS, dtype, device, seed)

def make_case_inputs(shape, dtype="fp16", device="cuda", seed=101, pattern="gaussian"):
    dt = {"fp16":torch.float16,"fp32":torch.float32,"bf16":torch.bfloat16}[dtype]
    g = torch.Generator(device="cpu").manual_seed(seed)
    def rand(*dims):
        # Generate on CPU, then transfer: deterministic values across devices.
        return torch.randn(tuple(dims), generator=g, dtype=torch.float32).to(device=device,dtype=dt)
    params = {"operation": {"eps":1.e-5}, "seed": seed}
    if CASE == "rms_to_layernorm":
        m,n = shape
        x=rand(m,n); residual=torch.zeros_like(x); w=rand(n); bias=rand(n)*0.05
        if pattern == "constant_rows": x = rand(m,1).expand(m,n).contiguous()
        elif pattern == "offset_low_variance": x = (rand(m,n)*0.002+2).to(dt)
        elif pattern == "alternating":
            x = (torch.arange(n,device=device)%2*2-1).to(dt).expand(m,n).contiguous()
        return x,residual,w,bias,params
    if CASE == "attention_qknorm":
        batch,hq,hkv,length,d = shape
        q=rand(batch,hq,length,d); k=rand(batch,hkv,length,d); v=rand(batch,hkv,length,d)
        params["operation"]={"tau":2.0,"eps":1.e-6}
        if pattern == "zero_qk": q.zero_(); k.zero_()
        elif pattern == "heterogeneous_scale":
            scale=torch.where(torch.arange(length,device=device)%2==0,0.25,4.0).to(dt)
            q=q*scale[None,None,:,None]; k=k*scale.flip(0)[None,None,:,None]
        elif pattern == "sparse_rows":
            q[:,:,::3,:]=0; k[:,:,::5,:]=0
        return q,k,v,params
    if CASE == "moe_top1_to_top2":
        tokens,k,n,experts=shape
        assert tokens%experts==0
        x=rand(tokens,k)/k**0.25; weights=rand(experts,k,n)/k**0.25
        ids=(torch.arange(tokens,device=device)//(tokens//experts)).long()
        ids2=torch.randint(experts,(tokens,),generator=g).to(device)
        gate=torch.softmax(torch.randn((tokens,2),generator=g),-1).to(device)
        if pattern=="same_expert": ids2=ids.clone()
        elif pattern=="second_only": gate[:,0]=0; gate[:,1]=1
        elif pattern=="zero_x": x.zero_()
        return x,weights,ids2,ids,gate,params
    if CASE == "gemm_row_softmax":
        m,k,n=shape
        a=rand(m,k)/k**0.25; b=rand(k,n)/k**0.25; bias=torch.zeros(n,device=device,dtype=dt)
        if pattern=="zero_a": a.zero_()
        elif pattern=="column_outlier": b[:,0] = 4*b[:,0]
        elif pattern=="alternating":
            b = b * (torch.arange(n,device=device)%2*2-1).to(dt)[None,:]
        return a,b,bias,params
    raise KeyError(CASE)
