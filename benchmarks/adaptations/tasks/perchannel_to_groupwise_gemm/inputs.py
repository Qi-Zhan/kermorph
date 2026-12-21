import torch
CASE='perchannel_to_groupwise_gemm'
WITNESS=[32, 128, 64, 32]
ACCEPTANCE=[64, 256, 128, 64]
def make_kernmorph_inputs(device="cpu",dtype="fp32",seed=17,seq_len=256,model=None):
    return make_case_inputs(WITNESS,dtype,device,seed)
def make_inputs(spec,model,seq_len,dtype,device,seed):
    return make_case_inputs(ACCEPTANCE,dtype,device,seed)
def make_case_inputs(shape,dtype="fp16",device="cuda",seed=101,pattern="gaussian"):
    dt={"fp16":torch.float16,"fp32":torch.float32}[dtype]
    g=torch.Generator(device="cpu").manual_seed(seed)
    def rand(*dims):
        return torch.randn(tuple(dims),generator=g).to(device=device,dtype=dt)
    if CASE=="layernorm_to_rmsnorm":
        m,n=shape
        x=rand(m,n); w=rand(n); b=rand(n)*0.05
        if pattern=="constant_rows":x=rand(m,1).expand(m,n).contiguous()
        elif pattern=="offset_low_variance":x=(rand(m,n)*0.002+2).to(dt)
        elif pattern=="alternating":x=(torch.arange(n,device=device)%2*2-1).to(dt).expand(m,n).contiguous()
        return x,w,b,{"operation":{"eps":1.e-5}}
    if CASE=="gelu_to_packed_swiglu":
        rows,d=shape
        z=rand(rows,2*d)
        if pattern=="gate_zero":z[:,:d]=0
        elif pattern=="value_zero":z[:,d:]=0
        elif pattern=="opposite_sign":z[:,d:]=-z[:,:d]
        return z,{}
    if CASE=="perchannel_to_groupwise_gemm":
        m,k,n,group_size=shape
        assert k%group_size==0 and k//group_size>=2
        a=rand(m,k)/k**0.25
        q=torch.randint(-127,128,(k,n),generator=g,dtype=torch.int8).to(device)
        scales=(torch.rand((k//group_size,n),generator=g)*0.08+0.02).to(device)
        if pattern=="channel_uniform":scales=scales[0:1].expand_as(scales).clone()
        elif pattern=="alternating_groups":
            scale=torch.where(torch.arange(k//group_size)%2==0,0.02,0.10)
            scales=scale[:,None].expand_as(scales.cpu()).clone().to(device)
        elif pattern=="zero_a":a.zero_()
        zeros=torch.zeros(n,device=device,dtype=torch.int8)
        bias=torch.zeros(n,device=device,dtype=torch.float32)
        return a,q,scales,zeros,bias,{"operation":{"group_size":group_size}}
    raise KeyError(CASE)
