# Extracted unchanged from Triton v3.4.0; see provenance.json and triton-LICENSE.
import torch
import triton
import triton.language as tl

@triton.jit
def _layer_norm_fwd_fused(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride,  # how much to increase the pointer when moving by 1 row
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    Y += row * stride
    X += row * stride
    # Compute mean
    mean = 0
    _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        a = tl.load(X + cols, mask=cols < N, other=0.).to(tl.float32)
        _mean += a
    mean = tl.sum(_mean, axis=0) / N
    # Compute variance
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + cols, mask=cols < N, other=0.).to(tl.float32)
        x = tl.where(cols < N, x - mean, 0.)
        _var += x * x
    var = tl.sum(_var, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    # Write mean / rstd
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(W + cols, mask=mask)
        b = tl.load(B + cols, mask=mask)
        x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)
        x_hat = (x - mean) * rstd
        y = x_hat * w + b
        # Write output
        tl.store(Y + cols, y, mask=mask)


def run_kernmorph_source(x, weight, bias, params):
    x=x.detach().contiguous()
    weight=weight.detach().contiguous()
    bias=bias.detach().contiguous()
    y=torch.empty_like(x)
    x_arg=x.reshape(-1,x.shape[-1])
    m,n=x_arg.shape
    mean=torch.empty((m,),dtype=torch.float32,device=x.device)
    rstd=torch.empty((m,),dtype=torch.float32,device=x.device)
    max_fused_size=65536//x.element_size()
    block_size=min(max_fused_size,triton.next_power_of_2(n))
    if n>block_size:raise RuntimeError("Feature dimension exceeds original source limit")
    num_warps=min(max(block_size//256,1),8)
    _layer_norm_fwd_fused[(m,)](x_arg,y,weight,bias,mean,rstd,x_arg.stride(0),n,
                              float(params["operation"]["eps"]),
                              BLOCK_SIZE=block_size,num_warps=num_warps,num_ctas=1)
    return y
