import torch
import triton
import triton.language as tl

@triton.jit
def _kernmorph_delta_0_kernel(__source_arg0, __source_arg1, position, pool_mask, __out, reduce_extent: tl.constexpr, output_dim: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    batch_id = tl.program_id(0)
    dim_block = tl.program_id(1)
    offs_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = offs_d < output_dim
    __acc_buf0 = tl.zeros((BLOCK_D,), tl.float32)
    __acc_buf1 = 0.0
    for __r_start in range(0, reduce_extent, BLOCK_R):
        offs_r = __r_start + tl.arange(0, BLOCK_R)
        valid_r = offs_r < reduce_extent
        __acc_buf0 += tl.sum((tl.load(__source_arg0 + (tl.load(__source_arg1 + (batch_id * reduce_extent + offs_r[:, None]), mask=valid_r[:, None], other=0) * output_dim + offs_d[None, :]), mask=valid_r[:, None] & valid_d[None, :], other=0.0).to(tl.float32) + tl.load(position + (offs_r[:, None] * output_dim + offs_d[None, :]), mask=valid_r[:, None] & valid_d[None, :], other=0.0).to(tl.float32)) * tl.load(pool_mask + (batch_id * reduce_extent + offs_r[:, None]), mask=valid_r[:, None], other=0.0).to(tl.float32).to(tl.float32), axis=0)
        __acc_buf1 += tl.sum(tl.load(pool_mask + (batch_id * reduce_extent + offs_r), mask=valid_r, other=0.0).to(tl.float32).to(tl.float32), axis=0)
    __result = __acc_buf0 / tl.maximum(__acc_buf1, 1.0)
    tl.store(__out + batch_id * output_dim + offs_d, __result, mask=valid_d)

def _kernmorph_delta_0(__source_arg0, __source_arg1, position, pool_mask):
    __batch = int(__source_arg1.shape[0])
    __seq = int(__source_arg1.shape[1])
    __dim = int(__source_arg0.shape[1])
    __out = torch.empty((__batch, __dim), device=__source_arg0.device, dtype=__source_arg0.dtype)
    __block_d = min(64, triton.next_power_of_2(__dim))
    __block_r = min(128, triton.next_power_of_2(__seq))
    __grid = (__batch, triton.cdiv(__dim, __block_d))
    _kernmorph_delta_0_kernel[__grid](__source_arg0, __source_arg1, position, pool_mask, __out, reduce_extent=__seq, output_dim=__dim, BLOCK_R=__block_r, BLOCK_D=__block_d)
    return __out

@triton.jit
def _embedding_gather_kernel(table, token_ids, output, seq: tl.constexpr, dim: tl.constexpr, BLOCK_D: tl.constexpr):
    batch_id = tl.program_id(0)
    dim_block = tl.program_id(1)
    seq_id = tl.program_id(2)
    offsets_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = offsets_d < dim
    token = tl.load(token_ids + batch_id * seq + seq_id)
    values = tl.load(table + token * dim + offsets_d, mask=valid_d, other=0.0)
    tl.store(output + (batch_id * seq + seq_id) * dim + offsets_d, values, mask=valid_d)

def embedding_gather(table, token_ids, block_d: int=64):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    output = torch.empty((batch, seq, dim), device=table.device, dtype=table.dtype)
    grid = (batch, triton.cdiv(dim, block_d), seq)
    _embedding_gather_kernel[grid](table, token_ids, output, seq=seq, dim=dim, BLOCK_D=block_d)
    return output

def generated_kernel(table, token_ids, position, pool_mask, params):
    dim = int(table.shape[1])
    block_d = min(64, triton.next_power_of_2(dim))
    return _kernmorph_delta_0(table.contiguous(), token_ids.contiguous(), position, pool_mask)
