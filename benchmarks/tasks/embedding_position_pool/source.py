import torch

import triton
import triton.language as tl


@triton.jit
def _embedding_position_pool_kernel(
    table,
    token_ids,
    position,
    pool_mask,
    output,
    batch: tl.constexpr,
    seq: tl.constexpr,
    dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch_id = tl.program_id(0)
    dim_block = tl.program_id(1)
    offsets_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = offsets_d < dim

    acc = tl.zeros((BLOCK_D,), tl.float32)
    count = tl.full((1,), 0.0, tl.float32)
    for seq_id in tl.range(0, seq):
        keep = tl.load(pool_mask + batch_id * seq + seq_id).to(tl.float32)
        token = tl.load(token_ids + batch_id * seq + seq_id)
        values = tl.load(table + token * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)
        pos = tl.load(position + seq_id * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)
        acc += (values + pos) * keep
        count += keep

    acc = acc / tl.maximum(count, 1.0)
    tl.store(output + batch_id * dim + offsets_d, acc, mask=valid_d)


def embedding_position_pool(table, token_ids, position, pool_mask, block_d: int = 64):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    output = torch.empty((batch, dim), device=table.device, dtype=table.dtype)
    grid = (batch, triton.cdiv(dim, block_d))
    _embedding_position_pool_kernel[grid](
        table,
        token_ids,
        position,
        pool_mask,
        output,
        batch,
        seq,
        dim,
        BLOCK_D=block_d,
    )
    return output


def run_kernmorph_source(table, token_ids, position, pool_mask, params):
    dim = int(table.shape[1])
    block_d = min(64, triton.next_power_of_2(dim))
    return embedding_position_pool(
        table.contiguous(),
        token_ids.contiguous(),
        position.contiguous(),
        pool_mask.to(table.dtype).contiguous(),
        block_d=block_d,
    )
