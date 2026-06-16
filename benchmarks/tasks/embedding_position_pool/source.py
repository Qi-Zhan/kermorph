import torch

import triton
import triton.language as tl


@triton.jit
def _embedding_gather_kernel(
    table,
    token_ids,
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

    for seq_id in tl.range(0, seq):
        token = tl.load(token_ids + batch_id * seq + seq_id)
        values = tl.load(table + token * dim + offsets_d, mask=valid_d, other=0.0)
        tl.store(output + (batch_id * seq + seq_id) * dim + offsets_d, values, mask=valid_d)


def embedding_gather(table, token_ids, block_d: int = 64):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    output = torch.empty((batch, seq, dim), device=table.device, dtype=table.dtype)
    grid = (batch, triton.cdiv(dim, block_d))
    _embedding_gather_kernel[grid](
        table,
        token_ids,
        output,
        batch=batch,
        seq=seq,
        dim=dim,
        BLOCK_D=block_d,
    )
    return output


def run_kernmorph_source(table, token_ids, position, pool_mask, params):
    dim = int(table.shape[1])
    block_d = min(64, triton.next_power_of_2(dim))
    return embedding_gather(
        table.contiguous(),
        token_ids.contiguous(),
        block_d=block_d,
    )
