import torch

import triton
import triton.language as tl


@triton.jit
def _embedding_masked_mean_kernel(
    table,
    token_ids,
    position,
    pool_mask,
    output,
    seq: tl.constexpr,
    dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POSITION_EMBEDDING: tl.constexpr,
):
    batch_id = tl.program_id(0)
    dim_block = tl.program_id(1)

    offsets_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = offsets_d < dim

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    denom = tl.full((), 0.0, dtype=tl.float32)

    for seq_id in range(0, seq):
        mask_val = tl.load(pool_mask + batch_id * seq + seq_id).to(tl.float32)
        denom += mask_val

        token = tl.load(token_ids + batch_id * seq + seq_id)
        values = tl.load(table + token * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)

        if POSITION_EMBEDDING:
            pos_values = tl.load(position + seq_id * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)
            values += pos_values

        acc += values * mask_val

    denom = tl.maximum(denom, 1.0)
    result = acc / denom

    tl.store(output + batch_id * dim + offsets_d, result, mask=valid_d)


def embedding_masked_mean(table, token_ids, position, pool_mask, position_embedding: bool, block_d: int = 64):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    output = torch.empty((batch, dim), device=table.device, dtype=table.dtype)

    grid = (batch, triton.cdiv(dim, block_d))
    _embedding_masked_mean_kernel[grid](
        table,
        token_ids,
        position,
        pool_mask,
        output,
        seq=seq,
        dim=dim,
        BLOCK_D=block_d,
        POSITION_EMBEDDING=position_embedding,
    )
    return output


def run_kernmorph_source(table, token_ids, position, pool_mask, params):
    dim = int(table.shape[1])
    block_d = min(64, triton.next_power_of_2(dim))
    position_embedding = bool(params["operation"]["position_embedding"])
    return embedding_masked_mean(
        table.contiguous(),
        token_ids.contiguous(),
        position.contiguous(),
        pool_mask.contiguous(),
        position_embedding=position_embedding,
        block_d=block_d,
    )


def generated_kernel(*task_inputs):
    return run_kernmorph_source(*task_inputs)
