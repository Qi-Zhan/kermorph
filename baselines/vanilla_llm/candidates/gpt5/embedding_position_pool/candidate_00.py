import torch

import triton
import triton.language as tl


@triton.jit
def _masked_mean_embedding_kernel(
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

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    denom = 0.0

    for s in tl.static_range(0, seq):
        mask = tl.load(pool_mask + batch_id * seq + s)
        active = tl.where(mask, 1.0, 0.0)
        denom += active

        token = tl.load(token_ids + batch_id * seq + s).to(tl.int32)
        values = tl.load(table + token * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)

        if POSITION_EMBEDDING:
            values += tl.load(position + s * dim + offsets_d, mask=valid_d, other=0.0).to(tl.float32)

        acc += values * active

    denom = tl.maximum(denom, 1.0)
    out = acc / denom
    tl.store(output + batch_id * dim + offsets_d, out, mask=valid_d)


def masked_mean_embedding(table, token_ids, position, pool_mask, params, block_d: int = 64):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    output = torch.empty((batch, dim), device=table.device, dtype=table.dtype)
    grid = (batch, triton.cdiv(dim, block_d))
    position_embedding = bool(params["operation"]["position_embedding"])
    _masked_mean_embedding_kernel[grid](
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
    return masked_mean_embedding(
        table.contiguous(),
        token_ids.contiguous(),
        position.contiguous(),
        pool_mask.contiguous(),
        params,
        block_d=block_d,
    )


def generated_kernel(*task_inputs):
    return run_kernmorph_source(*task_inputs)
