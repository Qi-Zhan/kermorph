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
    ADD_POSITION: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch_id = tl.program_id(0)
    dim_block = tl.program_id(1)

    offsets_s = tl.arange(0, BLOCK_S)
    offsets_d = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)

    valid_s = offsets_s < seq
    valid_d = offsets_d < dim

    tokens = tl.load(token_ids + batch_id * seq + offsets_s, mask=valid_s, other=0)

    values = tl.load(
        table + tokens[:, None] * dim + offsets_d[None, :],
        mask=valid_s[:, None] & valid_d[None, :],
        other=0.0,
    ).to(tl.float32)

    if ADD_POSITION:
        pos = tl.load(
            position + offsets_s[:, None] * dim + offsets_d[None, :],
            mask=valid_s[:, None] & valid_d[None, :],
            other=0.0,
        ).to(tl.float32)
        values += pos

    mask_vals = tl.load(
        pool_mask + batch_id * seq + offsets_s,
        mask=valid_s,
        other=0,
    ).to(tl.float32)

    weighted = values * mask_vals[:, None]
    numer = tl.sum(weighted, axis=0)
    denom = tl.sum(mask_vals, axis=0)
    denom = tl.maximum(denom, 1.0)

    result = numer / denom
    tl.store(output + batch_id * dim + offsets_d, result, mask=valid_d)


def embedding_masked_mean(
    table,
    token_ids,
    position,
    pool_mask,
    add_position: bool,
    block_s: int = 64,
    block_d: int = 64,
):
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
        ADD_POSITION=add_position,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
    )
    return output


def generated_kernel(table, token_ids, position, pool_mask, params):
    seq = int(token_ids.shape[1])
    dim = int(table.shape[1])
    block_s = min(64, triton.next_power_of_2(seq))
    block_d = min(64, triton.next_power_of_2(dim))
    add_position = bool(params["operation"]["position_embedding"])

    return embedding_masked_mean(
        table.contiguous(),
        token_ids.contiguous(),
        position.contiguous(),
        pool_mask.contiguous(),
        add_position=add_position,
        block_s=block_s,
        block_d=block_d,
    )


def run_kernmorph_source(table, token_ids, position, pool_mask, params):
    return generated_kernel(table, token_ids, position, pool_mask, params)
