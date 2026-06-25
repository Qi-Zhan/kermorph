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
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    USE_POSITION: tl.constexpr,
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

    if USE_POSITION:
        pos_values = tl.load(
            position + offsets_s[:, None] * dim + offsets_d[None, :],
            mask=valid_s[:, None] & valid_d[None, :],
            other=0.0,
        ).to(tl.float32)
        values += pos_values

    mask_vals = tl.load(
        pool_mask + batch_id * seq + offsets_s,
        mask=valid_s,
        other=0,
    ).to(tl.float32)

    weighted = values * mask_vals[:, None]
    sums = tl.sum(weighted, axis=0)

    denom = tl.sum(mask_vals, axis=0)
    denom = tl.maximum(denom, 1.0)

    result = sums / denom

    tl.store(
        output + batch_id * dim + offsets_d,
        result,
        mask=valid_d,
    )


def embedding_masked_mean(table, token_ids, position, pool_mask, use_position: bool, block_d: int = 64):
    batch, seq = token_ids.shape
    dim = table.shape[1]

    output = torch.empty((batch, dim), device=table.device, dtype=table.dtype)

    block_s = triton.next_power_of_2(seq)
    grid = (batch, triton.cdiv(dim, block_d))

    _embedding_masked_mean_kernel[grid](
        table,
        token_ids,
        position,
        pool_mask,
        output,
        seq=seq,
        dim=dim,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
        USE_POSITION=use_position,
    )
    return output


def run_kernmorph_source(table, token_ids, position, pool_mask, params):
    dim = int(table.shape[1])
    block_d = min(64, triton.next_power_of_2(dim))
    use_position = bool(params["operation"]["position_embedding"])
    return embedding_masked_mean(
        table.contiguous(),
        token_ids.contiguous(),
        position.contiguous(),
        pool_mask.contiguous(),
        use_position=use_position,
        block_d=block_d,
    )


def generated_kernel(*task_inputs):
    return run_kernmorph_source(*task_inputs)
