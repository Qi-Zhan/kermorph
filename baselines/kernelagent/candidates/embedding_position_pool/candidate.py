import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_D": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
    ],
    key=["seq", "dim"],
)
@triton.jit
def _embedding_position_pool_partial_kernel(
    table_ptr,
    token_ids_ptr,
    position_ptr,
    pool_mask_ptr,
    partial_ptr,
    count_ptr,
    table_stride_vocab,
    table_stride_dim,
    token_stride_batch,
    token_stride_seq,
    position_stride_seq,
    position_stride_dim,
    mask_stride_batch,
    mask_stride_seq,
    partial_stride_batch,
    partial_stride_tile,
    partial_stride_dim,
    count_stride_batch,
    count_stride_tile,
    seq: tl.constexpr,
    dim: tl.constexpr,
    SEQ_TILE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    dim_block = tl.program_id(axis=0)
    tile_id = tl.program_id(axis=1)
    batch_id = tl.program_id(axis=2)

    seq_offsets = tile_id * SEQ_TILE + tl.arange(0, SEQ_TILE)
    dim_offsets = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)

    seq_mask = seq_offsets < seq
    dim_mask = dim_offsets < dim

    mask_ptrs = (
        pool_mask_ptr
        + batch_id * mask_stride_batch
        + seq_offsets * mask_stride_seq
    )
    keep = tl.load(mask_ptrs, mask=seq_mask, other=0)
    keep_f32 = keep.to(tl.float32)

    active_mask = (
        seq_mask[:, None]
        & keep[:, None]
        & dim_mask[None, :]
    )

    token_ptrs = (
        token_ids_ptr
        + batch_id * token_stride_batch
        + seq_offsets * token_stride_seq
    )
    tokens = tl.load(token_ptrs, mask=seq_mask, other=0)

    table_ptrs = (
        table_ptr
        + tokens[:, None] * table_stride_vocab
        + dim_offsets[None, :] * table_stride_dim
    )
    embeddings = tl.load(
        table_ptrs,
        mask=active_mask,
        other=0.0,
        cache_modifier=".cg",
    ).to(tl.float32)

    position_ptrs = (
        position_ptr
        + seq_offsets[:, None] * position_stride_seq
        + dim_offsets[None, :] * position_stride_dim
    )
    position_values = tl.load(
        position_ptrs,
        mask=active_mask,
        other=0.0,
    ).to(tl.float32)

    partial = tl.sum(embeddings + position_values, axis=0)
    valid_count = tl.sum(keep_f32, axis=0)

    partial_ptrs = (
        partial_ptr
        + batch_id * partial_stride_batch
        + tile_id * partial_stride_tile
        + dim_offsets * partial_stride_dim
    )
    tl.store(partial_ptrs, partial.to(partial_ptr.dtype.element_ty), mask=dim_mask)

    count_ptrs = (
        count_ptr
        + batch_id * count_stride_batch
        + tile_id * count_stride_tile
    )
    tl.store(
        count_ptrs,
        valid_count.to(tl.int32),
        mask=dim_block == 0,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_D": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_D": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_D": 256}, num_warps=8, num_stages=2),
    ],
    key=["num_tiles", "dim"],
)
@triton.jit
def _embedding_position_pool_reduce_kernel(
    partial_ptr,
    count_ptr,
    output_ptr,
    partial_stride_batch,
    partial_stride_tile,
    partial_stride_dim,
    count_stride_batch,
    count_stride_tile,
    output_stride_batch,
    output_stride_dim,
    num_tiles: tl.constexpr,
    dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    dim_block = tl.program_id(axis=0)
    batch_id = tl.program_id(axis=1)

    dim_offsets = dim_block * BLOCK_D + tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < dim

    accum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    valid_count = tl.zeros((), dtype=tl.float32)

    for tile_id in tl.range(0, num_tiles):
        partial_ptrs = (
            partial_ptr
            + batch_id * partial_stride_batch
            + tile_id * partial_stride_tile
            + dim_offsets * partial_stride_dim
        )
        accum += tl.load(
            partial_ptrs,
            mask=dim_mask,
            other=0.0,
        ).to(tl.float32)

        count_ptrs = (
            count_ptr
            + batch_id * count_stride_batch
            + tile_id * count_stride_tile
        )
        valid_count += tl.load(count_ptrs).to(tl.float32)

    denominator = tl.maximum(valid_count, 1.0)
    result = accum / denominator

    output_ptrs = (
        output_ptr
        + batch_id * output_stride_batch
        + dim_offsets * output_stride_dim
    )
    tl.store(
        output_ptrs,
        result.to(output_ptr.dtype.element_ty),
        mask=dim_mask,
    )


def kernel_function(table, token_ids, position, pool_mask):
    batch, seq = token_ids.shape
    dim = table.shape[1]
    seq_tile = 32
    num_tiles = triton.cdiv(seq, seq_tile)

    partial_dtype = table.dtype if table.dtype == torch.float16 else torch.float32

    partial = torch.empty(
        (batch, num_tiles, dim),
        device=table.device,
        dtype=partial_dtype,
    )
    counts = torch.empty(
        (batch, num_tiles),
        device=table.device,
        dtype=torch.int32,
    )
    output = torch.empty(
        (batch, dim),
        device=table.device,
        dtype=table.dtype,
    )

    partial_grid = lambda meta: (
        triton.cdiv(dim, meta["BLOCK_D"]),
        num_tiles,
        batch,
    )

    _embedding_position_pool_partial_kernel[partial_grid](
        table,
        token_ids,
        position,
        pool_mask,
        partial,
        counts,
        table_stride_vocab=table.stride(0),
        table_stride_dim=table.stride(1),
        token_stride_batch=token_ids.stride(0),
        token_stride_seq=token_ids.stride(1),
        position_stride_seq=position.stride(0),
        position_stride_dim=position.stride(1),
        mask_stride_batch=pool_mask.stride(0),
        mask_stride_seq=pool_mask.stride(1),
        partial_stride_batch=partial.stride(0),
        partial_stride_tile=partial.stride(1),
        partial_stride_dim=partial.stride(2),
        count_stride_batch=counts.stride(0),
        count_stride_tile=counts.stride(1),
        seq=seq,
        dim=dim,
        SEQ_TILE=seq_tile,
    )

    reduce_grid = lambda meta: (
        triton.cdiv(dim, meta["BLOCK_D"]),
        batch,
    )

    _embedding_position_pool_reduce_kernel[reduce_grid](
        partial,
        counts,
        output,
        partial_stride_batch=partial.stride(0),
        partial_stride_tile=partial.stride(1),
        partial_stride_dim=partial.stride(2),
        count_stride_batch=counts.stride(0),
        count_stride_tile=counts.stride(1),
        output_stride_batch=output.stride(0),
        output_stride_dim=output.stride(1),
        num_tiles=num_tiles,
        dim=dim,
    )

    return output