import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "GLOBAL_BLOCKS": 4,
                "LOCAL_BLOCKS": 10,
            },
            num_warps=16,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "GLOBAL_BLOCKS": 4,
                "LOCAL_BLOCKS": 10,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 128,
                "GLOBAL_BLOCKS": 2,
                "LOCAL_BLOCKS": 5,
            },
            num_warps=16,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 128,
                "GLOBAL_BLOCKS": 2,
                "LOCAL_BLOCKS": 5,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "GLOBAL_BLOCKS": 2,
                "LOCAL_BLOCKS": 5,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "GLOBAL_BLOCKS": 2,
                "LOCAL_BLOCKS": 5,
            },
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 64,
                "GLOBAL_BLOCKS": 4,
                "LOCAL_BLOCKS": 9,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 64,
                "GLOBAL_BLOCKS": 4,
                "LOCAL_BLOCKS": 9,
            },
            num_warps=4,
            num_stages=1,
        ),
    ],
    key=["N_CTX", "Q_HEADS", "HEAD_DIM", "IS_FP32", "IS_BF16"],
)
@triton.jit
def _global_sliding_window_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    GLOBAL_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP32: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    off_z = pid_hz // Q_HEADS
    off_qh = pid_hz % Q_HEADS
    off_kvh = off_qh // GROUP_SIZE

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_mask = offs_m < N_CTX

    q_base = q_ptr + off_z * stride_qb + off_qh * stride_qh
    k_base = k_ptr + off_z * stride_kb + off_kvh * stride_kh
    v_base = v_ptr + off_z * stride_vb + off_kvh * stride_vh
    o_base = o_ptr + off_z * stride_ob + off_qh * stride_oh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q_tile = tl.load(
        q_ptrs,
        mask=q_mask[:, None],
        other=0.0,
    )

    qk_scale = 1.4426950408889634 / (HEAD_DIM ** 0.5)

    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for global_block in tl.range(0, GLOBAL_BLOCKS):
        key_idx = global_block * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = key_idx < N_CTX
        key_safe = tl.where(key_valid, key_idx, 0)

        k_ptrs = (
            k_base
            + key_safe[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )

        k_tile = tl.load(
            k_ptrs,
            mask=key_valid[:, None],
            other=0.0,
        )

        if IS_FP32:
            qk = tl.dot(
                q_tile,
                tl.trans(k_tile),
                input_precision="ieee",
            )
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile))

        qk = qk * qk_scale
        valid = q_mask[:, None] & key_valid[None, :]
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)

        if IS_FP32:
            p_for_dot = p
        elif IS_BF16:
            p_for_dot = p.to(tl.bfloat16)
        else:
            p_for_dot = p.to(tl.float16)

        v_ptrs = (
            v_base
            + key_safe[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )
        v_tile = tl.load(
            v_ptrs,
            mask=key_valid[:, None],
            other=0.0,
        )

        acc = tl.dot(p_for_dot, v_tile, acc)
        m_i = m_ij

    local_start = tl.maximum(
        start_m - WINDOW_SIZE + 1,
        GLOBAL_TOKENS,
    )
    local_end = tl.minimum(start_m + BLOCK_M, N_CTX)
    local_len = tl.maximum(local_end - local_start, 0)
    local_blocks = (local_len + BLOCK_N - 1) // BLOCK_N
    local_blocks = tl.minimum(local_blocks, LOCAL_BLOCKS)

    for local_block in tl.range(0, local_blocks):
        key_idx = (
            local_start
            + local_block * BLOCK_N
            + tl.arange(0, BLOCK_N)
        )
        key_valid = key_idx < N_CTX
        key_safe = tl.where(key_valid, key_idx, 0)

        k_ptrs = (
            k_base
            + key_safe[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )

        k_tile = tl.load(
            k_ptrs,
            mask=key_valid[:, None],
            other=0.0,
        )

        if IS_FP32:
            qk = tl.dot(
                q_tile,
                tl.trans(k_tile),
                input_precision="ieee",
            )
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile))

        qk = qk * qk_scale

        local_mask = (
            q_mask[:, None]
            & key_valid[None, :]
            & (key_idx[None, :] >= GLOBAL_TOKENS)
            & (key_idx[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - key_idx[None, :]) < WINDOW_SIZE)
        )

        qk = tl.where(local_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]
        l_i = l_i * alpha + tl.sum(p, axis=1)

        if IS_FP32:
            p_for_dot = p
        elif IS_BF16:
            p_for_dot = p.to(tl.bfloat16)
        else:
            p_for_dot = p.to(tl.float16)

        v_ptrs = (
            v_base
            + key_safe[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )
        v_tile = tl.load(
            v_ptrs,
            mask=key_valid[:, None],
            other=0.0,
        )

        acc = tl.dot(p_for_dot, v_tile, acc)
        m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        o_base
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )

    if IS_FP32:
        tl.store(
            o_ptrs,
            out,
            mask=q_mask[:, None],
        )
    elif IS_BF16:
        tl.store(
            o_ptrs,
            out.to(tl.bfloat16),
            mask=q_mask[:, None],
        )
    else:
        tl.store(
            o_ptrs,
            out.to(tl.float16),
            mask=q_mask[:, None],
        )


def kernel_function(q, k, v):
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    assert q.device == k.device and q.device == v.device
    assert q.dtype == k.dtype == v.dtype

    batch, q_heads, seq_len, head_dim = q.shape
    batch_k, kv_heads, seq_len_k, head_dim_k = k.shape
    batch_v, kv_heads_v, seq_len_v, head_dim_v = v.shape

    assert batch == batch_k == batch_v
    assert seq_len == seq_len_k == seq_len_v
    assert head_dim == head_dim_k == head_dim_v
    assert q_heads % kv_heads == 0
    assert kv_heads == kv_heads_v
    assert head_dim in (16, 32, 64, 128, 256)

    output = torch.empty_like(q)

    grid = lambda META: (
        triton.cdiv(seq_len, META["BLOCK_M"]),
        batch * q_heads,
    )

    _global_sliding_window_attention_kernel[grid](
        q,
        k,
        v,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        HEAD_DIM=head_dim,
        GROUP_SIZE=q_heads // kv_heads,
        WINDOW_SIZE=512,
        GLOBAL_TOKENS=256,
        IS_FP32=(q.dtype == torch.float32),
        IS_BF16=(q.dtype == torch.bfloat16),
    )

    return output