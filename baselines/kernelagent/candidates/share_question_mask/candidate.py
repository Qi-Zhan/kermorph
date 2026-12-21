import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "NUM_STAGES": 3},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "NUM_STAGES": 3},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 128, "NUM_STAGES": 3},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 128, "NUM_STAGES": 3},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "NUM_STAGES": 3},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "NUM_STAGES": 3},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "NUM_STAGES": 3},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "NUM_STAGES": 3},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "NUM_STAGES": 2},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "NUM_STAGES": 2},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "NUM_STAGES": 2},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "NUM_STAGES": 2},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "NUM_STAGES": 2},
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "NUM_STAGES": 2},
            num_warps=4,
            num_stages=2,
        ),
    ],
    key=[
        "N_CTX",
        "HEAD_DIM",
        "QUESTION_LENGTH",
        "ROW_START",
        "IS_CAUSAL",
        "Q_HEADS",
        "GROUP_SIZE",
    ],
)
@triton.jit
def _share_question_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    Q_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    QUESTION_LENGTH: tl.constexpr,
    ROW_START: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    batch_idx = pid_hz // Q_HEADS
    q_head = pid_hz % Q_HEADS
    kv_head = q_head // GROUP_SIZE

    row_start = ROW_START + pid_m * BLOCK_M
    row_offsets = row_start + tl.arange(0, BLOCK_M)
    col_offsets = tl.arange(0, BLOCK_N)
    dim_offsets = tl.arange(0, HEAD_DIM)

    row_valid = row_offsets < N_CTX

    q_base = q_ptr + batch_idx * stride_qb + q_head * stride_qh
    k_base = k_ptr + batch_idx * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch_idx * stride_vb + kv_head * stride_vh
    o_base = o_ptr + batch_idx * stride_ob + q_head * stride_oh

    q_ptrs = (
        q_base
        + row_offsets[:, None] * stride_qn
        + dim_offsets[None, :] * stride_qd
    )
    q_block = tl.load(
        q_ptrs,
        mask=row_valid[:, None],
        other=0.0,
        cache_modifier=".cg",
    )

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1.0e20
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = (1.0 / (HEAD_DIM**0.5)) * 1.4426950408889634

    if IS_CAUSAL:
        loop_end = tl.minimum(N_CTX, row_start + BLOCK_M)
        aligned_prefix_end = row_start - (row_start % BLOCK_N)

        for start_n in tl.range(
            0,
            aligned_prefix_end,
            BLOCK_N,
            num_stages=NUM_STAGES,
        ):
            key_offsets = start_n + col_offsets

            k_ptrs = (
                k_base
                + key_offsets[:, None] * stride_kn
                + dim_offsets[None, :] * stride_kd
            )
            v_ptrs = (
                v_base
                + key_offsets[:, None] * stride_vn
                + dim_offsets[None, :] * stride_vd
            )

            k_block = tl.load(k_ptrs, cache_modifier=".ca")
            v_block = tl.load(v_ptrs, cache_modifier=".ca")

            qk = tl.dot(q_block, tl.trans(k_block))
            qk = qk * qk_scale

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_ij = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(INPUT_DTYPE), v_block, acc)

            l_i = l_i * alpha + l_ij
            m_i = m_ij

        for start_n in tl.range(
            aligned_prefix_end,
            loop_end,
            BLOCK_N,
            num_stages=NUM_STAGES,
        ):
            key_offsets = start_n + col_offsets
            key_valid = key_offsets < N_CTX

            k_ptrs = (
                k_base
                + key_offsets[:, None] * stride_kn
                + dim_offsets[None, :] * stride_kd
            )
            v_ptrs = (
                v_base
                + key_offsets[:, None] * stride_vn
                + dim_offsets[None, :] * stride_vd
            )

            k_block = tl.load(
                k_ptrs,
                mask=key_valid[:, None],
                other=0.0,
                cache_modifier=".ca",
            )
            v_block = tl.load(
                v_ptrs,
                mask=key_valid[:, None],
                other=0.0,
                cache_modifier=".ca",
            )

            qk = tl.dot(q_block, tl.trans(k_block))
            qk = qk * qk_scale

            allowed = key_valid[None, :] & (key_offsets[None, :] <= row_offsets[:, None])
            qk = tl.where(allowed, qk, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_ij = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(INPUT_DTYPE), v_block, acc)

            l_i = l_i * alpha + l_ij
            m_i = m_ij
    else:
        full_end = (QUESTION_LENGTH // BLOCK_N) * BLOCK_N

        for start_n in tl.range(
            0,
            full_end,
            BLOCK_N,
            num_stages=NUM_STAGES,
        ):
            key_offsets = start_n + col_offsets

            k_ptrs = (
                k_base
                + key_offsets[:, None] * stride_kn
                + dim_offsets[None, :] * stride_kd
            )
            v_ptrs = (
                v_base
                + key_offsets[:, None] * stride_vn
                + dim_offsets[None, :] * stride_vd
            )

            k_block = tl.load(k_ptrs, cache_modifier=".ca")
            v_block = tl.load(v_ptrs, cache_modifier=".ca")

            qk = tl.dot(q_block, tl.trans(k_block))
            qk = qk * qk_scale

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_ij = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(INPUT_DTYPE), v_block, acc)

            l_i = l_i * alpha + l_ij
            m_i = m_ij

        for start_n in tl.range(
            full_end,
            QUESTION_LENGTH,
            BLOCK_N,
            num_stages=NUM_STAGES,
        ):
            key_offsets = start_n + col_offsets
            key_valid = key_offsets < QUESTION_LENGTH

            k_ptrs = (
                k_base
                + key_offsets[:, None] * stride_kn
                + dim_offsets[None, :] * stride_kd
            )
            v_ptrs = (
                v_base
                + key_offsets[:, None] * stride_vn
                + dim_offsets[None, :] * stride_vd
            )

            k_block = tl.load(
                k_ptrs,
                mask=key_valid[:, None],
                other=0.0,
                cache_modifier=".ca",
            )
            v_block = tl.load(
                v_ptrs,
                mask=key_valid[:, None],
                other=0.0,
                cache_modifier=".ca",
            )

            qk = tl.dot(q_block, tl.trans(k_block))
            qk = qk * qk_scale
            qk = tl.where(key_valid[None, :], qk, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_ij = tl.sum(p, axis=1)

            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(INPUT_DTYPE), v_block, acc)

            l_i = l_i * alpha + l_ij
            m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        o_base
        + row_offsets[:, None] * stride_on
        + dim_offsets[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        out.to(INPUT_DTYPE),
        mask=row_valid[:, None],
    )


def kernel_function(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors")

    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")

    if q.dtype == torch.float16:
        input_dtype = tl.float16
    elif q.dtype == torch.bfloat16:
        input_dtype = tl.bfloat16
    elif q.dtype == torch.float32:
        input_dtype = tl.float32
    else:
        raise ValueError("only fp16, bf16, and fp32 inputs are supported")

    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]

    if k.shape[0] != batch or v.shape[0] != batch:
        raise ValueError("q, k, and v batch dimensions must match")

    if v.shape[1] != kv_heads:
        raise ValueError("k and v head dimensions must match")

    if k.shape[2] != seq_len or v.shape[2] != seq_len:
        raise ValueError("q, k, and v sequence lengths must match")

    if k.shape[3] != head_dim or v.shape[3] != head_dim:
        raise ValueError("q, k, and v head dimensions must match")

    if kv_heads <= 0 or q_heads % kv_heads != 0:
        raise ValueError("q_heads must be divisible by kv_heads")

    question_length = max(1, seq_len // 4)
    response_length = seq_len - question_length
    group_size = q_heads // kv_heads

    output = torch.empty_like(q)

    grid_question = lambda meta: (
        triton.cdiv(question_length, meta["BLOCK_M"]),
        batch * q_heads,
    )

    _share_question_attention_kernel[grid_question](
        q,
        k,
        v,
        output,
        Q_HEADS=q_heads,
        N_CTX=seq_len,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qn=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_on=output.stride(2),
        stride_od=output.stride(3),
        QUESTION_LENGTH=question_length,
        ROW_START=0,
        IS_CAUSAL=False,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        INPUT_DTYPE=input_dtype,
    )

    if response_length > 0:
        grid_response = lambda meta: (
            triton.cdiv(response_length, meta["BLOCK_M"]),
            batch * q_heads,
        )

        _share_question_attention_kernel[grid_response](
            q,
            k,
            v,
            output,
            Q_HEADS=q_heads,
            N_CTX=seq_len,
            stride_qb=q.stride(0),
            stride_qh=q.stride(1),
            stride_qn=q.stride(2),
            stride_qd=q.stride(3),
            stride_kb=k.stride(0),
            stride_kh=k.stride(1),
            stride_kn=k.stride(2),
            stride_kd=k.stride(3),
            stride_vb=v.stride(0),
            stride_vh=v.stride(1),
            stride_vn=v.stride(2),
            stride_vd=v.stride(3),
            stride_ob=output.stride(0),
            stride_oh=output.stride(1),
            stride_on=output.stride(2),
            stride_od=output.stride(3),
            QUESTION_LENGTH=question_length,
            ROW_START=question_length,
            IS_CAUSAL=True,
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            INPUT_DTYPE=input_dtype,
        )

    return output