import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_window_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    q_heads,
    kv_heads,
    n_ctx,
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
    sm_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INPUT_KIND: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    batch_idx = pid_hz // q_heads
    q_head = pid_hz % q_heads
    kv_head = q_head // GROUP_SIZE

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    row_mask = offs_m < n_ctx

    q_base = q_ptr + batch_idx * stride_qb + q_head * stride_qh
    k_base = k_ptr + batch_idx * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch_idx * stride_vb + kv_head * stride_vh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    qk_scale = sm_scale * 1.4426950408889634

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    raw_lo = tl.maximum(0, start_m - WINDOW_SIZE + 1)
    lo = (raw_lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum(n_ctx, start_m + BLOCK_M)

    for start_n in tl.range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_mask = offs_n < n_ctx

        k_ptrs = (
            k_base
            + offs_n[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_base
            + offs_n[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

        local_mask = (
            row_mask[:, None]
            & k_mask[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        )

        if INPUT_KIND == 2:
            qk = tl.dot(
                q.to(tl.float32),
                tl.trans(k.to(tl.float32)),
            )
        else:
            qk = tl.dot(q, tl.trans(k))

        qk = qk * qk_scale
        qk = tl.where(local_mask, qk, -float("inf"))

        block_max = tl.max(qk, axis=1)
        candidate_max = tl.maximum(m_i, block_max)

        has_valid_key = (
            row_mask
            & (start_n <= offs_m)
            & ((start_n + BLOCK_N - 1) >= (offs_m - WINDOW_SIZE + 1))
        )

        safe_max = tl.where(has_valid_key, candidate_max, 0.0)

        alpha_candidate = tl.math.exp2(m_i - safe_max)
        alpha = tl.where(
            row_mask,
            tl.where(has_valid_key, alpha_candidate, 1.0),
            0.0,
        )

        p = tl.math.exp2(qk - safe_max[:, None])
        p = tl.where(local_mask, p, 0.0)

        l_ij = tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        if INPUT_KIND == 0:
            acc = tl.dot(p.to(tl.float16), v, acc)
        elif INPUT_KIND == 1:
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
        else:
            acc = tl.dot(p, v.to(tl.float32), acc)

        m_i = tl.where(has_valid_key, candidate_max, m_i)
        l_i = l_i * alpha + l_ij

    denom = tl.where(row_mask, l_i, 1.0)
    output = acc / denom[:, None]

    out_ptrs = (
        out_ptr
        + batch_idx * stride_ob
        + q_head * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        output.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


def kernel_function(q, k, v):
    assert q.ndim == 4
    assert k.ndim == 4
    assert v.ndim == 4
    assert q.device == k.device == v.device
    assert q.dtype == k.dtype == v.dtype

    batch, q_heads, n_ctx, head_dim = q.shape
    k_batch, kv_heads, k_ctx, k_dim = k.shape
    v_batch, v_kv_heads, v_ctx, v_dim = v.shape

    assert batch == k_batch == v_batch
    assert n_ctx == k_ctx == v_ctx
    assert head_dim == k_dim == v_dim
    assert kv_heads == v_kv_heads
    assert q_heads % kv_heads == 0

    if q.dtype == torch.float16:
        input_kind = 0
    elif q.dtype == torch.bfloat16:
        input_kind = 1
    elif q.dtype == torch.float32:
        input_kind = 2
    else:
        raise TypeError("supported dtypes are float16, bfloat16, and float32")

    out = torch.empty_like(q)

    group_size = q_heads // kv_heads
    sm_scale = head_dim ** -0.5

    grid = (
        triton.cdiv(n_ctx, 64),
        batch * q_heads,
    )

    _sliding_window_attention_kernel[grid](
        q,
        k,
        v,
        out,
        q_heads,
        kv_heads,
        n_ctx,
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
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        sm_scale,
        HEAD_DIM=head_dim,
        BLOCK_M=64,
        BLOCK_N=64,
        WINDOW_SIZE=512,
        GROUP_SIZE=group_size,
        INPUT_KIND=input_kind,
        num_warps=4,
        num_stages=2,
    )

    return out