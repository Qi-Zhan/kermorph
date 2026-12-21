import torch
import triton
import triton.language as tl


@triton.jit
def _relative_position_attention_fixed(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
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
    sm_scale,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    batch_idx = pid_hz // Q_HEADS
    q_head_idx = pid_hz - batch_idx * Q_HEADS
    kv_head_idx = q_head_idx // (Q_HEADS // KV_HEADS)

    q_base = q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh
    k_base = k_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh
    v_base = v_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh
    o_base = o_ptr + batch_idx * stride_ob + q_head_idx * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q_tile = tl.load(q_ptrs)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    qk_scale_log2 = sm_scale * 1.4426950408889634
    relative_slope_log2 = -0.014426950408889635

    n_end = (pid_m + 1) * BLOCK_M

    for start_n in tl.range(0, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            k_base
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_base
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k_tile = tl.load(k_ptrs)
        v_tile = tl.load(v_ptrs)

        qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32)
        qk = qk * qk_scale_log2

        relative_distance = (
            offs_m[:, None] - offs_n[None, :]
        ).to(tl.float32)
        qk += relative_distance * relative_slope_log2

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        qk = tl.where(causal_mask, qk, -1.0e20)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        p_for_dot = p.to(q_ptr.dtype.element_ty)
        acc = tl.dot(p_for_dot, v_tile, acc)

        m_i = m_new

    out_tile = acc / l_i[:, None]

    o_ptrs = (
        o_base
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, out_tile.to(o_ptr.dtype.element_ty))


@triton.jit
def _relative_position_attention_generic(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    n_ctx,
    q_heads,
    kv_heads,
    head_dim,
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
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    batch_idx = pid_hz // q_heads
    q_head_idx = pid_hz % q_heads

    group_size = q_heads // kv_heads
    kv_head_idx = q_head_idx // group_size

    q_base = q_ptr + batch_idx * stride_qb + q_head_idx * stride_qh
    k_base = k_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh
    v_base = v_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh
    o_base = o_ptr + batch_idx * stride_ob + q_head_idx * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_valid = offs_m < n_ctx
    d_valid = offs_d < head_dim

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q_tile = tl.load(
        q_ptrs,
        mask=q_valid[:, None] & d_valid[None, :],
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    qk_scale_log2 = sm_scale * 1.4426950408889634
    relative_slope_log2 = -0.014426950408889635

    n_end = tl.minimum(n_ctx, (pid_m + 1) * BLOCK_M)

    for start_n in tl.range(0, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_valid = offs_n < n_ctx

        k_ptrs = (
            k_base
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_base
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )

        k_tile = tl.load(
            k_ptrs,
            mask=k_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        v_tile = tl.load(
            v_ptrs,
            mask=k_valid[:, None] & d_valid[None, :],
            other=0.0,
        )

        qk = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32)
        qk = qk * qk_scale_log2

        relative_distance = (
            offs_m[:, None] - offs_n[None, :]
        ).to(tl.float32)
        qk += relative_distance * relative_slope_log2

        causal_mask = (
            q_valid[:, None]
            & k_valid[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
        )
        qk = tl.where(causal_mask, qk, -1.0e20)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        p_for_dot = p.to(q_ptr.dtype.element_ty)
        acc = tl.dot(p_for_dot, v_tile, acc)

        m_i = m_new

    out_tile = acc / l_i[:, None]

    o_ptrs = (
        o_base
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        out_tile.to(o_ptr.dtype.element_ty),
        mask=q_valid[:, None] & d_valid[None, :],
    )


def kernel_function(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors")

    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise RuntimeError("kernel_function requires CUDA tensors")

    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")

    batch, q_heads, n_ctx, head_dim = q.shape
    k_batch, kv_heads, k_ctx, k_dim = k.shape
    v_batch, v_kv_heads, v_ctx, v_dim = v.shape

    if k_batch != batch or v_batch != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if k_ctx != n_ctx or v_ctx != n_ctx:
        raise ValueError("q, k, and v must have the same sequence length")
    if k_dim != head_dim or v_dim != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if v_kv_heads != kv_heads:
        raise ValueError("k and v must have the same number of heads")
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        raise ValueError("q_heads must be divisible by kv_heads")
    if head_dim < 16 or head_dim > 256:
        raise ValueError("head_dim must be between 16 and 256")

    out = torch.empty_like(q)

    fast_path = (
        n_ctx == 2048
        and head_dim == 128
        and q_heads == 32
        and kv_heads == 32
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    )

    if fast_path:
        grid = (16, batch * q_heads)

        _relative_position_attention_fixed[grid](
            q,
            k,
            v,
            out,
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
            1.0 / (head_dim ** 0.5),
            Q_HEADS=q_heads,
            KV_HEADS=kv_heads,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_D=128,
            num_warps=8,
            num_stages=2,
        )
        return out

    block_d = 1
    while block_d < head_dim:
        block_d *= 2

    grid = (
        triton.cdiv(n_ctx, 64),
        batch * q_heads,
    )

    _relative_position_attention_generic[grid](
        q,
        k,
        v,
        out,
        n_ctx,
        q_heads,
        kv_heads,
        head_dim,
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
        1.0 / (head_dim ** 0.5),
        BLOCK_M=64,
        BLOCK_N=64,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )

    return out