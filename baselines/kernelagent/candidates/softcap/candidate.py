import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.autotune(
    configs=[
        triton.Config({"block_m": 16, "block_n": 32}, num_warps=4, num_stages=2),
        triton.Config({"block_m": 16, "block_n": 64}, num_warps=4, num_stages=2),
        triton.Config({"block_m": 32, "block_n": 32}, num_warps=4, num_stages=2),
        triton.Config({"block_m": 32, "block_n": 64}, num_warps=4, num_stages=2),
        triton.Config({"block_m": 32, "block_n": 64}, num_warps=8, num_stages=2),
        triton.Config({"block_m": 32, "block_n": 64}, num_warps=4, num_stages=3),
        triton.Config({"block_m": 64, "block_n": 32}, num_warps=4, num_stages=2),
        triton.Config({"block_m": 64, "block_n": 64}, num_warps=4, num_stages=2),
    ],
    key=["q_heads", "n_ctx", "head_dim"],
)
@triton.jit
def _softcap_causal_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    q_heads,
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
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    input_dtype: tl.constexpr,
    output_dtype: tl.constexpr,
    softcap: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // q_heads
    q_head_id = pid_bh % q_heads
    kv_head_id = q_head_id // group_size

    q_start = pid_m * block_m
    key_end = tl.minimum(n_ctx, q_start + block_m)
    diagonal_start = q_start - (q_start % block_n)

    offs_m = q_start + tl.arange(0, block_m)
    offs_n = tl.arange(0, block_n)
    offs_d = tl.arange(0, head_dim)

    row_mask = offs_m < n_ctx

    q_base = q_ptr + batch_id * stride_qb + q_head_id * stride_qh
    k_base = k_ptr + batch_id * stride_kb + kv_head_id * stride_kh
    v_base = v_ptr + batch_id * stride_vb + kv_head_id * stride_vh
    out_base = out_ptr + batch_id * stride_ob + q_head_id * stride_oh

    q_ptrs = (
        q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q_block = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0)

    acc = tl.zeros((block_m, head_dim), dtype=tl.float32)
    l_i = tl.zeros((block_m,), dtype=tl.float32)
    m_i = tl.full((block_m,), -float("inf"), dtype=tl.float32)

    qk_scale = head_dim ** -0.5
    softcap_inv = 1.0 / softcap

    for key_start in tl.range(0, diagonal_start, block_n):
        key_offsets = key_start + offs_n

        k_ptrs = (
            k_base
            + key_offsets[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        k_block = tl.load(k_ptrs)

        scores = tl.dot(q_block, tl.trans(k_block)).to(tl.float32)
        scores = scores * qk_scale
        scores = softcap * libdevice.tanh(scores * softcap_inv)

        v_ptrs = (
            v_base
            + key_offsets[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )
        v_block = tl.load(v_ptrs)

        scores = tl.where(row_mask[:, None], scores, -float("inf"))
        block_max = tl.max(scores, axis=1)

        m_new = tl.maximum(m_i, block_max)
        m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
        m_new = tl.where(row_mask, m_new, 0.0)

        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(input_dtype), v_block, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    for key_start in tl.range(diagonal_start, key_end, block_n):
        key_offsets = key_start + offs_n
        key_mask = key_offsets < n_ctx

        k_ptrs = (
            k_base
            + key_offsets[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        k_block = tl.load(
            k_ptrs,
            mask=key_mask[:, None],
            other=0.0,
        )

        scores = tl.dot(q_block, tl.trans(k_block)).to(tl.float32)
        scores = scores * qk_scale
        scores = softcap * libdevice.tanh(scores * softcap_inv)

        v_ptrs = (
            v_base
            + key_offsets[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )
        v_block = tl.load(
            v_ptrs,
            mask=key_mask[:, None],
            other=0.0,
        )

        score_mask = (
            row_mask[:, None]
            & key_mask[None, :]
            & (key_offsets[None, :] <= offs_m[:, None])
        )
        scores = tl.where(score_mask, scores, -float("inf"))

        block_max = tl.max(scores, axis=1)

        m_new = tl.maximum(m_i, block_max)
        m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
        m_new = tl.where(row_mask, m_new, 0.0)

        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])

        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(input_dtype), v_block, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    out_block = acc / denom[:, None]

    out_ptrs = (
        out_base
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        out_ptrs,
        out_block.to(output_dtype),
        mask=row_mask[:, None],
    )


def kernel_function(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must all be rank-4 tensors")

    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")

    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same batch size")

    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        raise ValueError("q, k, and v must have the same sequence length")

    if k.shape[1] != v.shape[1]:
        raise ValueError("k and v must have the same number of KV heads")

    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, and v must have the same head dimension")

    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads <= 0 or kv_heads <= 0:
        raise ValueError("head counts must be positive")

    if q_heads % kv_heads != 0:
        raise ValueError("q_heads must be a multiple of kv_heads")

    if head_dim not in (16, 32, 64, 128, 256):
        raise ValueError("unsupported head dimension")

    if q.dtype == torch.float16:
        triton_dtype = tl.float16
    elif q.dtype == torch.bfloat16:
        triton_dtype = tl.bfloat16
    elif q.dtype == torch.float32:
        triton_dtype = tl.float32
    else:
        raise TypeError("supported dtypes are float16, bfloat16, and float32")

    out = torch.empty_like(q)

    grid = lambda meta: (
        triton.cdiv(seq_len, meta["block_m"]),
        q.shape[0] * q_heads,
    )

    _softcap_causal_attention_kernel[grid](
        q,
        k,
        v,
        out,
        q_heads,
        seq_len,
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
        group_size=q_heads // kv_heads,
        head_dim=head_dim,
        input_dtype=triton_dtype,
        output_dtype=triton_dtype,
        softcap=50.0,
    )

    return out