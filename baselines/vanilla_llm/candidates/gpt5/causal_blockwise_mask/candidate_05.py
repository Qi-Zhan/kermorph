import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE_MASK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SM_SCALE: tl.constexpr,
    DTYPE_CODE: tl.constexpr,  # 0=fp16, 1=bf16, 2=fp32
    sq_b: tl.constexpr, sq_h: tl.constexpr, sq_n: tl.constexpr, sq_d: tl.constexpr,
    sk_b: tl.constexpr, sk_h: tl.constexpr, sk_n: tl.constexpr, sk_d: tl.constexpr,
    sv_b: tl.constexpr, sv_h: tl.constexpr, sv_n: tl.constexpr, sv_d: tl.constexpr,
    so_b: tl.constexpr, so_h: tl.constexpr, so_n: tl.constexpr, so_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // HQ
    off_hq = off_bh - off_b * HQ
    off_hkv = off_hq // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + off_b * sq_b
        + off_hq * sq_h
        + offs_m[:, None] * sq_n
        + offs_d[None, :] * sq_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    q_block = offs_m // BLOCK_SIZE_MASK
    qk_scale = SM_SCALE * 1.4426950408889634

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + off_b * sk_b
            + off_hkv * sk_h
            + offs_n[None, :] * sk_n
            + offs_d[:, None] * sk_d
        )
        k_t = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0)

        qk = tl.dot(q, k_t, input_precision="ieee") * qk_scale

        k_block = offs_n // BLOCK_SIZE_MASK
        valid = (
            (offs_m[:, None] < N_CTX)
            & (offs_n[None, :] < N_CTX)
            & (k_block[None, :] == q_block[:, None])
            & (offs_n[None, :] <= offs_m[:, None])
        )
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + off_b * sv_b
            + off_hkv * sv_h
            + offs_n[:, None] * sv_n
            + offs_d[None, :] * sv_d
        )
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        if DTYPE_CODE == 2:
            acc = tl.dot(p, v, acc, input_precision="ieee")
        elif DTYPE_CODE == 1:
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]
    o_ptrs = (
        O
        + off_b * so_b
        + off_hq * so_h
        + offs_m[:, None] * so_n
        + offs_d[None, :] * so_d
    )
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _dtype_code(dtype):
    if dtype is torch.float32:
        return 2
    if dtype is torch.bfloat16:
        return 1
    return 0


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    block_size = int(params.get("mask", {}).get("block_size", 128))
    group_size = q_heads // kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    if head_dim <= 16:
        block_m = 16
        block_n = 32
    elif head_dim <= 64:
        block_m = 16
        block_n = 64
    else:
        block_m = 16
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, output,
        B=batch,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_SIZE_MASK=block_size,
        GROUP_SIZE=group_size,
        SM_SCALE=sm_scale,
        DTYPE_CODE=_dtype_code(q.dtype),
        sq_b=q.stride(0), sq_h=q.stride(1), sq_n=q.stride(2), sq_d=q.stride(3),
        sk_b=k.stride(0), sk_h=k.stride(1), sk_n=k.stride(2), sk_d=k.stride(3),
        sv_b=v.stride(0), sv_h=v.stride(1), sv_n=v.stride(2), sv_d=v.stride(3),
        so_b=output.stride(0), so_h=output.stride(1), so_n=output.stride(2), so_d=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
