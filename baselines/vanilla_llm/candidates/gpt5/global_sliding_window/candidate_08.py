import math
import torch
import triton
import triton.language as tl


@triton.jit
def _global_sliding_attn_fwd(
    Q, K, V, O,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    Q_STRIDE_B: tl.constexpr,
    Q_STRIDE_H: tl.constexpr,
    Q_STRIDE_N: tl.constexpr,
    Q_STRIDE_D: tl.constexpr,
    K_STRIDE_B: tl.constexpr,
    K_STRIDE_H: tl.constexpr,
    K_STRIDE_N: tl.constexpr,
    K_STRIDE_D: tl.constexpr,
    V_STRIDE_B: tl.constexpr,
    V_STRIDE_H: tl.constexpr,
    V_STRIDE_N: tl.constexpr,
    V_STRIDE_D: tl.constexpr,
    O_STRIDE_B: tl.constexpr,
    O_STRIDE_H: tl.constexpr,
    O_STRIDE_N: tl.constexpr,
    O_STRIDE_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)

    b = bh // QH
    qh = bh - b * QH
    groups: tl.constexpr = QH // KVH
    kvh = qh // groups

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + b * Q_STRIDE_B
        + qh * Q_STRIDE_H
        + offs_m[:, None] * Q_STRIDE_N
        + offs_d[None, :] * Q_STRIDE_D
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -1.0e20, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + b * K_STRIDE_B
            + kvh * K_STRIDE_H
            + offs_n[:, None] * K_STRIDE_N
            + offs_d[None, :] * K_STRIDE_D
        )
        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale

        local_visible = (offs_n[None, :] <= offs_m[:, None]) & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        global_visible = offs_n[None, :] < GLOBAL_TOKENS
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & (local_visible | global_visible)

        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + b * V_STRIDE_B
            + kvh * V_STRIDE_H
            + offs_n[:, None] * V_STRIDE_N
            + offs_d[None, :] * V_STRIDE_D
        )
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        acc = tl.dot(p, v, acc, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + b * O_STRIDE_B
        + qh * O_STRIDE_H
        + offs_m[:, None] * O_STRIDE_N
        + offs_d[None, :] * O_STRIDE_D
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def _as_int_mask_param(params, name, default):
    try:
        return int(params.get("mask", {}).get(name, default))
    except Exception:
        return int(default)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = _as_int_mask_param(params, "window_size", seq_len)
    global_tokens = _as_int_mask_param(params, "global_tokens", 0)

    output = torch.empty_like(q)

    if head_dim <= 16:
        block_m, block_n = 16, 32
    elif head_dim <= 32:
        block_m, block_n = 16, 32
    elif head_dim <= 64:
        block_m, block_n = 16, 64
    else:
        block_m, block_n = 16, 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _global_sliding_attn_fwd[grid](
        q, k, v, output,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        Q_STRIDE_B=q.stride(0),
        Q_STRIDE_H=q.stride(1),
        Q_STRIDE_N=q.stride(2),
        Q_STRIDE_D=q.stride(3),
        K_STRIDE_B=k.stride(0),
        K_STRIDE_H=k.stride(1),
        K_STRIDE_N=k.stride(2),
        K_STRIDE_D=k.stride(3),
        V_STRIDE_B=v.stride(0),
        V_STRIDE_H=v.stride(1),
        V_STRIDE_N=v.stride(2),
        V_STRIDE_D=v.stride(3),
        O_STRIDE_B=output.stride(0),
        O_STRIDE_H=output.stride(1),
        O_STRIDE_N=output.stride(2),
        O_STRIDE_D=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
