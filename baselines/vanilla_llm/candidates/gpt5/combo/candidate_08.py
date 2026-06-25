import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_sigmoid_attn_fwd(
    Q, K, V, O,
    softcap: tl.constexpr,
    prefix_length,
    scale: tl.constexpr,
    # shapes
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    # strides
    q_stride_b, q_stride_h, q_stride_n, q_stride_d,
    k_stride_b, k_stride_h, k_stride_n, k_stride_d,
    v_stride_b, v_stride_h, v_stride_n, v_stride_d,
    o_stride_b, o_stride_h, o_stride_n, o_stride_d,
    # blocks
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + b * q_stride_b
        + qh * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + b * k_stride_b
            + kvh * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

        scores = tl.dot(q, tl.trans(k)) * scale
        scores = softcap * tl.tanh(scores / softcap)

        valid_q = offs_m[:, None] < N_CTX
        valid_k = offs_n[None, :] < N_CTX
        prefix_mask = offs_n[None, :] < prefix_length
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        mask = valid_q & valid_k & (prefix_mask | causal_mask)

        weights = 1.0 / (1.0 + tl.exp(-scores))
        weights = tl.where(mask, weights, 0.0) / N_CTX

        v_ptrs = (
            V
            + b * v_stride_b
            + kvh * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

        acc += tl.dot(weights, v)

    o_ptrs = (
        O
        + b * o_stride_b
        + qh * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if kv_heads != q_heads and q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    group_size = q_heads // kv_heads

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])
    scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if head_dim >= 128:
        block_m = 16
        block_n = 32
        num_warps = 4
    elif head_dim >= 64:
        block_m = 16
        block_n = 32
        num_warps = 4
    else:
        block_m = 16
        block_n = 32
        num_warps = 4

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_sigmoid_attn_fwd[grid](
        q, k, v, out,
        softcap,
        prefix_length,
        scale,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        group_size,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return out


run_kernmorph_source = generated_kernel
