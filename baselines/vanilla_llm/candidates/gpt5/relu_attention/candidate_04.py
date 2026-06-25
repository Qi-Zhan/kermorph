import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attn_fwd(
    Q, K, V, O,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    # strides for Q
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_t: tl.constexpr,
    q_stride_d: tl.constexpr,
    # strides for K
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_t: tl.constexpr,
    k_stride_d: tl.constexpr,
    # strides for V
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_t: tl.constexpr,
    v_stride_d: tl.constexpr,
    # strides for O
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_t: tl.constexpr,
    o_stride_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // Q_HEADS
    qh = pid_bh - b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        Q
        + b * q_stride_b
        + qh * q_stride_h
        + offs_m[:, None] * q_stride_t
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + b * k_stride_b
            + kvh * k_stride_h
            + curr_n[:, None] * k_stride_t
            + offs_d[None, :] * k_stride_d
        )
        v_ptrs = (
            V
            + b * v_stride_b
            + kvh * v_stride_h
            + curr_n[:, None] * v_stride_t
            + offs_d[None, :] * v_stride_d
        )

        k = tl.load(k_ptrs, mask=curr_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=curr_n[:, None] < N_CTX, other=0.0)

        scores = tl.dot(q, tl.trans(k), input_precision="tf32") * SCALE

        causal = curr_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX)
        weights = tl.where(causal & valid, tl.maximum(scores, 0.0), 0.0)
        weights = weights / N_CTX

        acc += tl.dot(weights.to(tl.float32), v.to(tl.float32), input_precision="tf32")

    o_ptrs = (
        O
        + b * o_stride_b
        + qh * o_stride_h
        + offs_m[:, None] * o_stride_t
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel expects CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    output = torch.empty_like(q)

    block_m = min(16, seq_len)
    block_n = min(32, triton.next_power_of_2(seq_len))

    scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _relu_causal_attn_fwd[grid](
        q,
        k,
        v,
        output,
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        SCALE=scale,
        q_stride_b=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_t=q.stride(2),
        q_stride_d=q.stride(3),
        k_stride_b=k.stride(0),
        k_stride_h=k.stride(1),
        k_stride_t=k.stride(2),
        k_stride_d=k.stride(3),
        v_stride_b=v.stride(0),
        v_stride_h=v.stride(1),
        v_stride_t=v.stride(2),
        v_stride_d=v.stride(3),
        o_stride_b=output.stride(0),
        o_stride_h=output.stride(1),
        o_stride_t=output.stride(2),
        o_stride_d=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
