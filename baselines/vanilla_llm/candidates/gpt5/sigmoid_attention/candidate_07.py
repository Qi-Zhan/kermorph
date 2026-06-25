import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_causal_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_n: tl.constexpr,
    q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_n: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_n: tl.constexpr,
    v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_n: tl.constexpr,
    o_stride_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH

    # Grouped-query / multi-query attention head expansion:
    # reference repeats KV heads along head dimension.
    REPEATS: tl.constexpr = QH // KVH
    kvh = qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + b * q_stride_b + qh * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K + b * k_stride_b + kvh * k_stride_h + offs_n[None, :] * k_stride_n + offs_d[:, None] * k_stride_d
        v_ptrs = V + b * v_stride_b + kvh * v_stride_h + offs_n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d

        k = tl.load(k_ptrs, mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, k, input_precision="tf32") * SCALE

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal

        weights = 1.0 / (1.0 + tl.exp(-scores))
        weights = tl.where(valid, weights, 0.0) / N_CTX

        acc += tl.dot(weights.to(tl.float32), v.to(tl.float32), input_precision="tf32")

    o_ptrs = O + b * o_stride_b + qh * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q_heads := int(q.shape[1]):
        pass
    kv_heads = int(k.shape[1])
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    batch = int(q.shape[0])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    o = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 128 else 64
    block_d = _next_power_of_2(head_dim)

    # Triton dot kernels prefer power-of-two block dimensions.
    block_m = min(block_m, _next_power_of_2(seq_len))
    block_n = min(block_n, _next_power_of_2(seq_len))

    scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _sigmoid_causal_attn_fwd[grid](
        q, k, v, o,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return o
