import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_relu_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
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
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH

    # GQA/MQA expansion semantics: k/v head is repeated over groups of query heads.
    GROUP_SIZE: tl.constexpr = QH // KVH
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
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + b * k_stride_b
            + kvh * k_stride_h
            + offs_n[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, k).to(tl.float32) * SM_SCALE

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal

        weights = tl.maximum(scores, 0.0)
        weights = tl.where(valid, weights, 0.0)
        weights = weights / N_CTX

        v_ptrs = (
            V
            + b * v_stride_b
            + kvh * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        vv = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc += tl.dot(weights, vv)

    o_ptrs = (
        O
        + b * o_stride_b
        + qh * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel expects CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    block_m = 16
    block_n = 32

    if seq_len >= 512:
        block_m = 16
        block_n = 64
    if head_dim >= 128:
        block_m = 16
        block_n = 32

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_relu_attn_fwd[grid](
        q, k, v, out,
        B=batch,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        q_stride_b=q.stride(0),
        q_stride_h=q.stride(1),
        q_stride_n=q.stride(2),
        q_stride_d=q.stride(3),
        k_stride_b=k.stride(0),
        k_stride_h=k.stride(1),
        k_stride_n=k.stride(2),
        k_stride_d=k.stride(3),
        v_stride_b=v.stride(0),
        v_stride_h=v.stride(1),
        v_stride_n=v.stride(2),
        v_stride_d=v.stride(3),
        o_stride_b=out.stride(0),
        o_stride_h=out.stride(1),
        o_stride_n=out.stride(2),
        o_stride_d=out.stride(3),
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out


# Backwards-compatible name used by the original source harness.
def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
