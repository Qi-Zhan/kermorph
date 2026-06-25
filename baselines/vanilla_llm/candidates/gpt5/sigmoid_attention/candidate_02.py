import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_sigmoid_attn_fwd(
    Q, K, V, O,
    N_Q: tl.constexpr, N_K: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, HEAD_DIM_BLOCK: tl.constexpr,
    SQ_B: tl.constexpr, SQ_H: tl.constexpr, SQ_T: tl.constexpr, SQ_D: tl.constexpr,
    SK_B: tl.constexpr, SK_H: tl.constexpr, SK_T: tl.constexpr, SK_D: tl.constexpr,
    SV_B: tl.constexpr, SV_H: tl.constexpr, SV_T: tl.constexpr, SV_D: tl.constexpr,
    SO_B: tl.constexpr, SO_H: tl.constexpr, SO_T: tl.constexpr, SO_D: tl.constexpr,
    SCALE: tl.constexpr,
    INV_NK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_qh = tl.program_id(2)

    # Implement reference _expand_kv via head mapping:
    # k/v heads are repeat_interleave'd to q heads.
    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    pid_kvh = pid_qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM_BLOCK)

    q_ptrs = (
        Q
        + pid_b * SQ_B
        + pid_qh * SQ_H
        + offs_m[:, None] * SQ_T
        + offs_d[None, :] * SQ_D
    )
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, HEAD_DIM_BLOCK), dtype=tl.float32)

    for start_n in range(0, N_K, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + pid_b * SK_B
            + pid_kvh * SK_H
            + offs_n[:, None] * SK_T
            + offs_d[None, :] * SK_D
        )
        k = tl.load(
            k_ptrs,
            mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(k), input_precision="tf32") * SCALE

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_K) & causal

        # Target semantics:
        # weights = sigmoid(scores).masked_fill(~causal, 0) / scores.shape[-1]
        weights = (1.0 / (1.0 + tl.exp(-scores))) * INV_NK
        weights = tl.where(valid, weights, 0.0)

        v_ptrs = (
            V
            + pid_b * SV_B
            + pid_kvh * SV_H
            + offs_n[:, None] * SV_T
            + offs_d[None, :] * SV_D
        )
        v = tl.load(
            v_ptrs,
            mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc += tl.dot(weights.to(tl.float32), v.to(tl.float32), input_precision="tf32")

    o_ptrs = (
        O
        + pid_b * SO_B
        + pid_qh * SO_H
        + offs_m[:, None] * SO_T
        + offs_d[None, :] * SO_D
    )
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel is a Triton GPU implementation and requires CUDA tensors")

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    n_q = int(q.shape[2])
    head_dim = int(q.shape[3])

    kv_heads = int(k.shape[1])
    n_k = int(k.shape[2])

    if kv_heads != int(v.shape[1]) or n_k != int(v.shape[2]) or head_dim != int(k.shape[3]) or head_dim != int(v.shape[3]):
        raise ValueError("q, k, and v must have compatible attention shapes")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    o = torch.empty_like(q)

    head_dim_block = _next_power_of_2(head_dim)

    # Keep a compact FlashAttention-like tiled structure while changing only the math:
    # softmax normalization is replaced by causal sigmoid weights divided by N_K.
    block_m = 16
    block_n = 32
    if n_q >= 128 and head_dim <= 64:
        block_m = 32
        block_n = 64

    grid = (triton.cdiv(n_q, block_m), batch, q_heads)

    _causal_sigmoid_attn_fwd[grid](
        q, k, v, o,
        N_Q=n_q,
        N_K=n_k,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        HEAD_DIM_BLOCK=head_dim_block,
        SQ_B=q.stride(0), SQ_H=q.stride(1), SQ_T=q.stride(2), SQ_D=q.stride(3),
        SK_B=k.stride(0), SK_H=k.stride(1), SK_T=k.stride(2), SK_D=k.stride(3),
        SV_B=v.stride(0), SV_H=v.stride(1), SV_T=v.stride(2), SV_D=v.stride(3),
        SO_B=o.stride(0), SO_H=o.stride(1), SO_T=o.stride(2), SO_D=o.stride(3),
        SCALE=1.0 / math.sqrt(head_dim),
        INV_NK=1.0 / float(n_k),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    return o
