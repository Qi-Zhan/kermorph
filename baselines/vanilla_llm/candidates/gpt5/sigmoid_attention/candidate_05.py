import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_sigmoid_attention_fwd(
    Q, K, V, O,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    # q strides
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_t: tl.constexpr,
    q_stride_d: tl.constexpr,
    # k strides
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_t: tl.constexpr,
    k_stride_d: tl.constexpr,
    # v strides
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_t: tl.constexpr,
    v_stride_d: tl.constexpr,
    # o strides
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_t: tl.constexpr,
    o_stride_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    REPEATS: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q
        + batch_id * q_stride_b
        + q_head * q_stride_h
        + offs_m[:, None] * q_stride_t
        + offs_d[None, :] * q_stride_d,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_K, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + batch_id * k_stride_b
            + kv_head * k_stride_h
            + offs_n[None, :] * k_stride_t
            + offs_d[:, None] * k_stride_d,
            mask=(offs_n[None, :] < N_K) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k) * SCALE

        causal_mask = (offs_m[:, None] < N_Q) & (offs_n[None, :] < N_K) & (offs_n[None, :] <= offs_m[:, None])
        weights = 1.0 / (1.0 + tl.exp(-qk))
        weights = tl.where(causal_mask, weights * (1.0 / N_K), 0.0)

        v = tl.load(
            V
            + batch_id * v_stride_b
            + kv_head * v_stride_h
            + offs_n[:, None] * v_stride_t
            + offs_d[None, :] * v_stride_d,
            mask=(offs_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc += tl.dot(weights, v)

    tl.store(
        O
        + batch_id * o_stride_b
        + q_head * o_stride_h
        + offs_m[:, None] * o_stride_t
        + offs_d[None, :] * o_stride_d,
        acc,
        mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    n_q = int(q.shape[2])
    n_k = int(k.shape[2])
    head_dim = int(q.shape[3])

    if kv_heads != int(v.shape[1]) or n_k != int(v.shape[2]) or head_dim != int(k.shape[3]) or head_dim != int(v.shape[3]):
        raise ValueError("q, k, and v must have compatible attention shapes")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    block_d = _next_power_of_2(head_dim)
    block_m = 16
    block_n = 32
    if head_dim <= 64 and n_k >= 64:
        block_n = 64
    if head_dim > 128:
        block_m = 8
        block_n = 32

    scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _causal_sigmoid_attention_fwd[grid](
        q, k, v, out,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_Q=n_q,
        N_K=n_k,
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
        o_stride_b=out.stride(0),
        o_stride_h=out.stride(1),
        o_stride_t=out.stride(2),
        o_stride_d=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
