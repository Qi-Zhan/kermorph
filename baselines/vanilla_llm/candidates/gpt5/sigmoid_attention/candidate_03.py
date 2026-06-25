import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_f32(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _causal_sigmoid_attn_fwd(
    Q, K, V, O,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head_id = pid_bh - batch_id * Q_HEADS
    kv_group = Q_HEADS // KV_HEADS
    kv_head_id = q_head_id // kv_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + batch_id * q_stride_b
        + q_head_id * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

    scale: tl.constexpr = 1.0
    scale = rsqrt(HEAD_DIM + 0.0)
    inv_n: tl.constexpr = 1.0
    inv_n = 1.0 / (N_CTX + 0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        k_pos = start_n + offs_n

        k_ptrs = (
            K
            + batch_id * k_stride_b
            + kv_head_id * k_stride_h
            + k_pos[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d
        )
        k = tl.load(k_ptrs, mask=(k_pos[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0).to(tl.float32)

        scores = tl.dot(q, k, input_precision="tf32x3") * scale

        causal_mask = (k_pos[None, :] <= offs_m[:, None]) & (k_pos[None, :] < N_CTX) & (offs_m[:, None] < N_CTX)
        weights = tl.where(causal_mask, _sigmoid_f32(scores) * inv_n, 0.0).to(tl.float32)

        v_ptrs = (
            V
            + batch_id * v_stride_b
            + kv_head_id * v_stride_h
            + k_pos[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=(k_pos[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

        acc += tl.dot(weights, v, input_precision="tf32x3")

    o_ptrs = (
        O
        + batch_id * o_stride_b
        + q_head_id * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = max(32, _next_power_of_2(head_dim))

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_sigmoid_attn_fwd[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out


run_kernmorph_source = generated_kernel
