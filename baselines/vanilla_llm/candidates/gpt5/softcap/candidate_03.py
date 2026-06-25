import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_softcap_attn_fwd(
    Q, K, V, O,
    softcap: tl.constexpr,
    sm_scale: tl.constexpr,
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

    off_b = pid_bh // Q_HEADS
    off_qh = pid_bh - off_b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    off_kvh = off_qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * q_stride_b
        + off_qh * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    RCP_LN2: tl.constexpr = 1.4426950408889634

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * k_stride_b
            + off_kvh * k_stride_h
            + curr_n[None, :] * k_stride_n
            + offs_d[:, None] * k_stride_d
        )
        v_ptrs = (
            V
            + off_b * v_stride_b
            + off_kvh * v_stride_h
            + curr_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d
        )

        k = tl.load(k_ptrs, mask=(curr_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)
        v = tl.load(v_ptrs, mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, k).to(tl.float32) * sm_scale

        # Target semantic change versus source:
        #   scores = softcap * tanh(scores / softcap)
        # Implement tanh(x) as 2 / (1 + exp(-2x)) - 1.
        x = scores / softcap
        tanh_x = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
        scores = softcap * tanh_x

        # Target semantic change versus source:
        #   causal mask, allowing only keys k_idx <= q_idx.
        causal_mask = curr_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & causal_mask

        qk = tl.where(valid_mask, scores * RCP_LN2, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * o_stride_b
        + off_qh * o_stride_h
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

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 128 else 64
    block_m = min(block_m, triton.next_power_of_2(seq_len))
    block_n = min(block_n, triton.next_power_of_2(seq_len))
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_softcap_attn_fwd[grid](
        q, k, v, output,
        softcap=softcap,
        sm_scale=sm_scale,
        q_stride_b=q.stride(0), q_stride_h=q.stride(1), q_stride_n=q.stride(2), q_stride_d=q.stride(3),
        k_stride_b=k.stride(0), k_stride_h=k.stride(1), k_stride_n=k.stride(2), k_stride_d=k.stride(3),
        v_stride_b=v.stride(0), v_stride_h=v.stride(1), v_stride_n=v.stride(2), v_stride_d=v.stride(3),
        o_stride_b=output.stride(0), o_stride_h=output.stride(1), o_stride_n=output.stride(2), o_stride_d=output.stride(3),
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

    return output
