import math
import torch
import triton
import triton.language as tl


@triton.jit
def _blockwise_causal_attn_fwd(
    Q, K, V, O,
    stride_q_b: tl.constexpr, stride_q_h: tl.constexpr, stride_q_n: tl.constexpr, stride_q_d: tl.constexpr,
    stride_k_b: tl.constexpr, stride_k_h: tl.constexpr, stride_k_n: tl.constexpr, stride_k_d: tl.constexpr,
    stride_v_b: tl.constexpr, stride_v_h: tl.constexpr, stride_v_n: tl.constexpr, stride_v_d: tl.constexpr,
    stride_o_b: tl.constexpr, stride_o_h: tl.constexpr, stride_o_n: tl.constexpr, stride_o_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MASK_BLOCK: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    REPEAT: tl.constexpr = Q_HEADS // KV_HEADS
    kv_h = pid_h // REPEAT

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + pid_b * stride_q_b
        + pid_h * stride_q_h
        + offs_m[:, None] * stride_q_n
        + offs_d[None, :] * stride_q_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    qk_scale: tl.constexpr = SM_SCALE * 1.4426950408889634

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            K
            + pid_b * stride_k_b
            + kv_h * stride_k_h
            + offs_n[None, :] * stride_k_n
            + offs_d[:, None] * stride_k_d
        )
        k = tl.load(k_ptrs, mask=(offs_d[:, None] < HEAD_DIM) & (offs_n[None, :] < N_CTX), other=0.0)

        qk = tl.dot(q, k).to(tl.float32) * qk_scale

        same_block = (offs_m[:, None] // MASK_BLOCK) == (offs_n[None, :] // MASK_BLOCK)
        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & same_block & causal

        qk_masked = tl.where(valid, qk, -1.0e20)
        block_m = tl.max(qk_masked, axis=1)
        has_any = tl.max(valid.to(tl.int32), axis=1) > 0

        m_ij = tl.where(has_any, tl.maximum(m_i, block_m), m_i)
        alpha = tl.exp2(tl.where(has_any, m_i - m_ij, 0.0))

        p_arg = tl.where(valid, qk - m_ij[:, None], -1.0e20)
        p = tl.exp2(p_arg)
        p = tl.where(valid, p, 0.0)

        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + pid_b * stride_v_b
            + kv_h * stride_v_h
            + offs_n[:, None] * stride_v_n
            + offs_d[None, :] * stride_v_d
        )
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    out = acc / l_i[:, None]

    o_ptrs = (
        O
        + pid_b * stride_o_b
        + pid_h * stride_o_h
        + offs_m[:, None] * stride_o_n
        + offs_d[None, :] * stride_o_d
    )
    tl.store(o_ptrs, out, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq_len, head_dim]")

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, v batch dimensions must match")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, v sequence dimensions must match")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, v head dimensions must match")
    if int(v.shape[1]) != kv_heads:
        raise ValueError("k and v head counts must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    block_size = int(params["mask"]["block_size"])
    if block_size <= 0:
        raise ValueError("params['mask']['block_size'] must be positive")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    o = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if head_dim >= 128:
        num_warps = 4
    else:
        num_warps = 4

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), q_heads, batch)

    _blockwise_causal_attn_fwd[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        MASK_BLOCK=block_size,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
