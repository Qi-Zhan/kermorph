import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_attn_fwd(
    Q, K, V, O,
    Z: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    q_stride_b: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_m: tl.constexpr,
    q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr,
    k_stride_h: tl.constexpr,
    k_stride_m: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr,
    v_stride_h: tl.constexpr,
    v_stride_m: tl.constexpr,
    v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr,
    o_stride_h: tl.constexpr,
    o_stride_m: tl.constexpr,
    o_stride_d: tl.constexpr,
    QK_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    off_b = off_bh // HQ
    off_hq = off_bh - off_b * HQ
    GROUP_SIZE: tl.constexpr = HQ // HKV
    off_hkv = off_hq // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * q_stride_b
        + off_hq * q_stride_h
        + offs_m[:, None] * q_stride_m
        + offs_d[None, :] * q_stride_d
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    qk_scale_log2: tl.constexpr = QK_SCALE * 1.4426950408889634

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        k_idxs = start_n + offs_n

        k_ptrs = (
            K
            + off_b * k_stride_b
            + off_hkv * k_stride_h
            + k_idxs[None, :] * k_stride_m
            + offs_d[:, None] * k_stride_d
        )
        k_t = tl.load(k_ptrs, mask=(k_idxs[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0).to(tl.float32)

        qk = tl.dot(q, k_t, input_precision="ieee")

        prefix_mask = k_idxs[None, :] < PREFIX_LEN
        causal_mask = k_idxs[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (k_idxs[None, :] < N_CTX) & (prefix_mask | causal_mask)

        qk = tl.where(valid_mask, qk * qk_scale_log2, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + off_b * v_stride_b
            + off_hkv * v_stride_h
            + k_idxs[:, None] * v_stride_m
            + offs_d[None, :] * v_stride_d
        )
        v = tl.load(v_ptrs, mask=(k_idxs[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

        acc = tl.dot(p, v, acc, input_precision="ieee")

        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + off_b * o_stride_b
        + off_hq * o_stride_h
        + offs_m[:, None] * o_stride_m
        + offs_d[None, :] * o_stride_d
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    prefix_length = int(params["mask"]["prefix_length"])
    prefix_length = max(0, min(prefix_length, seq_len))

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _prefix_lm_attn_fwd[grid](
        q, k, v, output,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        prefix_length,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
