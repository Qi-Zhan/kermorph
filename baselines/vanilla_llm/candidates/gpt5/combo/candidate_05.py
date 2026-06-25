import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    softcap: tl.constexpr,
    prefix_length: tl.constexpr,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH

    # Implements repeat_interleave expansion of KV heads to Q heads.
    # q_heads must be a multiple of kv_heads.
    repeats: tl.constexpr = QH // KVH
    kvh = qh // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM

    q_ptrs = Q + b * q_stride_b + qh * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & d_mask[None, :], other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    scale: tl.constexpr = 1.0 / (HEAD_DIM ** 0.5)
    inv_n: tl.constexpr = 1.0 / N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K + b * k_stride_b + kvh * k_stride_h + offs_n[None, :] * k_stride_n + offs_d[:, None] * k_stride_d
        v_ptrs = V + b * v_stride_b + kvh * v_stride_h + offs_n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d

        k = tl.load(k_ptrs, mask=(offs_n[None, :] < N_CTX) & d_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & d_mask[None, :], other=0.0)

        scores = tl.dot(q, k, input_precision="ieee") * scale

        # scores = softcap * tanh(scores / softcap)
        # tanh(x) = 2 * sigmoid(2x) - 1
        capped = softcap * (2.0 * tl.sigmoid((2.0 / softcap) * scores) - 1.0)

        weights = tl.sigmoid(capped) * inv_n

        # Prefix-LM mask:
        # allow all keys before prefix_length, and otherwise causal k_idx <= q_idx.
        mask_prefix = offs_n[None, :] < prefix_length
        mask_causal = offs_n[None, :] <= offs_m[:, None]
        mask_valid = offs_n[None, :] < N_CTX
        mask = (mask_prefix | mask_causal) & mask_valid

        weights = tl.where(mask, weights, 0.0)
        acc += tl.dot(weights.to(v.dtype), v, input_precision="ieee")

    o_ptrs = O + b * o_stride_b + qh * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & d_mask[None, :])


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])

    o = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    num_warps = 4
    if block_d >= 128:
        num_warps = 8

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_softcap_sigmoid_attn_fwd[grid](
        q, k, v, o,
        softcap,
        prefix_length,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=4,
    )

    return o
