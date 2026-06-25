import math
import torch
import triton
import triton.language as tl


@triton.jit
def _softcap_log2(x, softcap):
    # reference semantics: softcap * tanh(x / softcap), then softmax.
    # Keep the FlashAttention-style exp2 softmax, so return scores in log2 units.
    RCP_LN2: tl.constexpr = 1.4426950408889634
    y = x / softcap
    # tanh(y) = 2 / (1 + exp(-2y)) - 1
    t = 2.0 / (1.0 + tl.exp2((-2.0 * RCP_LN2) * y)) - 1.0
    return (softcap * t) * RCP_LN2


@triton.jit
def _attn_fwd_inner_causal_softcap(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    softcap,
    qk_scale,
    b: tl.constexpr,
    qh: tl.constexpr,
    kvh: tl.constexpr,
    start_m: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    qs3: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    ks3: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    vs3: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + b * ks0
            + kvh * ks1
            + offs_n[:, None] * ks2
            + offs_d[None, :] * ks3,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = _softcap_log2(qk, softcap)

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        key_mask = offs_n[None, :] < N_CTX
        qk = tl.where(causal_mask & key_mask, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + b * vs0
            + kvh * vs1
            + offs_n[:, None] * vs2
            + offs_d[None, :] * vs3,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_causal_softcap(
    Q,
    K,
    V,
    O,
    softcap,
    qk_scale,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    qs3: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    ks3: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    vs3: tl.constexpr,
    os0: tl.constexpr,
    os1: tl.constexpr,
    os2: tl.constexpr,
    os3: tl.constexpr,
    BATCH: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)
    b: tl.constexpr = off_bh // Q_HEADS
    qh: tl.constexpr = off_bh - b * Q_HEADS
    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kvh: tl.constexpr = qh // GROUP_SIZE

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q + b * qs0 + qh * qs1 + offs_m[:, None] * qs2 + offs_d[None, :] * qs3,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_causal_softcap(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        softcap,
        qk_scale,
        b,
        qh,
        kvh,
        start_m,
        qs0,
        qs1,
        qs2,
        qs3,
        ks0,
        ks1,
        ks2,
        ks3,
        vs0,
        vs1,
        vs2,
        vs3,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O + b * os0 + qh * os1 + offs_m[:, None] * os2 + offs_d[None, :] * os3,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    qk_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_strided(q.shape, q.stride(), device=q.device, dtype=q.dtype)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 128 else 64
    block_d = _next_power_of_2(head_dim)

    # tl.dot is happiest with at least 16 columns and power-of-two K dimension.
    if block_d < 16:
        block_d = 16

    num_warps = 4
    if head_dim >= 128:
        num_warps = 8

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_causal_softcap[grid](
        q,
        k,
        v,
        out,
        softcap,
        qk_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BATCH=batch,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,
        num_stages=3,
    )

    return out
