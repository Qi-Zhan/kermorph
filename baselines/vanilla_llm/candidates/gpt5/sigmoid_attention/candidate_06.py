import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_sigmoid_attn_fwd(
    Q, K, V, O,
    N_CTX: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)

    b = off_bh // Q_HEADS
    qh = off_bh - b * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kvh = qh // GROUP_SIZE

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((b * Q_HEADS + qh) * N_CTX) * HEAD_DIM
    kv_base = ((b * KV_HEADS + kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    sm_scale: tl.constexpr = 1.0 / tl.sqrt(HEAD_DIM + 0.0)
    norm: tl.constexpr = 1.0 / N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + kv_base + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, k, input_precision="ieee") * sm_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = offs_n[None, :] < N_CTX
        p = 1.0 / (1.0 + tl.exp(-scores))
        p = tl.where(causal & valid, p * norm, 0.0)

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        acc += tl.dot(p, v, input_precision="ieee")

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q_heads := int(q.shape[1]):
        pass
    kv_heads = int(k.shape[1])
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _causal_sigmoid_attn_fwd[grid](
        q,
        k,
        v,
        out,
        N_CTX=seq_len,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
