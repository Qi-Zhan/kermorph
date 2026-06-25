import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    kvh = qh // (QH // KVH)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((b * QH + qh) * N_CTX) * HEAD_DIM
    kv_base = ((b * KVH + kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k = tl.load(
            K + kv_base + cur_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE

        causal = cur_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (cur_n[None, :] < N_CTX) & causal
        weights = tl.where(valid, tl.maximum(qk, 0.0) * (1.0 / N_CTX), 0.0)

        v = tl.load(
            V + kv_base + cur_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc += tl.dot(weights.to(v.dtype), v)

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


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

    out = torch.empty_like(q)

    block_m = 16
    if seq_len <= 16:
        block_m = 16
    elif seq_len <= 64:
        block_m = 16
    else:
        block_m = 32

    block_n = 32
    block_d = _next_power_of_2(head_dim)
    block_d = max(16, block_d)

    scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _relu_causal_attn_fwd[grid](
        q, k, v, out,
        B=batch,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        SCALE=scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
