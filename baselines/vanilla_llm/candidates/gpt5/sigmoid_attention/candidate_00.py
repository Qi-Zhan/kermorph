import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_causal_attention_fwd(
    Q, K, V, O,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH

    REPEATS: tl.constexpr = QH // KVH
    kvh = qh // REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((b * QH + qh) * N_CTX) * HEAD_DIM
    kv_base = ((b * KVH + kvh) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX),
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    inv_n = 1.0 / N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k = tl.load(
            K + kv_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(curr_n[:, None] < N_CTX),
            other=0.0,
        ).to(tl.float32)

        v = tl.load(
            V + kv_base + curr_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(curr_n[:, None] < N_CTX),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SM_SCALE

        causal = curr_n[None, :] <= offs_m[:, None]
        valid = causal & (curr_n[None, :] < N_CTX) & (offs_m[:, None] < N_CTX)

        weights = 1.0 / (1.0 + tl.exp(-scores))
        weights = tl.where(valid, weights * inv_n, 0.0)

        acc += tl.dot(weights, v, input_precision="ieee")

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX),
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = q.shape[0]
    q_heads = q.shape[1]
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    kv_heads = k.shape[1]

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len <= 16:
        block_n = 16
    elif seq_len <= 32:
        block_n = 32
    else:
        block_n = 64

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    num_warps = 4
    if head_dim >= 128:
        num_warps = 8

    _sigmoid_causal_attention_fwd[grid](
        q, k, v, output,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=3,
    )

    return output


run_kernmorph_source = generated_kernel
