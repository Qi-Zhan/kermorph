import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _tanh(x):
    return 2.0 * _sigmoid(2.0 * x) - 1.0


@triton.jit
def _prefix_softcap_attention_fwd(
    Q,
    K,
    V,
    O,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    kv_head = q_head // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((batch_id * Q_HEADS + q_head) * N_CTX) * HEAD_DIM
    kv_base = ((batch_id * KV_HEADS + kv_head) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        scores = SOFTCAP * _tanh(scores / SOFTCAP)

        prefix_mask = offs_n[None, :] < PREFIX_LENGTH
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        mask = (prefix_mask | causal_mask) & valid_mask

        weights = tl.where(mask, _sigmoid(scores) / N_CTX, 0.0)
        acc = tl.dot(weights.to(tl.float32), v, acc, input_precision="ieee")

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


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
    prefix_length = int(params["mask"]["prefix_length"])
    scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if seq_len >= 128:
        block_m = 16
        block_n = 64
    if head_dim >= 64:
        block_m = 16
        block_n = 32

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_softcap_attention_fwd[grid](
        q,
        k,
        v,
        out,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        SCALE=scale,
        SOFTCAP=softcap,
        PREFIX_LENGTH=prefix_length,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
