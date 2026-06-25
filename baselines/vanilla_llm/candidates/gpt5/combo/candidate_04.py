import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    scale: tl.constexpr,
    cap: tl.constexpr,
    prefix_length: tl.constexpr,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    kvh = qh // KV_GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + (((b * QH + qh) * N_CTX + offs_m[:, None]) * HEAD_DIM + offs_d[None, :])
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    inv_n = 1.0 / N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K + (((b * KVH + kvh) * N_CTX + offs_n[:, None]) * HEAD_DIM + offs_d[None, :])
        k = tl.load(
            k_ptrs,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale

        # scores = cap * tanh(scores / cap)
        # tanh(x) = 2 * sigmoid(2x) - 1
        scores = cap * (2.0 * tl.sigmoid((2.0 / cap) * scores) - 1.0)

        weights = tl.sigmoid(scores) * inv_n

        prefix_mask = offs_n[None, :] < prefix_length
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        attn_mask = valid_mask & (prefix_mask | causal_mask)
        weights = tl.where(attn_mask, weights, 0.0)

        v_ptrs = V + (((b * KVH + kvh) * N_CTX + offs_n[:, None]) * HEAD_DIM + offs_d[None, :])
        v = tl.load(
            v_ptrs,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        acc += tl.dot(weights, v, input_precision="ieee")

    o_ptrs = O + (((b * QH + qh) * N_CTX + offs_m[:, None]) * HEAD_DIM + offs_d[None, :])
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v to have shape [batch, heads, seq_len, head_dim]")

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if int(v.shape[1]) != kv_heads:
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    out = torch.empty_like(q)

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])
    prefix_length = max(0, min(prefix_length, seq_len))

    block_m = 16 if seq_len >= 16 else _next_power_of_2(seq_len)
    block_n = 32 if seq_len >= 32 else _next_power_of_2(seq_len)
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_softcap_sigmoid_attn_fwd[grid](
        q, k, v, out,
        scale=1.0 / math.sqrt(head_dim),
        cap=softcap,
        prefix_length=prefix_length,
        B=batch,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        KV_GROUP_SIZE=q_heads // kv_heads,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
