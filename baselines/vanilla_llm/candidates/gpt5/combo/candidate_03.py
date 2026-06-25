import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    QH: tl.constexpr, KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SOFTCAP: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    SCALE: tl.constexpr,
    SQ_B: tl.constexpr, SQ_H: tl.constexpr, SQ_M: tl.constexpr, SQ_D: tl.constexpr,
    SK_B: tl.constexpr, SK_H: tl.constexpr, SK_M: tl.constexpr, SK_D: tl.constexpr,
    SV_B: tl.constexpr, SV_H: tl.constexpr, SV_M: tl.constexpr, SV_D: tl.constexpr,
    SO_B: tl.constexpr, SO_H: tl.constexpr, SO_M: tl.constexpr, SO_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // QH
    q_head = pid_bh - batch_id * QH

    # repeat_interleave semantics for grouped-query / multi-query KV heads
    repeats: tl.constexpr = QH // KVH
    kv_head = q_head // repeats

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + batch_id * SQ_B
        + q_head * SQ_H
        + offs_m[:, None] * SQ_M
        + offs_d[None, :] * SQ_D
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = (
            K
            + batch_id * SK_B
            + kv_head * SK_H
            + offs_n[:, None] * SK_M
            + offs_d[None, :] * SK_D
        )
        v_ptrs = (
            V
            + batch_id * SV_B
            + kv_head * SV_H
            + offs_n[:, None] * SV_M
            + offs_d[None, :] * SV_D
        )

        k = tl.load(k_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * SCALE

        # scores = cap * tanh(scores / cap)
        # tanh(x) = 2 * sigmoid(2x) - 1
        x = scores / SOFTCAP
        scores = SOFTCAP * (2.0 * tl.sigmoid(2.0 * x) - 1.0)

        allowed = (offs_n[None, :] < PREFIX_LEN) | (offs_n[None, :] <= offs_m[:, None])
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & allowed

        weights = tl.where(valid, tl.sigmoid(scores) * (1.0 / N_CTX), 0.0).to(tl.float32)
        acc += tl.dot(weights, v.to(tl.float32), input_precision="ieee")

    o_ptrs = (
        O
        + batch_id * SO_B
        + q_head * SO_H
        + offs_m[:, None] * SO_M
        + offs_d[None, :] * SO_D
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    softcap = float(params["score"]["softcap"])
    prefix_len = int(params["mask"]["prefix_length"])
    scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_softcap_sigmoid_attn_fwd[grid](
        q, k, v, out,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        SOFTCAP=softcap,
        PREFIX_LEN=prefix_len,
        SCALE=scale,
        SQ_B=q.stride(0), SQ_H=q.stride(1), SQ_M=q.stride(2), SQ_D=q.stride(3),
        SK_B=k.stride(0), SK_H=k.stride(1), SK_M=k.stride(2), SK_D=k.stride(3),
        SV_B=v.stride(0), SV_H=v.stride(1), SV_M=v.stride(2), SV_D=v.stride(3),
        SO_B=out.stride(0), SO_H=out.stride(1), SO_M=out.stride(2), SO_D=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )
    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
