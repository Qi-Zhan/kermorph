import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    SQ_B: tl.constexpr, SQ_H: tl.constexpr, SQ_N: tl.constexpr, SQ_D: tl.constexpr,
    SK_B: tl.constexpr, SK_H: tl.constexpr, SK_N: tl.constexpr, SK_D: tl.constexpr,
    SV_B: tl.constexpr, SV_H: tl.constexpr, SV_N: tl.constexpr, SV_D: tl.constexpr,
    SO_B: tl.constexpr, SO_H: tl.constexpr, SO_N: tl.constexpr, SO_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_qh = tl.program_id(2)

    GROUP_SIZE: tl.constexpr = Q_HEADS // KV_HEADS
    pid_kvh = pid_qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = Q + pid_b * SQ_B + pid_qh * SQ_H
    k_base = K + pid_b * SK_B + pid_kvh * SK_H
    v_base = V + pid_b * SV_B + pid_kvh * SV_H
    o_base = O + pid_b * SO_B + pid_qh * SO_H

    q = tl.load(
        q_base + offs_m[:, None] * SQ_N + offs_d[None, :] * SQ_D,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    scale: tl.constexpr = 1.0 / tl.sqrt(HEAD_DIM + 0.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_t = tl.load(
            k_base + offs_n[None, :] * SK_N + offs_d[:, None] * SK_D,
            mask=(offs_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, k_t, input_precision="ieee") * scale

        # scores = softcap * tanh(scores / softcap)
        # tanh(x) = 2 * sigmoid(2x) - 1
        capped = SOFTCAP * (2.0 * tl.sigmoid((2.0 / SOFTCAP) * scores) - 1.0)
        weights = tl.sigmoid(capped)

        prefix_mask = offs_n[None, :] < PREFIX_LEN
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_n[None, :] < N_CTX) & (prefix_mask | causal_mask)
        weights = tl.where(valid_mask, weights, 0.0)

        v_blk = tl.load(
            v_base + offs_n[:, None] * SV_N + offs_d[None, :] * SV_D,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        acc += tl.dot(weights.to(tl.float32), v_blk, input_precision="ieee")

    acc = acc / N_CTX

    tl.store(
        o_base + offs_m[:, None] * SO_N + offs_d[None, :] * SO_D,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    if head_dim >= 128:
        block_m = 16
        block_n = 32
    elif seq_len <= 32:
        block_m = 16
        block_n = 32
    else:
        block_m = 16
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch, q_heads)

    _prefix_softcap_sigmoid_attn_fwd[grid](
        q, k, v, out,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        SOFTCAP=softcap,
        PREFIX_LEN=prefix_length,
        SQ_B=q.stride(0), SQ_H=q.stride(1), SQ_N=q.stride(2), SQ_D=q.stride(3),
        SK_B=k.stride(0), SK_H=k.stride(1), SK_N=k.stride(2), SK_D=k.stride(3),
        SV_B=v.stride(0), SV_H=v.stride(1), SV_N=v.stride(2), SV_D=v.stride(3),
        SO_B=out.stride(0), SO_H=out.stride(1), SO_N=out.stride(2), SO_D=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
