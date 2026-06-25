import math
import torch
import triton
import triton.language as tl


@triton.jit
def _global_sliding_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H_Q
    hq = pid_bh - b * H_Q

    GROUP_SIZE: tl.constexpr = H_Q // H_KV
    hkv = hq // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((b * H_Q + hq) * N_CTX) * HEAD_DIM
    k_base = ((b * H_KV + hkv) * N_CTX) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    valid_q = offs_m < N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K + k_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale

        causal_local = (offs_n[None, :] <= offs_m[:, None]) & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        global_visible = offs_n[None, :] < GLOBAL_TOKENS
        attn_mask = valid_q[:, None] & (offs_n[None, :] < N_CTX) & (causal_local | global_visible)

        qk = tl.where(attn_mask, qk, -3.4028234663852886e38)

        row_max = tl.max(qk, axis=1)
        row_max = tl.where(valid_q, row_max, 0.0)
        old_m = tl.where(valid_q, m_i, 0.0)
        m_new = tl.maximum(old_m, row_max)

        p = tl.math.exp2(qk - m_new[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(old_m - m_new)
        alpha = tl.where(valid_q, alpha, 1.0)

        v = tl.load(
            V + v_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = tl.where(valid_q, m_new, m_i)

    out = acc / l_i[:, None]
    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        out,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    mask_cfg = params["mask"]
    window_size = int(mask_cfg["window_size"])
    global_tokens = int(mask_cfg["global_tokens"])

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32 if seq_len <= 1024 else 64
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _global_sliding_attn_fwd[grid](
        q, k, v, out,
        B=batch,
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out
