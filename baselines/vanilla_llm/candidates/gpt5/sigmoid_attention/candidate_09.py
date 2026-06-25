import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_sigmoid_attn_fwd(
    Q, K, V, O,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qt: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kt: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vt: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_ot: tl.constexpr, stride_od: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H_Q
    hq = pid_bh - b * H_Q
    hkv = hq // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + b * stride_qb
        + hq * stride_qh
        + offs_m[:, None] * stride_qt
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(
        q_ptrs,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + b * stride_kb
            + hkv * stride_kh
            + curr_n[:, None] * stride_kt
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            V
            + b * stride_vb
            + hkv * stride_vh
            + curr_n[:, None] * stride_vt
            + offs_d[None, :] * stride_vd
        )

        k = tl.load(
            k_ptrs,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_ptrs,
            mask=(curr_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SM_SCALE

        causal = curr_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (curr_n[None, :] < N_CTX) & causal

        weights = 1.0 / (1.0 + tl.exp(-scores))
        weights = tl.where(valid, weights, 0.0)
        weights = weights / N_CTX

        acc += tl.dot(weights, v, input_precision="ieee")

    o_ptrs = (
        O
        + b * stride_ob
        + hq * stride_oh
        + offs_m[:, None] * stride_ot
        + offs_d[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    out = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 1024 else 64
    block_d = _next_power_of_2(head_dim)

    group_size = q_heads // kv_heads
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _causal_sigmoid_attn_fwd[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H_Q=q_heads,
        H_KV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
