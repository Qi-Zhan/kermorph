import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attn_fwd(
    Q, K, V, O,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    DENOM: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qm: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_om: tl.constexpr,
    stride_od: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)

    off_b = off_bh // Q_HEADS
    off_qh = off_bh - off_b * Q_HEADS
    off_kvh = off_qh // GROUP_SIZE

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + off_b * stride_qb
        + off_qh * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, N_K, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = (
            K
            + off_b * stride_kb
            + off_kvh * stride_kh
            + curr_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k_t = tl.load(k_ptrs, mask=(curr_n[None, :] < N_K) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, k_t, input_precision="ieee") * SCALE

        causal = curr_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_Q) & (curr_n[None, :] < N_K) & causal
        weights = tl.maximum(scores, 0.0)
        weights = tl.where(valid, weights / DENOM, 0.0)

        v_ptrs = (
            V
            + off_b * stride_vb
            + off_kvh * stride_vh
            + curr_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=(curr_n[:, None] < N_K) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc += tl.dot(weights, v, input_precision="ieee")

    o_ptrs = (
        O
        + off_b * stride_ob
        + off_qh * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_Q) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq, head_dim]")

    batch, q_heads, n_q, head_dim = (int(x) for x in q.shape)
    kb, kv_heads, n_k, k_dim = (int(x) for x in k.shape)
    vb, v_heads, v_n, v_dim = (int(x) for x in v.shape)

    if batch != kb or batch != vb:
        raise ValueError("q, k, v batch sizes must match")
    if kv_heads != v_heads:
        raise ValueError("k and v head counts must match")
    if n_k != v_n:
        raise ValueError("k and v sequence lengths must match")
    if head_dim != k_dim or head_dim != v_dim:
        raise ValueError("q, k, v head dimensions must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    o = torch.empty_like(q)

    group_size = q_heads // kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    denom = float(n_k)

    block_d = _next_power_of_2(head_dim)
    block_m = 16 if n_q <= 64 else 32
    block_n = 32 if n_k <= 1024 else 64

    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _relu_causal_attn_fwd[grid](
        q, k, v, o,
        N_Q=n_q,
        N_K=n_k,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        SCALE=scale,
        DENOM=denom,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qm=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=o.stride(0),
        stride_oh=o.stride(1),
        stride_om=o.stride(2),
        stride_od=o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return o
