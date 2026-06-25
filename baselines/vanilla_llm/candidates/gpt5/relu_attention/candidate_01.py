import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attn_fwd(
    Q, K, V, O,
    SCALE: tl.constexpr,
    INV_NK: tl.constexpr,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    qs_b: tl.constexpr, qs_h: tl.constexpr, qs_t: tl.constexpr, qs_d: tl.constexpr,
    ks_b: tl.constexpr, ks_h: tl.constexpr, ks_t: tl.constexpr, ks_d: tl.constexpr,
    vs_b: tl.constexpr, vs_h: tl.constexpr, vs_t: tl.constexpr, vs_d: tl.constexpr,
    os_b: tl.constexpr, os_h: tl.constexpr, os_t: tl.constexpr, os_d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + b * qs_b + qh * qs_h + offs_m[:, None] * qs_t + offs_d[None, :] * qs_d
    q_mask = (offs_m[:, None] < NQ) & (offs_d[None, :] < HEAD_DIM)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, NK, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = K + b * ks_b + kvh * ks_h + offs_n[:, None] * ks_t + offs_d[None, :] * ks_d
        v_ptrs = V + b * vs_b + kvh * vs_h + offs_n[:, None] * vs_t + offs_d[None, :] * vs_d

        kv_mask = (offs_n[:, None] < NK) & (offs_d[None, :] < HEAD_DIM)
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE

        causal_mask = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] < NQ) & (offs_n[None, :] < NK)
        weights = tl.where(causal_mask, tl.maximum(scores, 0.0) * INV_NK, 0.0)

        acc += tl.dot(weights, v, input_precision="ieee")

    o_ptrs = O + b * os_b + qh * os_h + offs_m[:, None] * os_t + offs_d[None, :] * os_d
    o_mask = (offs_m[:, None] < NQ) & (offs_d[None, :] < HEAD_DIM)
    tl.store(o_ptrs, acc, mask=o_mask)


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("expected q, k, v with shape [batch, heads, seq, head_dim]")

    batch, q_heads, nq, head_dim = (int(x) for x in q.shape)
    kb, kv_heads, nk, kd = (int(x) for x in k.shape)
    vb, vv_heads, vk, vd = (int(x) for x in v.shape)

    if kb != batch or vb != batch:
        raise ValueError("q, k, v batch dimensions must match")
    if kv_heads != vv_heads:
        raise ValueError("k and v head dimensions must match")
    if nk != vk:
        raise ValueError("k and v sequence dimensions must match")
    if kd != head_dim or vd != head_dim:
        raise ValueError("q, k, v head_dim dimensions must match")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    inv_nk = 1.0 / float(nk)
    group_size = q_heads // kv_heads

    grid = (triton.cdiv(nq, block_m), batch * q_heads)

    _relu_causal_attn_fwd[grid](
        q, k, v, out,
        SCALE=scale,
        INV_NK=inv_nk,
        B=batch,
        QH=q_heads,
        KVH=kv_heads,
        NQ=nq,
        NK=nk,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        qs_b=q.stride(0), qs_h=q.stride(1), qs_t=q.stride(2), qs_d=q.stride(3),
        ks_b=k.stride(0), ks_h=k.stride(1), ks_t=k.stride(2), ks_d=k.stride(3),
        vs_b=v.stride(0), vs_h=v.stride(1), vs_t=v.stride(2), vs_d=v.stride(3),
        os_b=out.stride(0), os_h=out.stride(1), os_t=out.stride(2), os_d=out.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out
