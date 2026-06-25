import math
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_sigmoid_attn_fwd(
    Q, K, V, O,
    NQ: tl.constexpr, NK: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    SQB: tl.constexpr, SQH: tl.constexpr, SQT: tl.constexpr, SQD: tl.constexpr,
    SKB: tl.constexpr, SKH: tl.constexpr, SKT: tl.constexpr, SKD: tl.constexpr,
    SVB: tl.constexpr, SVH: tl.constexpr, SVT: tl.constexpr, SVD: tl.constexpr,
    SOB: tl.constexpr, SOH: tl.constexpr, SOT: tl.constexpr, SOD: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // HQ
    hq = pid_bh - b * HQ
    group = HQ // HKV
    hkv = hq // group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q + b * SQB + hq * SQH + offs_m[:, None] * SQT + offs_d[None, :] * SQD,
        mask=(offs_m[:, None] < NQ) & (offs_d[None, :] < D),
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, NK, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_t = tl.load(
            K + b * SKB + hkv * SKH + offs_n[None, :] * SKT + offs_d[:, None] * SKD,
            mask=(offs_n[None, :] < NK) & (offs_d[:, None] < D),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, k_t, input_precision="ieee") * SCALE
        causal = (offs_m[:, None] < NQ) & (offs_n[None, :] < NK) & (offs_n[None, :] <= offs_m[:, None])

        weights = 1.0 / (1.0 + tl.exp(-scores))
        weights = tl.where(causal, weights / NK, 0.0)

        v = tl.load(
            V + b * SVB + hkv * SVH + offs_n[:, None] * SVT + offs_d[None, :] * SVD,
            mask=(offs_n[:, None] < NK) & (offs_d[None, :] < D),
            other=0.0,
        ).to(tl.float32)

        acc += tl.dot(weights, v, input_precision="ieee")

    tl.store(
        O + b * SOB + hq * SOH + offs_m[:, None] * SOT + offs_d[None, :] * SOD,
        acc,
        mask=(offs_m[:, None] < NQ) & (offs_d[None, :] < D),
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

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    nq = int(q.shape[2])
    nk = int(k.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if int(v.shape[1]) != kv_heads or int(v.shape[2]) != nk:
        raise ValueError("k and v must have matching head and sequence dimensions")

    out = torch.empty_like(q)

    block_m = min(16, _next_power_of_2(max(1, nq)))
    block_n = min(32, _next_power_of_2(max(1, nk)))
    block_d = _next_power_of_2(head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(nq, block_m), batch * q_heads)

    _causal_sigmoid_attn_fwd[grid](
        q, k, v, out,
        NQ=nq, NK=nk, HQ=q_heads, HKV=kv_heads, D=head_dim,
        SQB=q.stride(0), SQH=q.stride(1), SQT=q.stride(2), SQD=q.stride(3),
        SKB=k.stride(0), SKH=k.stride(1), SKT=k.stride(2), SKD=k.stride(3),
        SVB=v.stride(0), SVH=v.stride(1), SVT=v.stride(2), SVD=v.stride(3),
        SOB=out.stride(0), SOH=out.stride(1), SOT=out.stride(2), SOD=out.stride(3),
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
