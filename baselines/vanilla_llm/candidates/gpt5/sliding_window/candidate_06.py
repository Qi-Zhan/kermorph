import math
import torch
import triton
import triton.language as tl


@triton.jit
def _sliding_attn_fwd(
    Q,
    K,
    V,
    O,
    sm_scale: tl.constexpr,
    Z: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    off_z = off_hz // HQ
    off_hq = off_hz - off_z * HQ

    REPEATS: tl.constexpr = HQ // HKV
    off_hkv = off_hq // REPEATS

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = ((off_z * HQ + off_hq) * N_CTX) * HEAD_DIM
    kv_base = ((off_z * HKV + off_hkv) * N_CTX) * HEAD_DIM

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    qk_scale: tl.constexpr = sm_scale * 1.4426950408889634

    m_i = tl.full([BLOCK_M], -1.0e20, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K + kv_base + offs_n[None, :] * HEAD_DIM + offs_d[:, None],
            mask=offs_n[None, :] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        causal_mask = offs_n[None, :] <= offs_m[:, None]
        window_mask = (offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE
        bounds_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        mask = causal_mask & window_mask & bounds_mask

        qk = tl.where(mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v = tl.load(
            V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]

    tl.store(
        O + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _get_window_size(params):
    try:
        return int(params["mask"]["window_size"])
    except Exception:
        return int(params.get("window_size", 1))


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size = _get_window_size(params)
    sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    if seq_len <= 16:
        block_m = 16
    elif seq_len <= 64:
        block_m = 32
    else:
        block_m = 64

    block_n = 32
    if seq_len >= 128:
        block_n = 64

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _sliding_attn_fwd[grid](
        q,
        k,
        v,
        out,
        sm_scale,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        window_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
