import math
import torch
import triton
import triton.language as tl


@triton.jit
def _global_sliding_attn_fwd(
    Q, K, V, O,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qn: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_on: tl.constexpr, stride_od: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_qh = tl.program_id(2)

    pid_kvh: tl.constexpr = pid_qh // KV_GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + pid_b * stride_qb + pid_qh * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    qk_scale: tl.constexpr = 1.4426950408889634 / tl.sqrt(HEAD_DIM + 0.0)

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K + pid_b * stride_kb + pid_kvh * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd
        k = tl.load(k_ptrs, mask=offs_n[None, :] < N_CTX, other=0.0)

        qk = tl.dot(q, k, input_precision="ieee") * qk_scale

        local_mask = (offs_n[None, :] <= offs_m[:, None]) & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        global_mask = offs_n[None, :] < GLOBAL_TOKENS
        valid_mask = (offs_n[None, :] < N_CTX) & (local_mask | global_mask)

        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        alpha = tl.where(m_i == -3.4028234663852886e38, 0.0, alpha)

        l_ij = tl.sum(p, axis=1)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v_ptrs = V + pid_b * stride_vb + pid_kvh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        acc = tl.dot(p.to(v.dtype), v, acc, input_precision="ieee")
        m_i = m_ij

    out = acc / l_i[:, None]
    out = tl.where(l_i[:, None] > 0.0, out, 0.0)

    o_ptrs = O + pid_b * stride_ob + pid_qh * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out, mask=offs_m[:, None] < N_CTX)


def _get_mask_params(params, seq_len: int):
    mask_cfg = params.get("mask", {}) if isinstance(params, dict) else {}
    window_size = int(mask_cfg.get("window_size", seq_len))
    global_tokens = int(mask_cfg.get("global_tokens", 0))
    return window_size, global_tokens


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    window_size, global_tokens = _get_mask_params(params, seq_len)
    kv_group_size = q_heads // kv_heads

    o = torch.empty_like(q)

    block_m = 16
    block_n = 32
    if head_dim >= 64:
        block_m = 16
        block_n = 32
    if head_dim >= 128:
        block_m = 8
        block_n = 32

    grid = (triton.cdiv(seq_len, block_m), batch, q_heads)

    _global_sliding_attn_fwd[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        KV_GROUP_SIZE=kv_group_size,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
