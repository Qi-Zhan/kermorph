import math
import torch
import triton
import triton.language as tl


@triton.jit
def _masked_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q_tile,
    k_base,
    v_base,
    q_abs,
    sm_scale_log2,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    N_CTX_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    for start_n in range(0, N_CTX_K, BLOCK_N):
        k_abs = start_n + offs_n

        k_tile = tl.load(
            k_base + k_abs[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=(k_abs[:, None] < N_CTX_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="tf32") * sm_scale_log2

        local_mask = (k_abs[None, :] <= q_abs[:, None]) & ((q_abs[:, None] - k_abs[None, :]) < WINDOW_SIZE)
        global_mask = k_abs[None, :] < GLOBAL_TOKENS
        attn_mask = (local_mask | global_mask) & (k_abs[None, :] < N_CTX_K)

        qk = tl.where(attn_mask, qk, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        p = tl.where(attn_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]

        v_tile = tl.load(
            v_base + k_abs[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=(k_abs[:, None] < N_CTX_K) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        if P_DTYPE == 0:
            p_dot = p.to(tl.float16)
        elif P_DTYPE == 1:
            p_dot = p.to(tl.bfloat16)
        else:
            p_dot = p

        acc = tl.dot(p_dot, v_tile, acc, input_precision="tf32")
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _global_sliding_window_attn_fwd(
    Q,
    K,
    V,
    O,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qn: tl.constexpr,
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
    stride_on: tl.constexpr,
    stride_od: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX_Q: tl.constexpr,
    N_CTX_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SM_SCALE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    GLOBAL_TOKENS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    P_DTYPE: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)

    batch_id = off_bh // Q_HEADS
    q_head = off_bh - batch_id * Q_HEADS
    kv_group = Q_HEADS // KV_HEADS
    kv_head = q_head // kv_group

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = Q + batch_id * stride_qb + q_head * stride_qh
    k_base = K + batch_id * stride_kb + kv_head * stride_kh
    v_base = V + batch_id * stride_vb + kv_head * stride_vh
    o_base = O + batch_id * stride_ob + q_head * stride_oh

    q_tile = tl.load(
        q_base + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd,
        mask=(offs_m[:, None] < N_CTX_Q) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    sm_scale_log2: tl.constexpr = SM_SCALE * 1.4426950408889634

    acc, l_i, m_i = _masked_attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q_tile,
        k_base,
        v_base,
        offs_m,
        sm_scale_log2,
        stride_kn,
        stride_kd,
        stride_vn,
        stride_vd,
        N_CTX_K,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        BLOCK_D,
        WINDOW_SIZE,
        GLOBAL_TOKENS,
        P_DTYPE,
    )

    acc = acc / l_i[:, None]

    tl.store(
        o_base + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od,
        acc,
        mask=(offs_m[:, None] < N_CTX_Q) & (offs_d[None, :] < HEAD_DIM),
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

    batch, q_heads, n_ctx_q, head_dim = (int(x) for x in q.shape)
    k_batch, kv_heads, n_ctx_k, k_dim = (int(x) for x in k.shape)
    v_batch, v_heads, v_ctx, v_dim = (int(x) for x in v.shape)

    if k_batch != batch or v_batch != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if kv_heads != v_heads:
        raise ValueError("k and v must have the same number of heads")
    if n_ctx_k != v_ctx:
        raise ValueError("k and v must have the same sequence length")
    if head_dim != k_dim or head_dim != v_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    mask_cfg = params["mask"]
    window_size = int(mask_cfg["window_size"])
    global_tokens = int(mask_cfg["global_tokens"])

    o = torch.empty_like(q)

    block_m = 16 if n_ctx_q <= 16 else 32
    block_n = 32 if n_ctx_k <= 32 else 64
    block_d = _next_power_of_2(head_dim)

    if q.dtype is torch.float16:
        p_dtype = 0
    elif q.dtype is torch.bfloat16:
        p_dtype = 1
    else:
        p_dtype = 2

    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(n_ctx_q, block_m), batch * q_heads, 1)

    _global_sliding_window_attn_fwd[grid](
        q,
        k,
        v,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX_Q=n_ctx_q,
        N_CTX_K=n_ctx_k,
        HEAD_DIM=head_dim,
        SM_SCALE=sm_scale,
        WINDOW_SIZE=window_size,
        GLOBAL_TOKENS=global_tokens,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        P_DTYPE=p_dtype,
        num_warps=4,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
