import math
import torch
import triton
import triton.language as tl


@triton.jit
def _tanh_from_exp(x):
    y = tl.exp(-2.0 * x)
    return 2.0 / (1.0 + y) - 1.0


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qm: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_om: tl.constexpr, stride_od: tl.constexpr,
    N_Q: tl.constexpr,
    N_K: tl.constexpr,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QK_SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    PREFIX_LEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H_Q
    hq = pid_bh - b * H_Q
    kv_group: tl.constexpr = H_Q // H_K
    hk = hq // kv_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_Q, other=0.0)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in range(0, N_K, BLOCK_N):
        curr_n = start_n + offs_n

        k_ptrs = K + b * stride_kb + hk * stride_kh + curr_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V + b * stride_vb + hk * stride_vh + curr_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

        k = tl.load(k_ptrs, mask=curr_n[:, None] < N_K, other=0.0)
        v = tl.load(v_ptrs, mask=curr_n[:, None] < N_K, other=0.0)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * QK_SCALE
        scores = SOFTCAP * _tanh_from_exp(scores / SOFTCAP)

        weights = 1.0 / (1.0 + tl.exp(-scores))

        mask_prefix = curr_n[None, :] < PREFIX_LEN
        mask_causal = curr_n[None, :] <= offs_m[:, None]
        mask_valid = (offs_m[:, None] < N_Q) & (curr_n[None, :] < N_K)
        mask = (mask_prefix | mask_causal) & mask_valid

        weights = tl.where(mask, weights * (1.0 / N_K), 0.0)
        acc += tl.dot(weights.to(v.dtype), v, input_precision="ieee")

    o_ptrs = O + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_Q)


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, n_q, head_dim = q.shape
    _, kv_heads, n_k, k_head_dim = k.shape

    if head_dim != k_head_dim or v.shape[-1] != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    prefix_len = int(params["mask"]["prefix_length"])
    qk_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)

    block_m = 16
    block_n = 64
    if n_q <= 8:
        block_m = 8
    if n_k <= 16:
        block_n = 16
    elif n_k <= 32:
        block_n = 32

    grid = (triton.cdiv(n_q, block_m), batch * q_heads)

    _prefix_softcap_sigmoid_attn_fwd[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N_Q=n_q,
        N_K=n_k,
        H_Q=q_heads,
        H_K=kv_heads,
        HEAD_DIM=head_dim,
        QK_SCALE=qk_scale,
        SOFTCAP=softcap,
        PREFIX_LEN=prefix_len,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return out
