import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relative_causal_attn_fwd(
    Q, K, V, O,
    slope: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MODE: tl.constexpr,  # 0 = signed_distance, 1 = absolute_distance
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0) * BLOCK_M
    off_bh = tl.program_id(1)

    off_b = off_bh // QH
    off_qh = off_bh - off_b * QH

    # repeat_interleave mapping for GQA/MQA:
    # q head h attends to kv head floor(h / (QH / KVH)).
    GROUP: tl.constexpr = QH // KVH
    off_kvh = off_qh // GROUP

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_b * stride_qb
        + off_qh * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    sm_scale: tl.constexpr = 1.0 / tl.sqrt(HEAD_DIM + 0.0)
    log2e: tl.constexpr = 1.4426950408889634

    qk_scale: tl.constexpr = sm_scale * log2e
    bias_scale: tl.constexpr = slope * log2e

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + off_b * stride_kb
            + off_kvh * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)

        rel = offs_m[:, None] - offs_n[None, :]
        if MODE == 1:
            rel = tl.abs(rel)

        scores = qk * qk_scale + rel.to(tl.float32) * bias_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = causal & (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        scores = tl.where(valid, scores, -3.4028234663852886e38)

        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.exp2(scores - m_ij[:, None])
        p = tl.where(valid, p, 0.0)

        alpha = tl.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        v = tl.load(
            V
            + off_b * stride_vb
            + off_kvh * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    out = acc / l_i[:, None]

    tl.store(
        O
        + off_b * stride_ob
        + off_qh * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        out,
        mask=offs_m[:, None] < N_CTX,
    )


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel expects CUDA tensors")

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    rel = params["score"]["relative_position"]
    mode = rel["mode"]
    if mode == "signed_distance":
        mode_id = 0
    elif mode == "absolute_distance":
        mode_id = 1
    else:
        raise KeyError(f"unsupported relative position mode {mode!r}")

    slope = float(rel["slope"])

    output = torch.empty_like(q)

    block_m = min(16, triton.next_power_of_2(seq_len))
    block_n = min(32, triton.next_power_of_2(seq_len))

    # Keep dot tile dimensions practical for very small benchmark cases.
    block_m = max(1, block_m)
    block_n = max(1, block_n)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _relative_causal_attn_fwd[grid](
        q, k, v, output,
        slope=slope,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        MODE=mode_id,
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qn=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vb=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_ob=output.stride(0),
        stride_oh=output.stride(1),
        stride_on=output.stride(2),
        stride_od=output.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return output
