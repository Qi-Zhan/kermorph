import math
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_inner_target(
    acc,
    l_i,
    m_i,
    q,
    K,
    V,
    qk_scale,
    softcap,
    off_z: tl.constexpr,
    off_hq: tl.constexpr,
    off_hkv: tl.constexpr,
    start_m: tl.constexpr,
    offs_m,
    offs_d: tl.constexpr,
    stride_kz: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vz: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_n_base = tl.arange(0, BLOCK_N)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k = tl.load(
            K
            + off_z * stride_kz
            + off_hkv * stride_kh
            + offs_n[:, None] * stride_kn
            + offs_d[None, :] * stride_kd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)).to(tl.float32)
        qk = qk * qk_scale

        # Target semantic change: Gemma-style soft-capping of attention logits.
        qk = softcap * tl.tanh(qk / softcap)

        # Target semantic change: causal attention mask.
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & causal_mask
        qk = tl.where(valid_mask, qk, -3.4028234663852886e38)

        qk_log2 = qk * 1.4426950408889634
        m_ij = tl.maximum(m_i, tl.max(qk_log2, axis=1))
        p = tl.math.exp2(qk_log2 - m_ij[:, None])
        p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, axis=1)

        acc = acc * alpha[:, None]

        v = tl.load(
            V
            + off_z * stride_vz
            + off_hkv * stride_vh
            + offs_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd,
            mask=offs_n[:, None] < N_CTX,
            other=0.0,
        )

        acc = tl.dot(p.to(tl.float32), v.to(tl.float32), acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_target(
    Q,
    K,
    V,
    O,
    sm_scale,
    softcap,
    Z: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    stride_qz: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kz: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vz: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_oz: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_on: tl.constexpr,
    stride_od: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // HQ
    off_hq = off_hz - off_z * HQ

    # GQA/MQA head expansion semantics:
    # k/v head h is repeated for consecutive q heads.
    REPEATS: tl.constexpr = HQ // HKV
    off_hkv = off_hq // REPEATS

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q
        + off_z * stride_qz
        + off_hq * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    acc, l_i, m_i = _attn_fwd_inner_target(
        acc,
        l_i,
        m_i,
        q,
        K,
        V,
        sm_scale,
        softcap,
        off_z,
        off_hq,
        off_hkv,
        start_m,
        offs_m,
        offs_d,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_vd,
        N_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
    )

    acc = acc / l_i[:, None]

    tl.store(
        O
        + off_z * stride_oz
        + off_hq * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


def _choose_block_m(seq_len: int) -> int:
    if seq_len <= 16:
        return 16
    if seq_len <= 64:
        return 32
    return 64


def _choose_block_n(seq_len: int) -> int:
    if seq_len <= 32:
        return 32
    if seq_len <= 128:
        return 64
    return 128


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    o = torch.empty_like(q)

    sm_scale = 1.0 / math.sqrt(head_dim)
    softcap = float(params["score"]["softcap"])

    block_m = _choose_block_m(seq_len)
    block_n = _choose_block_n(seq_len)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads, 1)

    _attn_fwd_target[grid](
        q,
        k,
        v,
        o,
        sm_scale,
        softcap,
        Z=batch,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        stride_qz=q.stride(0),
        stride_qh=q.stride(1),
        stride_qn=q.stride(2),
        stride_qd=q.stride(3),
        stride_kz=k.stride(0),
        stride_kh=k.stride(1),
        stride_kn=k.stride(2),
        stride_kd=k.stride(3),
        stride_vz=v.stride(0),
        stride_vh=v.stride(1),
        stride_vn=v.stride(2),
        stride_vd=v.stride(3),
        stride_oz=o.stride(0),
        stride_oh=o.stride(1),
        stride_on=o.stride(2),
        stride_od=o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )

    return o


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
