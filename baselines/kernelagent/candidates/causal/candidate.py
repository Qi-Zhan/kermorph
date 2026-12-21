import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64},
            num_warps=4,
            num_stages=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 32},
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 32},
            num_warps=4,
            num_stages=3,
        ),
    ],
    key=["N_CTX", "HEAD_DIM"],
)
@triton.jit
def _causal_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_oz,
    stride_oh,
    stride_om,
    stride_od,
    Q_HEADS,
    N_CTX,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hz = tl.program_id(1)

    off_z = pid_hz // Q_HEADS
    off_h = pid_hz % Q_HEADS
    off_kv_h = off_h // GROUP_SIZE

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    row_mask = offs_m < N_CTX
    dim_mask = offs_d < HEAD_DIM

    q_base = off_z * stride_qz + off_h * stride_qh
    k_base = off_z * stride_kz + off_kv_h * stride_kh
    v_base = off_z * stride_vz + off_kv_h * stride_vh
    o_base = off_z * stride_oz + off_h * stride_oh

    q_ptrs = (
        q_ptr
        + q_base
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(
        q_ptrs,
        mask=row_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    qk_scale = 1.4426950408889634 / tl.sqrt(
        tl.full((), HEAD_DIM, dtype=tl.float32)
    )

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)

    end_n = tl.minimum(start_m + BLOCK_M, N_CTX)

    for start_n in tl.range(0, end_n, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = (
            k_ptr
            + k_base
            + offs_n[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        v_ptrs = (
            v_ptr
            + v_base
            + offs_n[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )

        if start_n + BLOCK_N <= start_m:
            k = tl.load(
                k_ptrs,
                mask=dim_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                v_ptrs,
                mask=dim_mask[None, :],
                other=0.0,
            )
        else:
            key_mask = offs_n < N_CTX
            k = tl.load(
                k_ptrs,
                mask=key_mask[:, None] & dim_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                v_ptrs,
                mask=key_mask[:, None] & dim_mask[None, :],
                other=0.0,
            )

        qk = tl.dot(q, tl.trans(k))
        qk = qk * qk_scale

        if start_n + BLOCK_N > start_m:
            valid_mask = (
                (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] < N_CTX)
            )
            qk = tl.where(valid_mask, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])

        if start_n + BLOCK_N > start_m:
            valid_mask = (
                (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] < N_CTX)
            )
            p = tl.where(valid_mask, p, 0.0)

        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc)

        l_ij = tl.sum(p, axis=1)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        o_ptr
        + o_base
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(
        o_ptrs,
        acc.to(tl.float16),
        mask=row_mask[:, None] & dim_mask[None, :],
    )


def kernel_function(q, k, v):
    assert q.ndim == 4
    assert k.ndim == 4
    assert v.ndim == 4

    assert q.device.type == "cuda"
    assert k.device == q.device
    assert v.device == q.device

    assert q.dtype == torch.float16
    assert k.dtype == torch.float16
    assert v.dtype == torch.float16

    assert q.shape[0] == k.shape[0] == v.shape[0]
    assert q.shape[2] == k.shape[2] == v.shape[2]
    assert q.shape[3] == k.shape[3] == v.shape[3]

    q_heads = q.shape[1]
    kv_heads = k.shape[1]

    assert kv_heads > 0
    assert q_heads % kv_heads == 0
    assert q.shape[-1] in (16, 32, 64, 128, 256)

    out = torch.empty_like(q)

    def grid(meta):
        return (
            triton.cdiv(q.shape[2], meta["BLOCK_M"]),
            q.shape[0] * q.shape[1],
        )

    _causal_attention_kernel[grid](
        q,
        k,
        v,
        out,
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
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        q_heads,
        q.shape[2],
        GROUP_SIZE=q_heads // kv_heads,
        HEAD_DIM=q.shape[-1],
    )

    return out