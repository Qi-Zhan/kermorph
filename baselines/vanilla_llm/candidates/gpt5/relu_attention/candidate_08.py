import math
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attention_fwd(
    Q, K, V, O,
    QH: tl.constexpr, KVH: tl.constexpr, N_CTX: tl.constexpr,
    sm_scale: tl.constexpr,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    off_b = pid_bh // QH
    off_qh = pid_bh - off_b * QH
    kv_group: tl.constexpr = QH // KVH
    off_kvh = off_qh // kv_group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + off_b * q_stride_b + off_qh * q_stride_h + offs_m[:, None] * q_stride_n + offs_d[None, :] * q_stride_d
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    inv_n: tl.constexpr = 1.0 / N_CTX

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n_base

        k_ptrs = K + off_b * k_stride_b + off_kvh * k_stride_h + offs_n[:, None] * k_stride_n + offs_d[None, :] * k_stride_d
        v_ptrs = V + off_b * v_stride_b + off_kvh * v_stride_h + offs_n[:, None] * v_stride_n + offs_d[None, :] * v_stride_d

        k = tl.load(k_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < N_CTX, other=0.0)

        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

        causal = offs_n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX)
        weights = tl.where(causal & valid & (scores > 0.0), scores * inv_n, 0.0)

        acc += tl.dot(weights, v)

    o_ptrs = O + off_b * o_stride_b + off_qh * o_stride_h + offs_m[:, None] * o_stride_n + offs_d[None, :] * o_stride_d
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < N_CTX)


def _check_inputs(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be rank-4 tensors with shape [batch, heads, seq_len, head_dim]")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, v batch dimensions must match")
    if k.shape != v.shape:
        raise ValueError("k and v must have the same shape")
    if q.shape[2] != k.shape[2] or q.shape[3] != k.shape[3]:
        raise ValueError("q, k, v sequence length and head dimension must match")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("q_heads must be a multiple of kv_heads")
    if q.shape[-1] not in (16, 32, 64, 128, 256):
        raise ValueError("HEAD_DIM must be one of 16, 32, 64, 128, 256")


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs
    _check_inputs(q, k, v)

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    kv_heads = int(k.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])

    output = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32
    if head_dim >= 128:
        block_m = 16
        block_n = 32

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _relu_causal_attention_fwd[grid](
        q, k, v, output,
        QH=q_heads,
        KVH=kv_heads,
        N_CTX=seq_len,
        sm_scale=sm_scale,
        q_stride_b=q.stride(0), q_stride_h=q.stride(1), q_stride_n=q.stride(2), q_stride_d=q.stride(3),
        k_stride_b=k.stride(0), k_stride_h=k.stride(1), k_stride_n=k.stride(2), k_stride_d=k.stride(3),
        v_stride_b=v.stride(0), v_stride_h=v.stride(1), v_stride_n=v.stride(2), v_stride_d=v.stride(3),
        o_stride_b=output.stride(0), o_stride_h=output.stride(1), o_stride_n=output.stride(2), o_stride_d=output.stride(3),
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=3,
    )
    return output


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
