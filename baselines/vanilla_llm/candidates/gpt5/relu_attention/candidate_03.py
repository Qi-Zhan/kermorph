import torch
import triton
import triton.language as tl


@triton.jit
def _relu_causal_attn_fwd(
    Q, K, V, O,
    B: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_hq = tl.program_id(2)

    pid_hkv = pid_hq // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_base = ((pid_b * HQ + pid_hq) * N_CTX) * HEAD_DIM
    k_base = ((pid_b * HKV + pid_hkv) * N_CTX) * HEAD_DIM
    v_base = k_base
    o_base = q_base

    q = tl.load(
        Q + q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    scale: tl.constexpr = 1.0
    scale = rsqrt(HEAD_DIM)
    inv_n: tl.constexpr = 1.0
    inv_n = 1.0 / N_CTX

    for start_n in range(0, N_CTX, BLOCK_N):
        n = start_n + offs_n

        k = tl.load(
            K + k_base + n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            V + v_base + n[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        causal = n[None, :] <= offs_m[:, None]
        valid = (offs_m[:, None] < N_CTX) & (n[None, :] < N_CTX) & causal
        weights = tl.where(valid & (scores > 0.0), scores * inv_n, 0.0)

        acc += tl.dot(weights, v)

    tl.store(
        O + o_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


@triton.jit
def rsqrt(x: tl.constexpr):
    return 1.0 / tl.sqrt(x + 0.0)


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
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    group_size = q_heads // kv_heads
    out = torch.empty_like(q)

    block_m = 16 if seq_len <= 64 else 32
    block_n = 32 if seq_len <= 128 else 64
    block_d = _next_power_of_2(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch, q_heads)

    _relu_causal_attn_fwd[grid](
        q, k, v, out,
        B=batch,
        HQ=q_heads,
        HKV=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
