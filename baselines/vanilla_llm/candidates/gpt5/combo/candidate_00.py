import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_sigmoid_attn_fwd(
    Q, K, V, O,
    stride_qb: tl.constexpr, stride_qh: tl.constexpr, stride_qn: tl.constexpr, stride_qd: tl.constexpr,
    stride_kb: tl.constexpr, stride_kh: tl.constexpr, stride_kn: tl.constexpr, stride_kd: tl.constexpr,
    stride_vb: tl.constexpr, stride_vh: tl.constexpr, stride_vn: tl.constexpr, stride_vd: tl.constexpr,
    stride_ob: tl.constexpr, stride_oh: tl.constexpr, stride_on: tl.constexpr, stride_od: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_REPEATS: tl.constexpr,
    SM_SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch_id = pid_bh // Q_HEADS
    q_head = pid_bh - batch_id * Q_HEADS
    kv_head = q_head // KV_REPEATS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q
        + batch_id * stride_qb
        + q_head * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = (
            K
            + batch_id * stride_kb
            + kv_head * stride_kh
            + cur_n[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k = tl.load(k_ptrs, mask=(cur_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0)

        scores = tl.dot(q, k, out_dtype=tl.float32) * SM_SCALE

        # scores = softcap * tanh(scores / softcap)
        x = scores / SOFTCAP
        tanh_x = 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0
        scores = SOFTCAP * tanh_x

        # weights = sigmoid(scores).masked_fill(~prefix_lm_mask, 0) / nk
        sigmoid_scores = 1.0 / (1.0 + tl.exp(-scores))
        prefix_mask = (cur_n[None, :] < PREFIX_LENGTH) | (cur_n[None, :] <= offs_m[:, None])
        valid_mask = prefix_mask & (offs_m[:, None] < N_CTX) & (cur_n[None, :] < N_CTX)
        weights = tl.where(valid_mask, sigmoid_scores * (1.0 / N_CTX), 0.0)

        v_ptrs = (
            V
            + batch_id * stride_vb
            + kv_head * stride_vh
            + cur_n[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

        acc += tl.dot(weights, v, out_dtype=tl.float32)

    o_ptrs = (
        O
        + batch_id * stride_ob
        + q_head * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if kv_heads != int(v.shape[1]):
        raise ValueError("k and v must have the same number of heads")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])
    kv_repeats = q_heads // kv_heads

    output = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2(head_dim)

    # Keep tile dimensions within Triton's practical dot limits.
    if block_d < 16:
        block_d = 16

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_sigmoid_attn_fwd[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        KV_REPEATS=kv_repeats,
        SM_SCALE=1.0 / math.sqrt(head_dim),
        SOFTCAP=softcap,
        PREFIX_LENGTH=prefix_length,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return output
