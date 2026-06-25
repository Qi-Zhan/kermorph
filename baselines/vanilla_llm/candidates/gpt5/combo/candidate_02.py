import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd(
    Q, K, V, O,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    q_head = pid_bh % tl.num_programs(1)
    # The launch grid's second dimension is B * QH; recover batch/head using QH
    # supplied implicitly as tl.num_programs(1) / B is not directly available.
    # Therefore the wrapper launches with a flattened order and passes q-head count
    # by encoding batch/head via constexpr strides and grid dimensions below.
    # Actual decoding is done with QH constexpr passed through tl.programs in wrapper.
    # This placeholder is overwritten in the specialized kernel below.
    return


@triton.jit
def _prefix_softcap_sigmoid_attn_fwd_qh(
    Q, K, V, O,
    q_stride_b: tl.constexpr, q_stride_h: tl.constexpr, q_stride_n: tl.constexpr, q_stride_d: tl.constexpr,
    k_stride_b: tl.constexpr, k_stride_h: tl.constexpr, k_stride_n: tl.constexpr, k_stride_d: tl.constexpr,
    v_stride_b: tl.constexpr, v_stride_h: tl.constexpr, v_stride_n: tl.constexpr, v_stride_d: tl.constexpr,
    o_stride_b: tl.constexpr, o_stride_h: tl.constexpr, o_stride_n: tl.constexpr, o_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    PREFIX_LENGTH: tl.constexpr,
    SOFTCAP: tl.constexpr,
    SM_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch = pid_bh // Q_HEADS
    q_head = pid_bh - batch * Q_HEADS
    kv_head = q_head // KV_GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q
        + batch * q_stride_b
        + q_head * q_stride_h
        + offs_m[:, None] * q_stride_n
        + offs_d[None, :] * q_stride_d,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k = tl.load(
            K
            + batch * k_stride_b
            + kv_head * k_stride_h
            + offs_n[:, None] * k_stride_n
            + offs_d[None, :] * k_stride_d,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        v = tl.load(
            V
            + batch * v_stride_b
            + kv_head * v_stride_h
            + offs_n[:, None] * v_stride_n
            + offs_d[None, :] * v_stride_d,
            mask=(offs_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        scores = tl.dot(q, tl.trans(k), input_precision="tf32") * SM_SCALE

        # scores = cap * tanh(scores / cap), implemented via sigmoid to avoid
        # depending on target-specific tanh availability.
        x = scores / SOFTCAP
        capped = SOFTCAP * (2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0)

        weights = 1.0 / (1.0 + tl.exp(-capped))

        prefix_mask = offs_n[None, :] < PREFIX_LENGTH
        causal_mask = offs_n[None, :] <= offs_m[:, None]
        valid_mask = (offs_m[:, None] < N_CTX) & (offs_n[None, :] < N_CTX) & (prefix_mask | causal_mask)

        weights = tl.where(valid_mask, weights * (1.0 / N_CTX), 0.0)

        acc += tl.dot(weights.to(tl.float32), v.to(tl.float32), input_precision="tf32")

    tl.store(
        O
        + batch * o_stride_b
        + q_head * o_stride_h
        + offs_m[:, None] * o_stride_n
        + offs_d[None, :] * o_stride_d,
        acc,
        mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM),
    )


def _next_power_of_2_at_least_16(x: int) -> int:
    return max(16, 1 << (int(x) - 1).bit_length())


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    batch, q_heads, seq_len, head_dim = (int(x) for x in q.shape)
    kv_heads = int(k.shape[1])

    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    softcap = float(params["score"]["softcap"])
    prefix_length = int(params["mask"]["prefix_length"])
    kv_group_size = q_heads // kv_heads

    out = torch.empty_like(q)

    block_m = 16
    block_n = 32
    block_d = _next_power_of_2_at_least_16(head_dim)
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_softcap_sigmoid_attn_fwd_qh[grid](
        q, k, v, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        Q_HEADS=q_heads,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        KV_GROUP_SIZE=kv_group_size,
        PREFIX_LENGTH=prefix_length,
        SOFTCAP=softcap,
        SM_SCALE=sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return out


def run_kernmorph_source(q, k, v, params):
    return generated_kernel(q, k, v, params)
