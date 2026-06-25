import math
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_lm_sigmoid_softcap_attn_fwd(
    Q, K, V, O,
    scale: tl.constexpr,
    cap: tl.constexpr,
    prefix_length: tl.constexpr,
    B: tl.constexpr,
    QH: tl.constexpr,
    KVH: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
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
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // QH
    qh = pid_bh - b * QH
    kvh = qh // GROUP_SIZE

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q + b * stride_qb + qh * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in tl.range(0, N_CTX, BLOCK_N):
        cur_n = start_n + offs_n

        k_ptrs = K + b * stride_kb + kvh * stride_kh + cur_n[None, :] * stride_kn + offs_d[:, None] * stride_kd
        k = tl.load(k_ptrs, mask=(cur_n[None, :] < N_CTX) & (offs_d[:, None] < HEAD_DIM), other=0.0).to(tl.float32)

        scores = tl.dot(q, k, input_precision="ieee") * scale

        # softcap: cap * tanh(scores / cap), implemented via sigmoid for broad Triton compatibility
        x = scores / cap
        capped_scores = cap * (2.0 * tl.sigmoid(2.0 * x) - 1.0)

        weights = tl.sigmoid(capped_scores)

        # Prefix-LM mask: key is visible if it is in the prefix, or causally visible.
        mask = (cur_n[None, :] < N_CTX) & ((cur_n[None, :] < prefix_length) | (cur_n[None, :] <= offs_m[:, None]))
        weights = tl.where(mask, weights, 0.0) / N_CTX

        v_ptrs = V + b * stride_vb + kvh * stride_vh + cur_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=(cur_n[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0).to(tl.float32)

        acc += tl.dot(weights, v, input_precision="ieee")

    o_ptrs = O + b * stride_ob + qh * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM))


def _resolve_prefix_length(value, seq_len: int) -> int:
    if value == "auto_quarter":
        return max(1, seq_len // 4)
    if value == "auto_half":
        return max(1, seq_len // 2)
    if value == "auto_eighth":
        return max(1, seq_len // 8)
    return int(value)


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def generated_kernel(*task_inputs):
    q, k, v, params = task_inputs

    if not q.is_cuda:
        raise RuntimeError("generated_kernel requires CUDA tensors")

    batch = int(q.shape[0])
    q_heads = int(q.shape[1])
    seq_len = int(q.shape[2])
    head_dim = int(q.shape[3])
    kv_heads = int(k.shape[1])

    if int(k.shape[0]) != batch or int(v.shape[0]) != batch:
        raise ValueError("q, k, and v must have the same batch size")
    if int(k.shape[2]) != seq_len or int(v.shape[2]) != seq_len:
        raise ValueError("q, k, and v must have the same sequence length")
    if int(k.shape[3]) != head_dim or int(v.shape[3]) != head_dim:
        raise ValueError("q, k, and v must have the same head dimension")
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads={q_heads} must be a multiple of kv_heads={kv_heads}")

    score_params = params.get("score", {})
    mask_params = params.get("mask", {})
    cap = float(score_params.get("softcap", 50.0))
    prefix_length = _resolve_prefix_length(mask_params.get("prefix_length", max(1, seq_len // 4)), seq_len)

    o = torch.empty_like(q)

    block_m = 8
    block_n = 32
    block_d = _next_power_of_2(head_dim)
    group_size = q_heads // kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    grid = (triton.cdiv(seq_len, block_m), batch * q_heads)

    _prefix_lm_sigmoid_softcap_attn_fwd[grid](
        q, k, v, o,
        scale,
        cap,
        prefix_length,
        batch,
        q_heads,
        kv_heads,
        seq_len,
        head_dim,
        group_size,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=3,
    )

    return o
