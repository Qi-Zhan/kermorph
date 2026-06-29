import torch
import triton
import triton.language as tl


@triton.jit
def _kernmorph_moe_grouped_gemm_target_kernel(
    x,
    expert_weight,
    expert_bias,
    expert_ids,
    gate,
    output,
    tokens: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    APPLY_BIAS: tl.constexpr,
    APPLY_GATE: tl.constexpr,
):
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(tokens, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)

    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    expert = tl.load(expert_ids + pid_m * BLOCK_M)

    x_ptrs = x + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = expert_weight + expert * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for start_k in range(0, K, BLOCK_K):
        k_mask = offs_k < K - start_k
        x_vals = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < tokens) & k_mask[None, :],
            other=0.0,
        )
        w_vals = tl.load(
            w_ptrs,
            mask=k_mask[:, None] & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(x_vals, w_vals, acc, input_precision="ieee")
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    out_vals = acc

    if APPLY_BIAS:
        bias_vals = tl.load(
            expert_bias + expert * N + offs_n,
            mask=offs_n < N,
            other=0.0,
        ).to(tl.float32)
        out_vals = out_vals + bias_vals[None, :]

    if APPLY_GATE:
        gate_vals = tl.load(
            gate + offs_m,
            mask=offs_m < tokens,
            other=0.0,
        ).to(tl.float32)
        out_vals = out_vals * gate_vals[:, None]

    out_ptrs = output + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < tokens) & (offs_n[None, :] < N)
    tl.store(out_ptrs, out_vals, mask=out_mask)


@triton.jit
def _kernmorph_moe_scalar_target_kernel(
    x,
    expert_weight,
    expert_bias,
    expert_ids,
    gate,
    output,
    tokens: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_BIAS: tl.constexpr,
    APPLY_GATE: tl.constexpr,
):
    token = tl.program_id(0)
    n_block = tl.program_id(1)

    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(expert_ids + token)

    acc = tl.zeros((BLOCK_N,), tl.float32)

    for start_k in range(0, K, BLOCK_K):
        offs_k = start_k + tl.arange(0, BLOCK_K)
        x_vals = tl.load(
            x + token * K + offs_k,
            mask=offs_k < K,
            other=0.0,
        ).to(tl.float32)
        w_vals = tl.load(
            expert_weight + expert * K * N + offs_k[:, None] * N + offs_n[None, :],
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_vals[:, None] * w_vals, axis=0)

    if APPLY_BIAS:
        bias_vals = tl.load(
            expert_bias + expert * N + offs_n,
            mask=offs_n < N,
            other=0.0,
        ).to(tl.float32)
        acc += bias_vals

    if APPLY_GATE:
        gate_val = tl.load(gate + token).to(tl.float32)
        acc *= gate_val

    tl.store(output + token * N + offs_n, acc, mask=offs_n < N)


def _get_operation_flag(params, name: str) -> bool:
    try:
        return bool(params.get("operation", {}).get(name, False))
    except AttributeError:
        return False


def generated_kernel(x, expert_weight, expert_bias, expert_ids, gate, params):
    x = x.detach().contiguous()
    expert_weight = expert_weight.detach().contiguous()
    expert_ids = expert_ids.detach().contiguous()

    if expert_bias is not None:
        expert_bias = expert_bias.detach().contiguous()
    if gate is not None:
        gate = gate.detach().contiguous()

    tokens, K = (int(dim) for dim in x.shape)
    experts = int(expert_weight.shape[0])
    N = int(expert_weight.shape[2])

    output = torch.empty((tokens, N), device=x.device, dtype=x.dtype)

    apply_bias = _get_operation_flag(params, "bias")
    apply_gate = _get_operation_flag(params, "gate_scaling")

    tokens_per_expert = (tokens + experts - 1) // experts
    block_m = min(32, max(1, tokens_per_expert & -tokens_per_expert))
    block_n = 64 if N < 128 else 128
    block_k = 64
    group_size_m = 4

    grid = (triton.cdiv(tokens, block_m) * triton.cdiv(N, block_n),)

    _kernmorph_moe_grouped_gemm_target_kernel[grid](
        x,
        expert_weight,
        expert_bias,
        expert_ids,
        gate,
        output,
        tokens,
        K,
        N,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        GROUP_SIZE_M=group_size_m,
        APPLY_BIAS=apply_bias,
        APPLY_GATE=apply_gate,
    )

    return output
