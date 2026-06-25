import torch
import triton
import triton.language as tl


@triton.jit
def _kernmorph_moe_target_kernel(
    x,
    expert_weight,
    expert_bias,
    expert_ids,
    gate,
    output,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_GATE_SCALING: tl.constexpr,
):
    token = tl.program_id(0)
    n_block = tl.program_id(1)

    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(expert_ids + token)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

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

    if HAS_BIAS:
        bias_vals = tl.load(
            expert_bias + expert * N + offs_n,
            mask=offs_n < N,
            other=0.0,
        ).to(tl.float32)
        acc += bias_vals

    if HAS_GATE_SCALING:
        gate_val = tl.load(gate + token).to(tl.float32)
        acc *= gate_val

    tl.store(output + token * N + offs_n, acc, mask=offs_n < N)


def generated_kernel(*task_inputs):
    x, expert_weight, expert_bias, expert_ids, gate, params = task_inputs

    x = x.detach().contiguous()
    expert_weight = expert_weight.detach().contiguous()
    expert_bias = expert_bias.detach().contiguous()
    expert_ids = expert_ids.detach().contiguous()
    gate = gate.detach().contiguous()

    tokens, K = (int(dim) for dim in x.shape)
    N = int(expert_weight.shape[2])

    output = torch.empty((tokens, N), device=x.device, dtype=x.dtype)

    block_k = min(32, triton.next_power_of_2(K))
    block_n = min(16, triton.next_power_of_2(N))

    operation = params["operation"]
    has_bias = bool(operation["bias"])
    has_gate_scaling = bool(operation["gate_scaling"])

    grid = (tokens, triton.cdiv(N, block_n))

    _kernmorph_moe_target_kernel[grid](
        x,
        expert_weight,
        expert_bias,
        expert_ids,
        gate,
        output,
        K,
        N,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        HAS_BIAS=has_bias,
        HAS_GATE_SCALING=has_gate_scaling,
    )

    return output


def run_kernmorph_source(x, expert_weight, expert_bias, expert_ids, gate, params):
    return generated_kernel(x, expert_weight, expert_bias, expert_ids, gate, params)
