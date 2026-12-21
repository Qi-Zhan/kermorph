import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 256,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 1,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 256,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 1,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 256,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 1,
            },
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 256,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 4,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 256,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 1,
            },
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 128,
                "BLOCK_K": 32,
                "GROUP_SIZE_M": 1,
            },
            num_warps=4,
            num_stages=2,
        ),
    ],
    key=["TOKENS", "K", "N"],
)
@triton.jit
def _moe_grouped_gemm_gate_kernel(
    x_ptr,
    expert_weight_ptr,
    expert_bias_ptr,
    expert_ids_ptr,
    gate_ptr,
    out_ptr,
    TOKENS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)

    num_pid_m = tl.cdiv(TOKENS, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < TOKENS
    n_mask = offs_n < N

    m_start = pid_m * BLOCK_M
    expert = tl.load(
        expert_ids_ptr + m_start,
        mask=m_start < TOKENS,
        other=0,
        cache_modifier=".ca",
    ).to(tl.int32)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = (
        expert_weight_ptr
        + expert * K * N
        + offs_k[:, None] * N
        + offs_n[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_mask = offs_k < (K - k_start)

        x_vals = tl.load(
            x_ptrs,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
            cache_modifier=".ca",
        )
        w_vals = tl.load(
            w_ptrs,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
            cache_modifier=".cg",
        )

        acc = tl.dot(x_vals, w_vals, acc)

        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * N

    bias = tl.load(
        expert_bias_ptr + expert * N + offs_n,
        mask=n_mask,
        other=0.0,
        cache_modifier=".ca",
    ).to(tl.float32)

    gate = tl.load(
        gate_ptr + offs_m,
        mask=m_mask,
        other=0.0,
        cache_modifier=".ca",
    ).to(tl.float32)

    acc = (acc + bias[None, :]) * gate[:, None]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(
        out_ptrs,
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def kernel_function(x, expert_weight, expert_bias, expert_ids, gate):
    tokens = int(x.shape[0])
    k = int(x.shape[1])
    n = int(expert_weight.shape[2])

    output = torch.empty(
        (tokens, n),
        device=x.device,
        dtype=x.dtype,
    )

    grid = lambda meta: (
        triton.cdiv(tokens, meta["BLOCK_M"])
        * triton.cdiv(n, meta["BLOCK_N"]),
    )

    _moe_grouped_gemm_gate_kernel[grid](
        x,
        expert_weight,
        expert_bias,
        expert_ids,
        gate,
        output,
        TOKENS=tokens,
        K=k,
        N=n,
    )

    return output