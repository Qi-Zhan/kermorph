import torch

import triton
import triton.language as tl


def _autotune_configs():
    return [
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ]


@triton.jit
def _swizzle_tile(pid, m, n, block_m: tl.constexpr, block_n: tl.constexpr, group_m: tl.constexpr):
    grid_m = tl.cdiv(m, block_m)
    grid_n = tl.cdiv(n, block_n)
    width = group_m * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * group_m, group_m)
    pid_m = group_id * group_m + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K", "DO_RELU"])
@triton.jit
def _w8a16_per_channel_target_kernel(
    a,
    qweight,
    scales,
    zero_points,
    bias,
    output,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_qk: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    DO_RELU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_tile(pid, M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    q_ptrs = qweight + offs_k[:, None] * stride_qk + offs_n[None, :] * stride_qn

    scale = tl.load(scales + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
    zp = tl.load(zero_points + offs_n, mask=offs_n < N, other=0).to(a.dtype.element_ty)
    bias_vals = tl.load(bias + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        k_idx = start_k + offs_k
        a_vals = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < M) & (k_idx[None, :] < K),
            other=0.0,
        )
        q_vals = tl.load(
            q_ptrs,
            mask=(k_idx[:, None] < K) & (offs_n[None, :] < N),
            other=0,
        ).to(a.dtype.element_ty)

        q_vals = q_vals - zp[None, :]
        acc = tl.dot(a_vals, q_vals, acc=acc)

        a_ptrs += BLOCK_K * stride_ak
        q_ptrs += BLOCK_K * stride_qk

    acc = acc * scale[None, :] + bias_vals[None, :]

    if DO_RELU:
        acc = tl.maximum(acc, 0.0)

    out_ptrs = output + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(output.dtype.element_ty), mask=out_mask)


def _has_relu(params):
    try:
        epilogue = params.get("operation", {}).get("epilogue", [])
        return "relu" in epilogue
    except Exception:
        return False


def generated_kernel(*task_inputs):
    a, qweight, scales, zero_points, bias, params = task_inputs

    a = a.detach().contiguous()
    qweight = qweight.detach().contiguous()
    scales = scales.detach().contiguous()
    zero_points = zero_points.detach().contiguous()
    bias = bias.detach().contiguous()

    M, K = (int(dim) for dim in a.shape)
    qk, N = (int(dim) for dim in qweight.shape)
    if qk != K:
        raise ValueError(f"qweight K dimension {qk} does not match activation K dimension {K}")

    output = torch.empty((M, N), device=a.device, dtype=a.dtype)
    do_relu = _has_relu(params)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _w8a16_per_channel_target_kernel[grid](
        a,
        qweight,
        scales,
        zero_points,
        bias,
        output,
        M,
        K,
        N,
        a.stride(0),
        a.stride(1),
        qweight.stride(0),
        qweight.stride(1),
        output.stride(0),
        output.stride(1),
        do_relu,
    )
    return output


def run_kernmorph_source(a, qweight, scales, zero_points, bias, params):
    return generated_kernel(a, qweight, scales, zero_points, bias, params)
