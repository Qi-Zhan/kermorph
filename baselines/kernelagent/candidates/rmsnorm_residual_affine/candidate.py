import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"ROWS_PER_PROGRAM": 1}, num_warps=8, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 1}, num_warps=16, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 1}, num_warps=32, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 2}, num_warps=8, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 2}, num_warps=16, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 4}, num_warps=8, num_stages=1),
        triton.Config({"ROWS_PER_PROGRAM": 4}, num_warps=16, num_stages=1),
    ],
    key=["M", "N"],
)
@triton.jit
def _rmsnorm_residual_affine_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_rm: tl.constexpr,
    stride_ym: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask_n = offs < N

    weight = tl.load(
        weight_ptr + offs,
        mask=mask_n,
        other=0.0,
        cache_modifier=".ca",
    ).to(tl.float32)
    bias = tl.load(
        bias_ptr + offs,
        mask=mask_n,
        other=0.0,
        cache_modifier=".ca",
    ).to(tl.float32)

    if ROWS_PER_PROGRAM == 1:
        row = pid
        mask = mask_n & (row < M)

        x = tl.load(
            x_ptr + row * stride_xm + offs,
            mask=mask,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        residual = tl.load(
            residual_ptr + row * stride_rm + offs,
            mask=mask,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)

        y = x + residual
        ss = tl.sum(y * y, axis=0)
        rms = tl.rsqrt(ss / N + 1.0e-5)
        out = y * rms * weight + bias

        tl.store(
            out_ptr + row * stride_ym + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
            cache_modifier=".cg",
        )
    elif ROWS_PER_PROGRAM == 2:
        row0 = pid * 2
        row1 = row0 + 1

        mask0 = mask_n & (row0 < M)
        mask1 = mask_n & (row1 < M)

        x0 = tl.load(
            x_ptr + row0 * stride_xm + offs,
            mask=mask0,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        r0 = tl.load(
            residual_ptr + row0 * stride_rm + offs,
            mask=mask0,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)

        y0 = x0 + r0
        ss0 = tl.sum(y0 * y0, axis=0)
        rms0 = tl.rsqrt(ss0 / N + 1.0e-5)

        x1 = tl.load(
            x_ptr + row1 * stride_xm + offs,
            mask=mask1,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        r1 = tl.load(
            residual_ptr + row1 * stride_rm + offs,
            mask=mask1,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)

        out0 = y0 * rms0 * weight + bias
        tl.store(
            out_ptr + row0 * stride_ym + offs,
            out0.to(out_ptr.dtype.element_ty),
            mask=mask0,
            cache_modifier=".cg",
        )

        y1 = x1 + r1
        ss1 = tl.sum(y1 * y1, axis=0)
        rms1 = tl.rsqrt(ss1 / N + 1.0e-5)
        out1 = y1 * rms1 * weight + bias

        tl.store(
            out_ptr + row1 * stride_ym + offs,
            out1.to(out_ptr.dtype.element_ty),
            mask=mask1,
            cache_modifier=".cg",
        )
    else:
        for r in tl.static_range(0, ROWS_PER_PROGRAM):
            row = pid * ROWS_PER_PROGRAM + r
            mask = mask_n & (row < M)

            x = tl.load(
                x_ptr + row * stride_xm + offs,
                mask=mask,
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
            residual = tl.load(
                residual_ptr + row * stride_rm + offs,
                mask=mask,
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)

            y = x + residual
            ss = tl.sum(y * y, axis=0)
            rms = tl.rsqrt(ss / N + 1.0e-5)
            out = y * rms * weight + bias

            tl.store(
                out_ptr + row * stride_ym + offs,
                out.to(out_ptr.dtype.element_ty),
                mask=mask,
                cache_modifier=".cg",
            )


def kernel_function(x, residual, weight, bias):
    assert x.is_cuda and residual.is_cuda and weight.is_cuda and bias.is_cuda
    assert x.shape == residual.shape
    assert weight.shape[0] == x.shape[-1]
    assert bias.shape[0] == x.shape[-1]

    out = torch.empty_like(x)

    N = x.shape[-1]
    M = x.numel() // N
    BLOCK_SIZE = triton.next_power_of_2(N)

    x_2d = x.reshape(M, N)
    residual_2d = residual.reshape(M, N)
    out_2d = out.reshape(M, N)

    grid = lambda meta: (triton.cdiv(M, meta["ROWS_PER_PROGRAM"]),)

    _rmsnorm_residual_affine_kernel[grid](
        x_2d,
        residual_2d,
        weight,
        bias,
        out_2d,
        M,
        N,
        x_2d.stride(0),
        residual_2d.stride(0),
        out_2d.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return out