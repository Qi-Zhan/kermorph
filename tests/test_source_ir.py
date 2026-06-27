import ast

from kernmorph.source_ir import (
    DeltaFragment,
    DeltaSplice,
    KernelArgument,
    LoopDomainInterval,
    LoopDomainRefinement,
    SourceCut,
    SourceValueHole,
    SourceValueSlot,
    SynthesisPatch,
    parse_source_program,
    render_candidate_artifact_source,
    render_candidate_source,
)


def test_source_program_discovers_launched_triton_kernel_and_source_nodes(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    vals = tl.load(x + offsets, mask=mask, other=0.0)
    z_vals = vals + 1.0
    tl.store(out + offsets, z_vals, mask=mask)


def run_kernmorph_source(x, params):
    _kernel[(1,)](x, x, x.numel(), BLOCK=4)
    return x
""",
        encoding="utf-8",
    )

    program = parse_source_program(source_path)

    assert "run_kernmorph_source" in program.functions
    assert program.kernels["_kernel"].launched_from_entrypoint
    assert any(info.kind == "assignment" and info.name == "z_vals" for info in program.source_map.values())
    assert any("call:tl.load" in node_id for node_id in program.source_map)
    assert any(info.kind == "mask_expr" for info in program.source_map.values())
    assert any(info.kind == "arithmetic_expr" for info in program.source_map.values())


def test_source_program_discovers_kernel_launched_through_python_wrapper(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets)
    tl.store(x + offsets, values)


def launch(x):
    _kernel[(1,)](x, BLOCK=4)


def run_kernmorph_source(x, params):
    launch(x)
    return x
""",
        encoding="utf-8",
    )

    program = parse_source_program(source_path)

    assert program.kernels["_kernel"].launched_from_entrypoint


def test_render_candidate_source_applies_delta_splice_without_raw_source(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x
    return y
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    assign_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    return_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "return"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(
                DeltaSplice(
                    cut=SourceCut(
                        slot=SourceValueSlot(
                            producer_node_id=assign_id,
                            consumer_node_id=return_id,
                            value_name="y",
                        ),
                        input_holes=(SourceValueHole("value", source_node_id=assign_id, value_name="y"),),
                    ),
                    fragment=DeltaFragment(
                        statements=(ast.parse('y = y + float(params["offset"])').body[0],),
                        output_name="y",
                    ),
                ),
            )
        ),
        function_name="generated_kernel",
    )

    assert "def generated_kernel" in rendered
    assert "y = y + float(params['offset'])" in rendered
    assert "return y" in rendered


def test_render_candidate_source_replaces_expression_node(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
def run_kernmorph_source(x, params):
    y = x + 1
    return y
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    assign_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "assignment" and info.name == "y"
    )
    expr_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "run_kernmorph_source" and info.kind == "arithmetic_expr"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(
                DeltaSplice(
                    cut=SourceCut(
                        slot=SourceValueSlot(
                            producer_node_id=assign_id,
                            slot_node_id=expr_id,
                            value_name="x + 1",
                            value_expr=ast.parse("x + 1", mode="eval").body,
                        ),
                        placement="replace_expr",
                    ),
                    fragment=DeltaFragment(
                        statements=(ast.parse("__slot_output = value * 2").body[0],),
                    ),
                    bindings={"value": ast.parse("x + 1", mode="eval").body},
                ),
            )
        ),
        function_name="generated_kernel",
    )

    assert "def generated_kernel" in rendered
    assert "y = (x + 1) * 2" in rendered


def test_render_candidate_source_refines_tl_range_loop_domain(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(N_CTX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    for start_n in tl.range(0, N_CTX, BLOCK_N, warp_specialize=False):
        qk = start_n
    return


def run_kernmorph_source(x, params):
    _kernel[(1,)](x.numel(), BLOCK_M=16, BLOCK_N=16)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    loop_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "loop" and info.name == "start_n"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            loop_refinements=(
                LoopDomainRefinement(
                    loop_node_id=loop_id,
                    new_hi=ast.parse("tl.minimum(N_CTX, (start_m + 1) * BLOCK_M)", mode="eval").body,
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert (
        "for start_n in tl.range(0, tl.minimum(N_CTX, (start_m + 1) * BLOCK_M), "
        "BLOCK_N, warp_specialize=False):"
    ) in rendered
    assert "qk = start_n" in rendered


def test_render_candidate_source_refines_loop_lower_bound_alias(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(N_CTX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    lo, hi = (0, N_CTX)
    offset_y = lo
    for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=False):
        qk = start_n + offset_y
    return


def run_kernmorph_source(x, params):
    _kernel[(1,)](x.numel(), BLOCK_M=16, BLOCK_N=16)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    loop_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "loop" and info.name == "start_n"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            loop_refinements=(
                LoopDomainRefinement(
                    loop_node_id=loop_id,
                    new_lo=ast.parse("start_m * BLOCK_M", mode="eval").body,
                    new_hi=ast.parse("tl.minimum(N_CTX, (start_m + 1) * BLOCK_M)", mode="eval").body,
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "lo, hi = (start_m * BLOCK_M, N_CTX)" in rendered
    assert (
        "for start_n in tl.range(lo, tl.minimum(N_CTX, (start_m + 1) * BLOCK_M), "
        "BLOCK_N, warp_specialize=False):"
    ) in rendered
    assert "offset_y = lo" in rendered



def test_render_candidate_source_splits_multi_interval_loop_and_resets_alias_setup(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(N_CTX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    lo, hi = (0, N_CTX)
    offset_y = lo
    for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=False):
        qk = start_n + offset_y
    return


def run_kernmorph_source(x, params):
    _kernel[(1,)](x.numel(), BLOCK_M=16, BLOCK_N=16)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    loop_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "loop" and info.name == "start_n"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            loop_refinements=(
                LoopDomainRefinement(
                    loop_node_id=loop_id,
                    new_hi=ast.parse("tl.maximum(GLOBAL, start_m * BLOCK_M + BLOCK_M)", mode="eval").body,
                    intervals=(
                        LoopDomainInterval(
                            hi=ast.parse("GLOBAL", mode="eval").body,
                        ),
                        LoopDomainInterval(
                            lo=ast.parse("start_m * BLOCK_M - WINDOW", mode="eval").body,
                            hi=ast.parse("start_m * BLOCK_M + BLOCK_M", mode="eval").body,
                        ),
                    ),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "for start_n in tl.range(lo, GLOBAL, BLOCK_N, warp_specialize=False):" in rendered
    assert "lo, hi = (tl.maximum(start_m * BLOCK_M - WINDOW, (GLOBAL + (BLOCK_N - 1)) // BLOCK_N * BLOCK_N), N_CTX)" in rendered
    assert rendered.count("offset_y = lo") == 2
    second_reset = rendered.index("lo, hi = (tl.maximum(start_m * BLOCK_M - WINDOW")
    assert rendered.index("offset_y = lo", second_reset) > second_reset
    assert (
        "for start_n in tl.range(lo, start_m * BLOCK_M + BLOCK_M, BLOCK_N, "
        "warp_specialize=False):"
    ) in rendered


def test_render_candidate_source_deduplicates_split_loop_intervals(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(N_CTX: tl.constexpr):
    lo, hi = (0, N_CTX)
    offset_y = lo
    for start_n in tl.range(lo, hi, 16):
        value = start_n + offset_y
    return


def run_kernmorph_source(x, params):
    _kernel[(1,)](x.numel())
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    loop_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "loop" and info.name == "start_n"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            loop_refinements=(
                LoopDomainRefinement(
                    loop_node_id=loop_id,
                    intervals=(
                        LoopDomainInterval(hi=ast.parse("PREFIX", mode="eval").body),
                        LoopDomainInterval(hi=ast.parse("PREFIX", mode="eval").body),
                        LoopDomainInterval(
                            lo=ast.parse("WINDOW_LO", mode="eval").body,
                            hi=ast.parse("WINDOW_LO", mode="eval").body,
                        ),
                        LoopDomainInterval(
                            lo=ast.parse("WINDOW_LO", mode="eval").body,
                            hi=ast.parse("WINDOW_HI", mode="eval").body,
                        ),
                    ),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert rendered.count("for start_n in tl.range") == 2
    assert rendered.count("for start_n in tl.range(lo, PREFIX, 16):") == 1
    assert "tl.range(lo, WINDOW_LO, 16)" not in rendered
    assert "for start_n in tl.range(lo, WINDOW_HI, 16):" in rendered
    assert rendered.count("offset_y = lo") == 2


def test_render_candidate_source_merges_adjacent_unit_step_intervals(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(N_CTX: tl.constexpr):
    lo, hi = (0, N_CTX)
    offset_y = lo
    for start_n in tl.range(lo, hi):
        value = start_n + offset_y
    return


def run_kernmorph_source(x, params):
    _kernel[(1,)](x.numel())
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    loop_id = next(
        node_id
        for node_id, info in program.source_map.items()
        if info.function_name == "_kernel" and info.kind == "loop" and info.name == "start_n"
    )

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            loop_refinements=(
                LoopDomainRefinement(
                    loop_node_id=loop_id,
                    intervals=(
                        LoopDomainInterval(hi=ast.parse("MID", mode="eval").body),
                        LoopDomainInterval(
                            lo=ast.parse("MID", mode="eval").body,
                            hi=ast.parse("END", mode="eval").body,
                        ),
                    ),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert rendered.count("for start_n in tl.range") == 1
    assert "for start_n in tl.range(lo, END):" in rendered
    assert "MID" not in rendered
    assert rendered.count("offset_y = lo") == 1


def test_render_candidate_source_forwards_extra_kernel_argument_before_constexpr(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, n, BLOCK: tl.constexpr):
    vals = tl.load(x + tl.arange(0, BLOCK))
    tl.store(out + tl.arange(0, BLOCK), vals)


def run_kernmorph_source(x, bias, params):
    _kernel[(1,)](x, x, x.numel(), BLOCK=4)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_kernel",
                    arg_name="bias",
                    source_expr=ast.Name(id="bias", ctx=ast.Load()),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _kernel(x, out, n, bias, BLOCK: tl.constexpr):" in rendered
    assert "_kernel[1,](x, x, x.numel(), bias, BLOCK=4)" in rendered


def test_render_candidate_source_inserts_extra_kernel_argument_before_positional_constexpr(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, n: tl.constexpr, BLOCK: tl.constexpr):
    vals = tl.load(x + tl.arange(0, BLOCK))
    tl.store(out + tl.arange(0, BLOCK), vals)


def run_kernmorph_source(x, bias, params):
    _kernel[(1,)](x, x, x.numel(), BLOCK=4)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_kernel",
                    arg_name="bias",
                    source_expr=ast.Name(id="bias", ctx=ast.Load()),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _kernel(x, out, bias, n: tl.constexpr, BLOCK: tl.constexpr):" in rendered
    assert "_kernel[1,](x, x, bias, x.numel(), BLOCK=4)" in rendered


def test_render_candidate_source_forwards_kernel_argument_through_python_wrapper(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, BLOCK: tl.constexpr):
    vals = tl.load(x + tl.arange(0, BLOCK))
    tl.store(out + tl.arange(0, BLOCK), vals)


def launch_kernel(x, out):
    _kernel[(1,)](x, out, BLOCK=4)


def run_kernmorph_source(x, bias, params):
    launch_kernel(x, x)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_kernel",
                    arg_name="bias",
                    source_expr=ast.Name(id="bias", ctx=ast.Load()),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _kernel(x, out, bias, BLOCK: tl.constexpr):" in rendered
    assert "def launch_kernel(x, out, bias):" in rendered
    assert "_kernel[1,](x, out, bias, BLOCK=4)" in rendered
    assert "launch_kernel(x, x, bias)" in rendered


def test_render_candidate_source_forwards_argument_before_wrapper_defaults(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _kernel(x, out, bias, MODE: tl.constexpr):
    vals = tl.load(x + tl.arange(0, 4))
    tl.store(out + tl.arange(0, 4), vals)


def launch_kernel(x, out, mode=""):
    _kernel[(1,)](x, out, bias, MODE=mode)


def run_kernmorph_source(x, bias, params):
    launch_kernel(x, x)
    return x
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_kernel",
                    arg_name="bias",
                    source_expr=ast.Name(id="bias", ctx=ast.Load()),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def launch_kernel(x, out, bias, mode=''):" in rendered
    assert "launch_kernel(x, x, bias)" in rendered


def test_render_candidate_source_forwards_expression_kernel_argument(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import triton
import triton.language as tl


@triton.jit
def _inner(x, scale, BLOCK: tl.constexpr):
    return x * scale


@triton.jit
def _outer(x, scale, factor, BLOCK: tl.constexpr):
    return _inner(x, scale, BLOCK)


def run_kernmorph_source(x, scale, factor, params):
    return _outer(x, scale, factor, BLOCK=4)
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_inner",
                    arg_name="__km_scale_scale_factor",
                    source_expr=ast.BinOp(
                        left=ast.Name(id="scale", ctx=ast.Load()),
                        op=ast.Mult(),
                        right=ast.Name(id="factor", ctx=ast.Load()),
                    ),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _inner(x, scale, __km_scale_scale_factor, BLOCK: tl.constexpr):" in rendered
    assert "def _outer(x, scale, factor, __km_scale_scale_factor, BLOCK: tl.constexpr):" in rendered
    assert "_inner(x, scale, __km_scale_scale_factor, BLOCK)" in rendered
    assert "_outer(x, scale, factor, scale * factor, BLOCK=4)" in rendered


def test_render_candidate_artifact_uses_public_apply_entrypoint(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton


@triton.jit
def _attn_fwd(q, k, v, o, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    return


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sm_scale, warp_specialize=True):
        def grid(META):
            return (triton.cdiv(q.shape[2], META["BLOCK_M"]), q.shape[0] * q.shape[1], 1)
        _attn_fwd[grid](
            q,
            k,
            v,
            q,
            BLOCK_M=128,
            BLOCK_N=64,
            warp_specialize=warp_specialize,
        )
        return q


attention = _attention.apply


def run_kernmorph_source(q, k, v, params):
    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()
    if q.dtype != torch.float16:
        q = q.to(torch.float16)
        k = k.to(torch.float16)
        v = v.to(torch.float16)
    batch, heads, seq_len, head_dim = (int(dim) for dim in q.shape)
    block_m = min(8, seq_len)
    block_n = min(8, seq_len, head_dim)
    sm_scale = 1.0 / (head_dim ** 0.5)
    output = torch.empty_like(q)
    grid = (triton.cdiv(seq_len, block_m), batch * heads, 1)
    _attn_fwd[grid](
        q,
        k,
        v,
        output,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        warp_specialize=False,
    )
    return output
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_artifact_source(
        program,
        SynthesisPatch(splices=()),
        function_name="generated_kernel",
    )

    assert "def run_kernmorph_source" not in rendered
    assert "def generated_kernel(q, k, v, params):" in rendered
    assert "output = torch.empty_like(q)" not in rendered
    assert "BLOCK_M=block_m" not in rendered
    assert "__kernmorph_result = attention(q, k, v, sm_scale, False)" in rendered
    assert "__kernmorph_result = __kernmorph_result.to(__kernmorph_output_dtype)" in rendered
    assert "repeat_interleave" not in rendered


def test_render_candidate_artifact_does_not_expose_local_kernel_argument(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _inner(x, scale, BLOCK: tl.constexpr):
    return x * scale


@triton.jit
def _outer(x, scale, BLOCK: tl.constexpr):
    return _inner(x, scale, BLOCK)


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sm_scale, warp_specialize=True):
        _outer(q, sm_scale, BLOCK=4)
        return q


attention = _attention.apply


def run_kernmorph_source(q, k, v, params):
    sm_scale = 1.0
    _outer(q, sm_scale, BLOCK=4)
    return q
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_artifact_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_inner",
                    arg_name="__km_scale",
                    source_expr=ast.Name(id="sm_scale", ctx=ast.Load()),
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _inner(x, scale, __km_scale, BLOCK: tl.constexpr):" in rendered
    assert "_inner(x, scale, __km_scale, BLOCK)" in rendered
    assert "_outer(q, sm_scale, sm_scale, BLOCK=4)" in rendered
    assert "def generated_kernel(q, k, v, params):" in rendered
    assert "def generated_kernel(q, k, v, params, sm_scale):" not in rendered


def test_render_candidate_artifact_forwards_scalar_argument_through_apply_wrapper(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _inner(x):
    return x


@triton.jit
def _kernel(x, BLOCK: tl.constexpr):
    return _inner(x)


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, sm_scale, warp_specialize=True):
        _kernel(q, BLOCK=4)
        return q


attention = _attention.apply


def run_kernmorph_source(q, params):
    sm_scale = 1.0
    return attention(q, sm_scale, False)
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    rendered = render_candidate_artifact_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_inner",
                    arg_name="__km_scalar_params_mask_prefix_length",
                    source_expr=ast.parse("params['mask']['prefix_length']", mode="eval").body,
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _inner(x, __km_scalar_params_mask_prefix_length):" in rendered
    assert "def _kernel(x, __km_scalar_params_mask_prefix_length, BLOCK: tl.constexpr):" in rendered
    assert "_kernel(q, __km_scalar_params_mask_prefix_length, BLOCK=4)" in rendered
    assert "def forward(ctx, q, sm_scale, __km_scalar_params_mask_prefix_length, warp_specialize=True):" in rendered
    assert "attention(q, sm_scale, params['mask']['prefix_length'])" in rendered


def test_render_candidate_source_forwards_shape_scalar_to_launch_call(tmp_path):
    source_path = tmp_path / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _inner(x, q, BLOCK: tl.constexpr):
    return x


@triton.jit
def _kernel(x, BLOCK: tl.constexpr):
    q = x + 1
    return _inner(x, q, BLOCK)


def run_kernmorph_source(q, params):
    seq_len = int(q.shape[2])
    grid = (triton.cdiv(seq_len, 8),)
    _kernel[grid](q, BLOCK=8)
    return q
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)
    rendered = render_candidate_source(
        program,
        SynthesisPatch(
            splices=(),
            kernel_arguments=(
                KernelArgument(
                    kernel_name="_inner",
                    arg_name="__km_scalar_seq_len",
                    source_expr=ast.parse("int(q.shape[2])", mode="eval").body,
                ),
            ),
        ),
        function_name="generated_kernel",
    )

    assert "def _inner(x, q, __km_scalar_seq_len, BLOCK: tl.constexpr):" in rendered
    assert "def _kernel(x, __km_scalar_seq_len, BLOCK: tl.constexpr):" in rendered
    assert "_inner(x, q, __km_scalar_seq_len, BLOCK)" in rendered
    assert "_kernel[grid](q, int(q.shape[2]), BLOCK=8)" in rendered
