import ast

from kernmorph.source_ir import (
    DeltaFragment,
    DeltaSplice,
    SourceCut,
    SourceValueHole,
    SourceValueSlot,
    SynthesisPatch,
    parse_source_program,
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
