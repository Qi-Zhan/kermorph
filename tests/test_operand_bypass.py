import ast
from types import SimpleNamespace

import numpy as np
import torch

from kernmorph.correspondence import _row_coordinate_matches
from kernmorph.delta_region import find_replacement_regions, _find_operand_bypasses
from kernmorph.graph_diff import diff_fx_graphs
from kernmorph.bypass import compile_operand_bypass
from kernmorph.source_ir import parse_source_program, render_candidate_source, SynthesisPatch, KernelArgument
from kernmorph.source_values import build_source_value_graph


def _graphs(keep_other_use=False):
    class Source(torch.nn.Module):
        def forward(self, x, shift):
            shifted = x - shift
            y = shifted * shifted
            return y + shifted if keep_other_use else y
    class Target(torch.nn.Module):
        def forward(self, x, shift):
            y = x * x
            return y + (x - shift) if keep_other_use else y
    args = (torch.randn(3, 8), torch.randn(3, 1))
    return diff_fx_graphs(*(torch.export.export(m(), args, strict=False).graph_module for m in [Source, Target]))


def _regions(keep_other_use=False):
    # Unit-test extraction with explicit shared consumer anchors.
    overlay = _graphs(keep_other_use)
    overlay.matches.update({"mul": "mul", "add": "add"})
    return _find_operand_bypasses(overlay, {"sub"})


def test_pure_bypass_has_no_new_computation_and_requires_all_uses():
    regions = _regions()
    assert len(regions) == 1
    assert regions[0].kind == 'bypass'
    assert regions[0].source_bypass_op == 'aten::sub.Tensor'
    assert regions[0].source_bypass_inputs == ('x', 'shift')
    assert regions[0].target_nodes == ()
    assert not any(r.kind == 'bypass' for r in _regions(True))


def _snap(value, row):
    return SimpleNamespace(source_node_id='load', value=value, grid=(3, 1, 1), program_id=(row, 0, 0),
                           loop_vars={}, assigned_name='v', name='v', fn_name='kernel', line=1,
                           source_expr_id='expr', shape=np.shape(value), dtype='fp32')


def test_row_correspondence_checks_coordinates_and_multiple_programs():
    value = np.arange(24).reshape(3, 8).astype(np.float32)
    fx = SimpleNamespace(snapshots=[SimpleNamespace(value=value, node_name='x')])
    snapshots = [_snap(value[r], r) for r in range(3)]
    assert len(list(_row_coordinate_matches(fx, SimpleNamespace(snapshots=snapshots)))) == 1
    snapshots[1] = _snap(value[0], 1)
    assert not list(_row_coordinate_matches(fx, SimpleNamespace(snapshots=snapshots)))
    assert not list(_row_coordinate_matches(fx, SimpleNamespace(snapshots=snapshots[:1])))


def test_bypass_preserves_mask_and_unrelated_same_name_definitions(tmp_path):
    path = tmp_path / 'source.py'
    path.write_text('''
import triton
import triton.language as tl
@triton.jit
def kernel(X, S, O, N: tl.constexpr):
    cols = tl.arange(0, N)
    v = tl.load(X + cols)
    shift = tl.load(S)
    centered = tl.where(cols < N, v - shift, 0.)
    result = (v - shift) * centered
    v = tl.load(O + cols)
    other = v - shift
    tl.store(O + cols, result + other)
def run_kernmorph_source(x, shift):
    kernel[(1,)](x, shift, x, N=8)
    return x
''')
    program = parse_source_program(path)
    graph = build_source_value_graph(program)
    values = graph.ssa_graph_for_function('kernel').values
    v = next(x for x in values if x.name == 'v')
    shift = next(x for x in values if x.name == 'shift')
    correspondence = SimpleNamespace(matches=[SimpleNamespace(fx_node_id=n, source_node_id=d.producer_node_id,
                                  match_kind='row_coordinate') for n, d in [('x', v), ('shift', shift)]])
    region = _regions()[0]
    splices = compile_operand_bypass(program, graph, correspondence, region)
    assert len(splices) == 2
    rendered = render_candidate_source(program, SynthesisPatch(splices=splices), function_name='candidate')
    assert 'tl.where(cols < N, v, 0.0)' in rendered
    assert 'other = v - shift' in rendered
    assert 'result = v * centered' in rendered


def test_forward_two_distinct_formals_with_same_actual_and_global_expression(tmp_path):
    path = tmp_path / 'source.py'
    path.write_text('''
import torch
import triton
import triton.language as tl
@triton.jit
def kernel(x, N: tl.constexpr):
    pass
def run_kernmorph_source(x):
    kernel[(1,)](x, N=8)
    return x
''')
    program = parse_source_program(path)
    args = tuple(KernelArgument(kernel_name='kernel', arg_name=n, source_expr=ast.parse('torch.empty_like(x).numel()', mode='eval').body)
                 for n in ['new_n', 'new_m'])
    rendered = render_candidate_source(program, SynthesisPatch(splices=(), kernel_arguments=args), function_name='candidate')
    tree = ast.parse(rendered)
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript))
    assert len(call.args) == 3
    assert ast.dump(call.args[1]) == ast.dump(call.args[2])


def test_mixed_view_arithmetic_reaches_general_lowering():
    from kernmorph.delta_region import DeltaSubgraph, lower_view_subgraph_to_loop_body
    class ShiftedSlice(torch.nn.Module):
        def forward(self, x):
            return torch.sigmoid(x[:, 2:]) * x[:, :-2]
    graph = torch.export.export(ShiftedSlice(), (torch.randn(3, 8),), strict=False).graph_module
    subgraph = DeltaSubgraph(graph_module=graph, placeholders=("x",), placeholder_origins=("x",), output="mul")
    assert lower_view_subgraph_to_loop_body(subgraph) is None


def test_unrepresented_graph_change_cannot_be_treated_as_no_delta():
    import pytest
    from kernmorph.synthesis import SourcePatchCandidateGenerator, UnsupportedSynthesisError
    with pytest.raises(UnsupportedSynthesisError, match="no supported delta region"):
        next(SourcePatchCandidateGenerator().generate(
            SimpleNamespace(delta_lowerings=(), semantic_delta_present=True), "candidate"))
