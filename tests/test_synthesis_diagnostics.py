import ast
from types import SimpleNamespace

import pytest
import torch
from torch.fx import Graph, GraphModule

from kernmorph.graph_diff import FxDag, diff_fx_graphs
from kernmorph.delta_semantics import DeltaExpr, DeltaComputation
from kernmorph.synthesis import (
    _compile_delta_helper_function, _require_identity_anchor_access,
    _region_selection_diagnostics, _region_binding_diagnostics,
    UnsupportedSynthesisError, ProgramSynthesisLoop, SynthesisConfig,
)


def _graph(guard):
    graph = Graph()
    x = graph.placeholder('x')
    if guard:
        graph.call_function(torch.ops.aten._assert_tensor_metadata.default, (x,), {'dtype': torch.float32})
    cast = graph.call_function(torch.ops.aten.to.dtype, (x, torch.float64))
    graph.output(cast)
    return GraphModule({}, graph)


def test_metadata_guard_is_retained_but_not_a_numeric_anchor():
    source, target = _graph(False), _graph(True)
    overlay = diff_fx_graphs(source, target)
    assert not overlay.nodes_with('source')
    assert not overlay.nodes_with('target')
    assert len(overlay.target.metadata_constraints) == 1
    assert any(node.target_name == 'aten::to.dtype' for node in overlay.target.nodes.values())
    assert any('assert_tensor_metadata' in str(n.target) for n in target.graph.nodes)
    assert target(torch.randn(3)).dtype == torch.float64
    with pytest.raises(RuntimeError):
        target(torch.randn(3, dtype=torch.float16))


def _computation(indexes):
    values = [DeltaExpr('load', ('data', index)) for index in indexes]
    value = DeltaExpr('mul', tuple(values)) if len(values) == 2 else values[0]
    return DeltaComputation('out', DeltaExpr('index', ('i',)), value)


def test_helper_cannot_alias_two_different_reads_of_one_buffer():
    i = DeltaExpr('index', ('i',))
    offset = DeltaExpr('add', (i, 8))
    with pytest.raises(UnsupportedSynthesisError, match='distinct indexes'):
        _compile_delta_helper_function('helper', _computation([i, offset]))
    helper = _compile_delta_helper_function('helper', _computation([i, i]))
    # Repeated reads at exactly the same index remain legal common subexpressions.
    assert isinstance(helper.body[0], ast.Return)
    _require_identity_anchor_access(_computation([i, i]), 'data')


def test_single_reindexed_read_is_not_an_identity_anchor():
    i = DeltaExpr('index', ('i',))
    shifted = _computation([DeltaExpr('add', (i, 1))])
    # One shifted external read is representable; reusing an identity source
    # value for it is the unsupported operation.
    _compile_delta_helper_function('external_read_helper', shifted)
    with pytest.raises(UnsupportedSynthesisError, match='reindexed'):
        _require_identity_anchor_access(shifted, 'data')


def _lowering(name, status='available'):
    region = SimpleNamespace(target_output=name, summary=lambda: {'target_output': name})
    return SimpleNamespace(region=region, status=status, reason=None)


def test_partial_selection_and_unavailable_lowering_are_explicit():
    first, second = _lowering('one'), _lowering('two', 'unavailable')
    inputs = SimpleNamespace(delta_lowerings=(first, second))
    group = SimpleNamespace(lowering_index=0, options=(object(),))
    selection = (SimpleNamespace(group=group),)
    diag = _region_selection_diagnostics(inputs, selection)
    assert diag['status'] == 'partial_region_selection'
    assert diag['unselected_region_indexes'] == [1]
    binding = _region_binding_diagnostics(inputs, [group], ['two: lowering unavailable'])
    assert binding['regions_without_options'] == [1]
    assert binding['binding_failures'] == ['two: lowering unavailable']


def test_binding_diagnostics_survive_no_candidates_and_stats_disabled(monkeypatch):
    import kernmorph.synthesis as synthesis
    inputs = SimpleNamespace(delta_lowerings=(_lowering('changed'),), source_program=None,
                             source_runtime=SimpleNamespace(capture=None))
    monkeypatch.setattr(synthesis, 'build_source_binding_context', lambda *args: None)
    monkeypatch.setattr(synthesis, 'build_source_value_graph', lambda *args: None)
    monkeypatch.setattr(synthesis, '_collect_splice_groups', lambda *args: ([], ['changed: unsupported indexed access']))
    loop = ProgramSynthesisLoop(config=SynthesisConfig(collect_stats=False))
    result = loop.run(inputs, 'candidate')
    assert result.status == 'unavailable'
    assert result.stats is None
    assert result.summary()['diagnostics']['regions_without_options'] == [0]
    assert result.diagnostics['binding_failures'] == ['changed: unsupported indexed access']
    assert result.attempts == ()
    monkeypatch.setattr(synthesis, '_collect_splice_groups', lambda *args: ([], ['later failure']))
    later = loop.run(inputs, 'candidate')
    assert later.diagnostics['binding_failures'] == ['later failure']
    assert result.diagnostics['binding_failures'] == ['changed: unsupported indexed access']
