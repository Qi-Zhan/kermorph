import torch

from kernmorph.delta_region import find_replacement_regions
from kernmorph.graph_diff import diff_fx_graphs


def _export(module, *args):
    return torch.export.export(module.eval(), args, strict=False).graph_module


def test_find_replacement_region_across_source_only_subgraph():
    class Source(torch.nn.Module):
        def forward(self, scores, values):
            scaled = scores * 0.5
            weights = torch.softmax(scaled, dim=-1)
            return torch.matmul(weights, values)

    class Target(torch.nn.Module):
        def forward(self, scores, values):
            scaled = scores * 0.5
            weights = torch.sigmoid(scaled) / scaled.shape[-1]
            return torch.matmul(weights, values)

    scores = torch.randn(2, 4, 4)
    values = torch.randn(2, 4, 8)
    overlay = diff_fx_graphs(_export(Source(), scores, values), _export(Target(), scores, values))

    regions = find_replacement_regions(overlay)

    assert len(regions) == 1
    region = regions[0]
    assert region.kind == "replacement"
    assert region.source_anchor == "mul"
    assert region.target_anchor == "mul"
    assert region.source_consumer == "matmul"
    assert region.target_consumer == "matmul"
    assert region.target_output == "div"
    assert region.target_consumer_role == "arg:0"
    assert region.target_consumer_op == "aten::matmul"
    assert region.target_nodes == ("sigmoid", "div")
