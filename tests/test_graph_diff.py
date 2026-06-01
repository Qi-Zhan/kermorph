from io import StringIO

import torch

from kernmorph.graph_diff import diff_fx_graphs
from kernmorph.visualize import overlay_to_dot


def _export(module, *args):
    return torch.export.export(module.eval(), args, strict=False).graph_module


def test_overlay_represents_inserted_node_between_shared_anchors():
    class Source(torch.nn.Module):
        def forward(self, x):
            y = torch.relu(x)
            return torch.sigmoid(y)

    class Target(torch.nn.Module):
        def forward(self, x):
            y = torch.relu(x)
            z = y + 1.0
            return torch.sigmoid(z)

    x = torch.randn(4)
    overlay = diff_fx_graphs(_export(Source(), x), _export(Target(), x))

    both_labels = {node.label for node in overlay.nodes_with("both")}
    target_labels = {node.label for node in overlay.nodes_with("target")}

    assert any("aten::relu" in label for label in both_labels)
    assert any("aten::sigmoid" in label for label in both_labels)
    assert any("aten::add" in label for label in target_labels)

    source_edges = overlay.edges_with("source")
    target_edges = overlay.edges_with("target")
    assert any(
        "aten::relu" in overlay.nodes[edge.src].label
        and "aten::sigmoid" in overlay.nodes[edge.dst].label
        for edge in source_edges
    )
    assert any(
        "aten::relu" in overlay.nodes[edge.src].label
        and "aten::add" in overlay.nodes[edge.dst].label
        for edge in target_edges
    )
    assert any(
        "aten::add" in overlay.nodes[edge.src].label
        and "aten::sigmoid" in overlay.nodes[edge.dst].label
        for edge in target_edges
    )


def test_repeated_ops_match_by_context_not_label_only():
    class Source(torch.nn.Module):
        def forward(self, x, y, v):
            scores = torch.matmul(x, y.transpose(-1, -2)) * 0.5
            probs = torch.softmax(scores, dim=-1)
            return torch.matmul(probs, v)

    class Target(torch.nn.Module):
        def forward(self, x, y, v):
            scores = torch.matmul(x, y.transpose(-1, -2)) * 0.5
            mask = torch.ones_like(scores, dtype=torch.bool)
            masked = scores.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(masked, dim=-1)
            return torch.matmul(probs, v)

    x = torch.randn(2, 4, 8)
    y = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    overlay = diff_fx_graphs(_export(Source(), x, y, v), _export(Target(), x, y, v))

    matched_matmuls = [
        node
        for node in overlay.nodes_with("both")
        if "aten::matmul" in node.label
    ]
    target_only_labels = {node.label for node in overlay.nodes_with("target")}

    assert len(matched_matmuls) == 2
    assert any("aten::masked_fill" in label for label in target_only_labels)


def test_overlay_dot_prints_membership_and_fx_labels():
    class Source(torch.nn.Module):
        def forward(self, x):
            y = torch.relu(x)
            return torch.sigmoid(y)

    class Target(torch.nn.Module):
        def forward(self, x):
            y = torch.relu(x)
            z = y + 1.0
            return torch.sigmoid(z)

    x = torch.randn(4)
    overlay = diff_fx_graphs(_export(Source(), x), _export(Target(), x))

    dot = overlay_to_dot(overlay, name="inserted_node")
    assert dot.startswith("digraph inserted_node")
    assert "shape=record" in dot
    assert "membership=both" in dot
    assert "membership=target" in dot
    assert "op_code=call_function" in dot
    assert "aten::relu" in dot
    assert "aten::add" in dot
    assert "target:arg:0" in dot
    assert "num_users=" not in dot
    assert "shape=(" not in dot

    fx_dot = overlay_to_dot(overlay, name="inserted_node", detail="fx")
    assert "num_users=" in fx_dot
    assert "shape=(" in fx_dot

    buffer = StringIO()
    overlay.print_dot(file=buffer)
    assert buffer.getvalue().startswith("digraph overlay")


def test_dag_nodes_keep_raw_fx_values_for_execution():
    class Source(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    class Target(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x + 1.0)

    x = torch.randn(4)
    overlay = diff_fx_graphs(_export(Source(), x), _export(Target(), x))
    relu = next(node for node in overlay.target.nodes.values() if node.target_name.startswith("aten::relu"))
    placeholder = next(node for node in overlay.target.nodes.values() if node.op == "placeholder")

    assert callable(relu.target)
    assert hasattr(relu.args[0], "op")
    assert not isinstance(relu.args[0], str)
    assert placeholder.tensor_meta.dtype == torch.float32
