from pathlib import Path

from kernmorph.pipeline import KernMorph
import pytest

from kernmorph.fx_export import TaskGraphExportError, diff_task_fx_graphs, export_task_graphs


def test_task_fx_export_uses_task_local_inputs_without_spec(tmp_path):
    (tmp_path / "source_reference.py").write_text(
        """
import torch


def source_reference(x, params):
    y = torch.relu(x)
    return torch.sigmoid(y)
""",
        encoding="utf-8",
    )
    (tmp_path / "reference.py").write_text(
        """
import torch


def reference(x, params):
    y = torch.relu(x)
    z = y + float(params["offset"])
    return torch.sigmoid(z)
""",
        encoding="utf-8",
    )
    (tmp_path / "inputs.py").write_text(
        """
import torch


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {"offset": 1.0})
""",
        encoding="utf-8",
    )
    (tmp_path / "spec.py").write_text(
        "raise RuntimeError('spec.py must not be imported by KernMorph')\n",
        encoding="utf-8",
    )

    graphs = export_task_graphs(tmp_path)
    overlay = KernMorph().infer_graph_delta_for_task(tmp_path)

    assert graphs.tensor_arg_count == 1
    assert any("aten::relu" in node.label for node in overlay.nodes_with("both"))
    assert any("aten::sigmoid" in node.label for node in overlay.nodes_with("both"))
    assert any("aten::add" in node.label for node in overlay.nodes_with("target"))


def test_repository_tasks_export_to_overlay():
    task_root = Path(__file__).resolve().parents[1] / "benchmarks" / "tasks"
    failures = []
    for task_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        try:
            overlay = diff_task_fx_graphs(task_dir)
        except Exception as exc:  # noqa: BLE001 - report all task export failures together.
            failures.append(f"{task_dir.name}: {type(exc).__name__}: {exc}")
            continue
        assert overlay.nodes, task_dir.name
        assert overlay.edges, task_dir.name

    assert not failures


def test_task_fx_export_requires_kernmorph_input_hook(tmp_path):
    (tmp_path / "source_reference.py").write_text("def source_reference(x): return x\n", encoding="utf-8")
    (tmp_path / "reference.py").write_text("def reference(x): return x\n", encoding="utf-8")
    (tmp_path / "inputs.py").write_text(
        """
import torch


def make_inputs(spec, model, seq_len, dtype, device, seed):
    return (torch.randn(4, device=device),)
""",
        encoding="utf-8",
    )

    with pytest.raises(TaskGraphExportError, match="make_kernmorph_inputs"):
        export_task_graphs(tmp_path)
