from kernmorph import KernMorph, collect_pipeline_evidence_for_task


def test_collect_pipeline_evidence_includes_target_values_and_delta_lowerings(tmp_path):
    (tmp_path / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    return x
""",
        encoding="utf-8",
    )
    (tmp_path / "source_reference.py").write_text(
        """
import torch


def source_reference(x, params):
    return torch.sigmoid(torch.relu(x))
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


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0, **kwargs):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {"offset": 1.0})
""",
        encoding="utf-8",
    )

    evidence = collect_pipeline_evidence_for_task(tmp_path)
    synthesis_inputs = evidence.synthesis_inputs
    summary = evidence.summary()

    assert "run_kernmorph_source" in synthesis_inputs.source_program.functions
    assert summary["source"]["path"].endswith("source.py")
    assert "text" not in summary["source"]
    assert "source_nodes" in summary["source"]
    assert evidence.target_fx_values.by_name(evidence.regions[0].target_output)
    assert synthesis_inputs.delta_lowerings
    assert synthesis_inputs.delta_lowerings[0].status in {"available", "unavailable"}
    assert synthesis_inputs.delta_lowerings[0].placeholder_inputs
    assert summary["target_graph_value_capture"]["status"] == "available"
    assert summary["delta_lowerings"][0]["placeholder_values"]
    text = evidence.to_text()
    assert "Synthesis evidence for" in text
    assert "Value correspondence:" in text
    assert "Delta lowerings:" in text
    assert "placeholders:" in text


def test_engine_pipeline_uses_synthesis_input_collector(tmp_path):
    (tmp_path / "source.py").write_text(
        """
def run_kernmorph_source(x, params):
    return x
""",
        encoding="utf-8",
    )
    (tmp_path / "source_reference.py").write_text(
        """
import torch


def source_reference(x, params):
    return torch.relu(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "reference.py").write_text(
        """
import torch


def reference(x, params):
    return torch.relu(x + float(params["offset"]))
""",
        encoding="utf-8",
    )
    (tmp_path / "inputs.py").write_text(
        """
import torch


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=0, **kwargs):
    torch.manual_seed(seed)
    return (torch.randn(4, device=device), {"offset": 1.0})
""",
        encoding="utf-8",
    )

    pipeline = KernMorph().run_pipeline_for_task(tmp_path)

    assert pipeline["graph_delta"]["status"] == "available"
    assert pipeline["target_graph_value_capture"]["status"] == "available"
    assert "delta_lowerings" in pipeline
