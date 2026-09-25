import json

import kernmorph.pipeline as pipeline
from kernmorph.cli import build_parser, generate
from kernmorph.synthesis import CandidateSynthesis


def test_finite_math_flag_reaches_generation_config(tmp_path, monkeypatch):
    seen = {}

    def fake_generate(self, **kwargs):
        seen.update(kwargs)
        return {"candidate_path": str(tmp_path / "candidate.py"), "pipeline": {}}

    monkeypatch.setattr(pipeline.KernMorph, "generate", fake_generate)
    for flags, enabled in [
        ([], True),
        (["--assume-finite-math"], True),
        (["--no-assume-finite-math"], False),
    ]:
        options = ["--task", "combo", "--output-dir", str(tmp_path), *flags]
        assert generate(build_parser().parse_args(options)) == 0
        assert seen["synthesis_config"].assume_finite_math is enabled


def test_generation_namespace_without_new_flag_uses_default(tmp_path, monkeypatch):
    seen = {}

    def fake_generate(self, **kwargs):
        seen.update(kwargs)
        return {"candidate_path": str(tmp_path / "candidate.py"), "pipeline": {}}

    monkeypatch.setattr(pipeline.KernMorph, "generate", fake_generate)
    args = build_parser().parse_args(["--task", "combo", "--output-dir", str(tmp_path)])
    del args.assume_finite_math
    assert generate(args) == 0
    assert seen["synthesis_config"].assume_finite_math is True


def _fake_synthesize_candidate_for_task(inputs, function_name="generated_kernel", config=None):
    candidate_source = f"""
def {function_name}(*task_inputs):
    return task_inputs[0]
"""
    return CandidateSynthesis(
        status="available",
        candidate_source=candidate_source,
        verification={"status": "passed", "cases": []},
    )


def test_cli_writes_overlay_dot(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pipeline, "synthesize_candidate_for_task", _fake_synthesize_candidate_for_task)
    dot_path = tmp_path / "causal.dot"
    args = build_parser().parse_args(
        [
            "--task",
            "causal",
            "--output-dir",
            str(tmp_path / "generated"),
            "--force",
            "--overlay-dot",
            str(dot_path),
        ]
    )

    assert generate(args) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith("output ")
    dot = dot_path.read_text(encoding="utf-8")
    assert dot.startswith("digraph causal_overlay")
    assert "membership=target" in dot
    assert "aten::masked_fill" in dot
    assert "shape=(" not in dot


def test_cli_prints_evidence_summary_only(capsys):
    args = build_parser().parse_args(["--task", "causal", "--summary-only"])

    assert generate(args) == 0

    captured = capsys.readouterr()
    assert "Synthesis evidence for causal" in captured.out
    assert "Value correspondence:" in captured.out
    assert "Delta lowerings:" in captured.out
    assert '"pipeline"' not in captured.out


def test_cli_writes_json_output_on_success(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pipeline, "synthesize_candidate_for_task", _fake_synthesize_candidate_for_task)
    json_path = tmp_path / "result.json"
    args = build_parser().parse_args(
        [
            "--task",
            "causal",
            "--output-dir",
            str(tmp_path / "generated"),
            "--json-output",
            str(json_path),
        ]
    )

    assert generate(args) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith("output ")
    record = json.loads(json_path.read_text(encoding="utf-8"))
    assert record["candidate_path"].endswith("generated/causal/candidate.py")
    assert record["pipeline"]["synthesis"]["status"] == "available"


def test_cli_generates_causal_candidate(tmp_path, capsys):
    args = build_parser().parse_args(
        [
            "--task",
            "causal",
            "--output-dir",
            str(tmp_path / "generated"),
        ]
    )

    assert generate(args) == 0

    captured = capsys.readouterr()
    assert captured.out.startswith("output ")
    assert captured.err == ""
    candidate_path = tmp_path / "generated" / "causal" / "candidate.py"
    candidate = candidate_path.read_text(encoding="utf-8")
    assert "def generated_kernel" in candidate
    assert "_kernmorph_delta_0(qk, offs_m[:, None], start_n + offs_n[None, :], __km_scalar_seq_len)" in candidate
