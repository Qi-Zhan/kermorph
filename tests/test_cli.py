from kernmorph.cli import build_parser, generate


def test_cli_writes_overlay_dot(tmp_path, capsys):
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
    assert '"pipeline"' in captured.out
    assert '"graph_delta"' in captured.out
    assert '"source_triton_value_capture"' in captured.out
    assert '"execution_correspondence"' in captured.out
    assert "overlay_visualization" in captured.out
    assert '"detail": "compact"' in captured.out
    dot = dot_path.read_text(encoding="utf-8")
    assert dot.startswith("digraph causal_overlay")
    assert "membership=target" in dot
    assert "aten::masked_fill" in dot
    assert "shape=(" not in dot
