from __future__ import annotations

from pathlib import Path

from benchmarks.lib.artifact_adapters import artifact_adapters_for_task
from kernmorph.source_ir import SynthesisPatch, parse_source_program, render_candidate_artifact_source


def test_attention_artifact_adapter_inserts_grouped_kv_normalization(tmp_path):
    task_dir = tmp_path / "causal"
    task_dir.mkdir()
    source_path = task_dir / "source.py"
    source_path.write_text(
        """
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(q, k, v, o, BLOCK_M: tl.constexpr):
    return


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sm_scale, warp_specialize=True):
        _attn_fwd[(1,)](q, k, v, q, BLOCK_M=128, warp_specialize=warp_specialize)
        return q


attention = _attention.apply


def run_kernmorph_source(q, k, v, params):
    sm_scale = 1.0
    _attn_fwd[(1,)](q, k, v, q, BLOCK_M=128, warp_specialize=False)
    return q
""",
        encoding="utf-8",
    )
    program = parse_source_program(source_path)

    rendered = render_candidate_artifact_source(
        program,
        SynthesisPatch(splices=()),
        function_name="generated_kernel",
        artifact_adapters=artifact_adapters_for_task(Path("causal")),
    )

    assert "k = k.repeat_interleave(__kernmorph_kv_repeats, dim=1)" in rendered
    assert "v = v.repeat_interleave(__kernmorph_kv_repeats, dim=1)" in rendered
