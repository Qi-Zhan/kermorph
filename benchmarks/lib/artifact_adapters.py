from __future__ import annotations

import ast as py_ast
from pathlib import Path

from kernmorph.artifacts import ArtifactAdapter, ArtifactWrapperContext


ATTENTION_ARTIFACT_TASKS = {
    "baseline",
    "causal",
    "prefix_lm",
    "causal_blockwise_mask",
    "share_question_mask",
    "sliding_window",
    "global_sliding_window",
    "softcap",
    "relative_position",
    "relu_attention",
    "sigmoid_attention",
    "combo",
}


class GroupedKvAttentionAdapter:
    """Normalize grouped-KV attention inputs before calling the tutorial apply API."""

    def setup_statements(self, context: ArtifactWrapperContext) -> tuple[py_ast.stmt, ...]:
        if not {"q", "k", "v"}.issubset(context.public_args):
            return ()
        return tuple(
            py_ast.parse(
                """
if k.shape[1] != q.shape[1]:
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("q heads must be a multiple of kv heads")
    __kernmorph_kv_repeats = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(__kernmorph_kv_repeats, dim=1)
    v = v.repeat_interleave(__kernmorph_kv_repeats, dim=1)
"""
            ).body
        )


def artifact_adapters_for_task(task_dir: Path) -> tuple[ArtifactAdapter, ...]:
    if Path(task_dir).name not in ATTENTION_ARTIFACT_TASKS:
        return ()
    return (GroupedKvAttentionAdapter(),)
