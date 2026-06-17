# Benchmark Task Source Provenance

This file records the current provenance of the benchmark `source.py` programs.
It is based on the source-file headers, `README.md`, and local git history.

This is not yet an exact upstream reproduction manifest. The repository did not
record the original upstream commit SHA, retrieval date, or Triton version for
the imported tutorial code. Treat the URLs below as source lineage and evidence,
not as byte-for-byte reconstruction metadata.

## Local History

The benchmark task sources were introduced together by:

```text
361c93b Initial KernMorph scaffold
```

Many task entrypoints and wrappers were later adapted for the KernMorph
source/reference/input interface by:

```text
bba97a1 Prepare value-guided patch synthesis framework
```

These local adaptations are part of the benchmark harness. They do not imply
that every task variant has a separate upstream Triton kernel.

## Attention Tasks

The attention tasks share the same source lineage: Triton's fused attention
tutorial implementation of FlashAttention v2. The `source.py` headers identify
the program as "Fused Attention", credit the OpenAI kernel team, and reference
FlashAttention v2, the original FlashAttention paper, and Rabe/Staats.

Upstream lineage:

- Triton fused attention tutorial:
  <https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html>
- FlashAttention v2 paper:
  <https://tridao.me/publications/flash2/flash2.pdf>
- FlashAttention paper:
  <https://arxiv.org/abs/2205.14135>
- Rabe and Staats:
  <https://arxiv.org/pdf/2112.05682v2.pdf>

Tasks using this source lineage:

| Task | Source basis | Variant role |
| --- | --- | --- |
| `baseline` | Triton fused attention tutorial | Dense bidirectional attention baseline. |
| `causal` | Triton fused attention tutorial | Standard causal target semantics. |
| `prefix_lm` | Triton fused attention tutorial | PrefixLM target semantics. |
| `causal_blockwise_mask` | Triton fused attention tutorial | Block-restricted causal target semantics. |
| `share_question_mask` | Triton fused attention tutorial | Shared-question target semantics. |
| `sliding_window` | Triton fused attention tutorial | Local causal sliding-window target semantics. |
| `global_sliding_window` | Triton fused attention tutorial | Sliding-window plus global-prefix target semantics. |
| `softcap` | Triton fused attention tutorial | Softcap score-transform target semantics. |
| `relative_position` | Triton fused attention tutorial | Relative-position bias target semantics. |
| `relu_attention` | Triton fused attention tutorial | ReLU-normalized attention target semantics. |
| `sigmoid_attention` | Triton fused attention tutorial | Sigmoid-normalized attention target semantics. |
| `combo` | Triton fused attention tutorial | Combined PrefixLM, softcap, and sigmoid-normalized target semantics. |

The variant semantics are defined by each task's `reference.py`, `inputs.py`,
and `spec.py`. The method input remains the optimized Triton `source.py` plus
the task-local references; `spec.py` is evaluation metadata.

## Non-Attention Tasks

These tasks were included to exercise the same source/reference/variant
benchmark shape outside attention. Their current source lineage is:

| Task | Family | Source lineage | Evidence in repository |
| --- | --- | --- | --- |
| `matmul_bias_gelu` | `matmul` | Triton matrix multiplication tutorial: <https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html> | `source.py` header is "Matrix Multiplication" and keeps tutorial prose. |
| `softmax_masked_log` | `softmax` | Triton fused softmax tutorial: <https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html> | `source.py` header is "Fused Softmax" and keeps tutorial prose. |
| `layernorm_rmsnorm` | `normalization` | Triton layer normalization tutorial: <https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html> | `source.py` header is "Layer Normalization" and keeps tutorial prose. |
| `moe_grouped_gemm_gate` | `moe` | Triton grouped GEMM tutorial lineage: <https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html> | `source.py` header is "Group GEMM" and includes the NVIDIA copyright/license block. |
| `quant_gemm_per_channel` | `quantized_gemm` | Triton block-scaled matmul tutorial lineage: <https://triton-lang.org/main/getting-started/tutorials/10-block-scaled-matmul.html> | `source.py` header is "Block Scaled Matrix Multiplication" and keeps tutorial prose. |
| `embedding_position_pool` | `embedding` | Task-local Triton source program. | No external tutorial header is present in `source.py`; `README.md` marks it task-local. |
| `stencil_boundary_relu` | `stencil` | Task-local Triton source program. | No external tutorial header is present in `source.py`; `README.md` marks it task-local. |

## Publication Checklist

Before treating this as final artifact metadata, pin the imported tutorial
sources more precisely:

- Record the upstream repository, commit SHA, file path, and retrieval date for
  each tutorial-derived source.
- Record local modifications relative to the upstream tutorial source.
- Confirm and preserve applicable license notices for each imported source.
- Keep task-local sources clearly separated from tutorial-derived sources.
