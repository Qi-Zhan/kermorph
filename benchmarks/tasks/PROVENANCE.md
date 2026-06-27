# Benchmark Task Source Provenance

This file records the provenance of the benchmark `source.py` programs as they
exist in this repository snapshot.

Current verified upstream snapshot for tutorial-derived source programs:

- Triton repository: `triton-lang/triton`
- Triton tag: `v3.4.0`
- Triton commit: `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`
- Triton release date: `2025-07-30`
- Local audit/reconciliation date: `2026-06-21`
- Project toolchain pin: `triton==3.4.0`, `torch==2.8.0`

Upstream Triton files are under the repository MIT-style `LICENSE`. The
`moe_grouped_gemm_gate` source also preserves the NVIDIA copyright block
already present in the upstream tutorial file.

The original first-import timestamp is not recoverable from local git history,
so this document records a verified upstream snapshot and the local adaptation
layer instead of claiming exact historical ingestion metadata.

## Local History

The benchmark task sources were introduced together by:

```text
361c93b Initial KernMorph scaffold
```

They were later adapted to the KernMorph source/reference/input interface by
local harness commits such as:

```text
bba97a1 Prepare value-guided patch synthesis framework
f755ce1 Generalize value-guided synthesis
e8ff173 Add source-kernel backends for row reductions
a7086b4 Generalize output-tail synthesis and restore matmul autotune
eec35c9 Generalize view lowering and multi-splice synthesis
```

These local adaptations are benchmark harness work. They do not imply new
upstream authorship for the copied Triton kernels.

## Attention Tasks

All attention variants share the same upstream source lineage:

- Upstream file: `python/tutorials/06-fused-attention.py`
- Upstream snapshot: Triton `v3.4.0` / commit `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`
- License: Triton upstream MIT-style `LICENSE`
- Retrieval/audit date for this manifest: `2026-06-21`
- Local dense-prefill GQA/MQA adaptation: Q/O keep query-head layout, K/V keep
  KV-head layout, and the Triton kernel maps a query head to
  `query_head // (query_heads / kv_heads)` instead of relying on wrapper-side
  `repeat_interleave`. The grouped-head organization follows the same indexing
  principle used by vLLM's Triton unified attention backend.

Tasks using this source lineage:

| Task | Source basis | Local adaptation |
| --- | --- | --- |
| `causal` | Triton fused attention tutorial | `run_kernmorph_source(q, k, v, params)` wrapper and task-local benchmark inputs; semantics live in `reference.py`. |
| `prefix_lm` | Triton fused attention tutorial | Same source kernel family with PrefixLM semantics in `reference.py`. |
| `causal_blockwise_mask` | Triton fused attention tutorial | Same source kernel family with block-restricted causal semantics in `reference.py`. |
| `share_question_mask` | Triton fused attention tutorial | Same source kernel family with shared-question semantics in `reference.py`. |
| `sliding_window` | Triton fused attention tutorial | Same source kernel family with sliding-window semantics in `reference.py`. |
| `global_sliding_window` | Triton fused attention tutorial | Same source kernel family with global-token semantics in `reference.py`. |
| `softcap` | Triton fused attention tutorial | Same source kernel family with softcap semantics in `reference.py`. |
| `relative_position` | Triton fused attention tutorial | Same source kernel family with relative-position bias semantics in `reference.py`. |
| `relu_attention` | Triton fused attention tutorial | Same source kernel family with ReLU-normalized attention semantics in `reference.py`. |
| `sigmoid_attention` | Triton fused attention tutorial | Same source kernel family with sigmoid-normalized attention semantics in `reference.py`. |
| `combo` | Triton fused attention tutorial | Same source kernel family with PrefixLM + softcap + sigmoid-normalized semantics in `reference.py`. |

## Non-Attention Tasks

These tasks reuse the same benchmark shape outside attention.

| Task | Upstream file or origin | Upstream snapshot / license | Local adaptation |
| --- | --- | --- | --- |
| `matmul_bias_gelu` | `python/tutorials/03-matrix-multiplication.py` | Triton `v3.4.0` / commit `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`, Triton MIT-style `LICENSE` | `run_kernmorph_source(a, b, bias, params)` wrapper with local dtype restoration and benchmark-specific entrypoint. |
| `softmax_masked_log` | `python/tutorials/02-fused-softmax.py` | Triton `v3.4.0` / commit `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`, Triton MIT-style `LICENSE` | `run_kernmorph_source(x, mask, params)` wrapper with task-local masked-log semantics in `reference.py`. |
| `moe_grouped_gemm_gate` | `python/tutorials/08-grouped-gemm.py` | Triton `v3.4.0` / commit `c817b9b63d40ead1ed023b7663f5ea14f676f4bc`, upstream file already carries an NVIDIA MIT-style header | `run_kernmorph_source(x, expert_weight, expert_bias, expert_ids, gate, params)` wrapper and benchmark-local routing contract. |
| `quant_gemm_per_channel` | Task-local W8A16 per-channel quantized GEMM source program | No external tutorial source in this repository | Authored in-repo as a benchmark source kernel. It uses a standard tiled Triton GEMM structure with int8 weights and per-output-channel scales, but it is not copied from Triton's block-scaled matmul tutorial. |
| `rmsnorm_residual_affine` | Task-local Triton source program | No external tutorial source in this repository | Authored in-repo as a benchmark-specific kernel. |
| `embedding_position_pool` | Task-local Triton source program | No external tutorial source in this repository | Authored in-repo as a benchmark-specific kernel. |
| `stencil_boundary_relu` | Task-local Triton source program | No external tutorial source in this repository | Authored in-repo as a benchmark-specific kernel. |

## Scope Notes

- `source.py` is the readable optimized Triton source artifact.
- `source_reference.py`, `reference.py`, `inputs.py`, `metrics.py`, and
  `spec.py` are benchmark harness files and are not part of upstream kernel
  provenance.
- Variant semantics belong in `reference.py` and `spec.py`, not in `source.py`.
- Task-local kernels are intentionally kept separate from tutorial-derived
  kernels so the provenance boundary stays explicit.
