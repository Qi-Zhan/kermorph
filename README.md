# Triton Kernel Variant Benchmarks

This repository contains a reproducible benchmark scaffold for non-LLM
adaptation of Triton kernels.

The first goal is infrastructure, not a specific transformation method:

```text
Triton source kernels
+ task-local variant specifications
+ PyTorch correctness oracles
+ paper-style model/shape configurations
+ correctness and performance runners
```

Candidate implementations are loaded by module path. A future rule-based,
AST-based, template-based, or search-based method only needs to export a
callable matching the selected task's input tuple:

```python
def generated_kernel(*task_inputs):
    ...
```

## Layout

```text
benchmarks/
  configs/              # Paper-aligned sweep configs
  lib/                  # Shared loading and runtime utilities
  runners/              # CLI entrypoints
  tasks/                # One self-contained program sample per task
```

Each directory in `benchmarks/tasks/` contains:

```text
spec.py                # Task metadata and semantic parameters
inputs.py              # Task-local input generation
source_reference.py    # PyTorch source-semantics program for method input
reference.py           # PyTorch correctness oracle
metrics.py             # Task-local correctness/timing metrics
source.py              # Task-local copy of the original input program
```

## Dependencies

Runtime benchmarking requires PyTorch and Triton. Config loading uses PyYAML.
The project uses `uv` for environment management.

```bash
uv sync
```

Run commands through the uv-managed environment:

```bash
uv run python benchmarks/runners/run_correctness.py --help
```

## Correctness

Correctness compares a generated implementation against the task-local
reference. Inputs and correctness metrics are both task-local:

```text
generated/new Triton callable
vs.
benchmarks/tasks/<task>/reference.py
```

Pass the generated implementation as `module:function`:

```bash
uv run python benchmarks/runners/run_correctness.py \
  --task prefix_lm \
  --model llama2_7b \
  --seq-len 1024 \
  --dtype bf16 \
  --candidate path.to.generated_prefix_lm:attention
```

## Benchmarking

Benchmarking records task-local timing metrics.

```bash
uv run python benchmarks/runners/run_benchmark.py \
  --task causal \
  --model llama2_7b \
  --seq-len 1024 \
  --dtype bf16 \
  --candidate path.to.generated_causal:attention \
  --output results/performance.jsonl
```

Use `run_all.py` to sweep the paper-style model and sequence-length grid.

## Task Families

The initial task set includes the FlashAttention variants plus non-attention
kernel families that have the same source/reference/variant shape:

```text
matmul_bias_gelu
softmax_masked_log
rmsnorm_residual_affine
moe_grouped_gemm_gate
quant_gemm_per_channel
embedding_position_pool
stencil_boundary_relu
```

The matmul, softmax, grouped GEMM, and block-scaled matmul sources come from
Triton official tutorials. RMSNorm, embedding, and stencil use task-local Triton
source programs because there is no direct official tutorial with the same
semantic variant.

See `benchmarks/tasks/PROVENANCE.md` for the current source-lineage record and
the remaining publication checklist.

## KernMorph

KernMorph is the method shell for generating task candidates. Its method inputs
are only:

```text
source.py
source_reference.py
reference.py
inputs.py
```

`spec.py` is dataset/evaluation annotation, and `metrics.py` is runner-only
evaluation logic. KernMorph should not use either as method input.
`source.py` is the readable optimized source Triton program, not a baseline
placeholder or an optional extra.

The current implementation records this boundary in the returned pipeline
summary. During generation it exports `source_reference.py` and `reference.py`,
captures source-reference FX values, captures source Triton runtime values, and
reports source-node correspondence when available. Delta lowering asks PyTorch
Inductor for object-level LoopBody semantics for target-only FX regions; it does
not preserve generated Triton source as synthesis input. Source runtime capture
is task-local: each `source.py` exposes
`run_kernmorph_source(*task_inputs)`, and KernMorph interprets whatever Triton
kernel that entry point launches. Candidate synthesis already has a
generate-and-check loop; the concrete mutation policy is the
`synthesize_patch(SynthesisInputs, ...)` hook, which returns value-flow delta
splices that are rendered through the parsed `SourceProgram`. A
successful generate prints the candidate path:

```bash
uv run python -m kernmorph.cli --task causal --output-dir generated/kernmorph
# output /.../generated/kernmorph/causal/candidate.py
```

If synthesis has not produced a valid candidate, the command exits nonzero and
does not write a placeholder. Use `--summary-only` to inspect collected
evidence, or `--json-output result.json` to write the full pipeline record.

Each task's `inputs.py` exposes `make_kernmorph_inputs(...)` for this export
path, so FX sampling stays inside method inputs rather than consulting
`spec.py`.

See `docs/kernmorph.md` for the formal boundary.
