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

## Baselines

Use `run_baselines.py` to benchmark multiple paper baselines for one
task/configuration:

```bash
uv run python benchmarks/runners/run_baselines.py \
  --task causal \
  --baselines pytorch_eager torch_compile flex_attention qimeng_attention vanilla_llm kernmorph \
  --model llama2_7b \
  --seq-len 1024 \
  --dtype bf16 \
  --output results/baselines_a100.jsonl
```

Use `run_baseline_sweep.py` for paper-style sweeps:

```bash
uv run python benchmarks/runners/run_baseline_sweep.py \
  --tasks causal prefix_lm \
  --models all \
  --seq-lens all \
  --baselines pytorch_eager torch_compile flex_attention qimeng_attention vanilla_llm kernmorph \
  --dtype bf16 \
  --output results/baselines_a100.jsonl \
  --table-output results/baselines_a100.md
```

After a sweep, summarize the JSONL into one row per baseline:

```bash
uv run python benchmarks/runners/summarize_baselines.py \
  --input results/baselines_a100.jsonl \
  --markdown-output results/baselines_summary.md \
  --json-output results/baselines_summary.json
```

The summary includes status counts, pass rate, LLM `pass@1/5/10` derived from
candidate attempts, sample-level pass rate, latency, and speedup aggregates.

LLM-backed baselines are file-based and split generation artifacts from testing
artifacts. For each baseline, store prompts under `prompts/`, raw LLM outputs and
metadata under `generation_results/`, and runnable code under `candidates/`.
For example, `vanilla_llm` candidates live under
`baselines/vanilla_llm/candidates/<provider>/<task>/candidate_XX.py`. The runner
only loads `candidates/`; it never calls an LLM. It checks all available samples
up to `--best-of-k` and reports the fastest correct one.

The prompt template lives at `baselines/vanilla_llm/PROMPT.md`; render a task
prompt with:

```bash
uv run python benchmarks/runners/render_vanilla_llm_prompt.py \
  --task prefix_lm \
  --provider gpt5 \
  --sample 0
```

For best-of-k generation, render multiple prompt files at once:

```bash
uv run python benchmarks/runners/render_vanilla_llm_prompt.py \
  --tasks causal prefix_lm \
  --provider gpt5 \
  --samples 10
```

The command writes to
`baselines/vanilla_llm/prompts/<provider>/<task>/prompt_XX.txt` by default.
After saving an LLM response under `generation_results/`, materialize the
runnable candidate without rerunning generation:

```bash
uv run python benchmarks/runners/materialize_llm_candidate.py \
  --baseline vanilla_llm \
  --task prefix_lm \
  --provider gpt5 \
  --sample 0
```

To materialize every saved sample for a task:

```bash
uv run python benchmarks/runners/materialize_llm_candidate.py \
  --baseline vanilla_llm \
  --task prefix_lm \
  --provider gpt5 \
  --all
```

The command reads
`baselines/vanilla_llm/generation_results/<provider>/<task>/sample_XX.{json,txt}`
and writes
`baselines/vanilla_llm/candidates/<provider>/<task>/candidate_XX.py` by default.

`flex_attention`, `expert`, and `kernmorph` use task-local candidate files under
their respective `candidates/` roots when available; otherwise the runner records
`missing` or `unsupported` instead of failing the sweep.
FlexAttention adapters are provided for the softmax-attention variants under
`baselines/flex_attention/candidates/<task>/candidate.py`; ReLU, sigmoid, and
composite normalizer variants are recorded as unsupported for this baseline.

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
uv run python -m kernmorph.cli --task causal
# output /.../baselines/kernmorph/candidates/causal/candidate.py
```

If synthesis has not produced a valid candidate, the command exits nonzero and
does not write a placeholder. Use `--summary-only` to inspect collected
evidence. By default, the full generation record is written under
`baselines/kernmorph/generation_results/<task>/result.json`; use
`--json-output` to override it.

Each task's `inputs.py` exposes `make_kernmorph_inputs(...)` for this export
path, so FX sampling stays inside method inputs rather than consulting
`spec.py`.

See `docs/kernmorph.md` for the formal boundary.
