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
uv run python benchmarks/runners/run.py --help
```

The pinned benchmark toolchain is recorded in `pyproject.toml` and `uv.lock`.
The current artifact expects Python 3.11, PyTorch 2.8.0, and Triton 3.4.0. On a
fresh GPU server:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen
uv run python - <<'PY'
import torch, triton
print(torch.__version__, triton.__version__, torch.cuda.is_available())
PY
```

## Correctness

Correctness compares a generated implementation against the task-local
reference. Inputs and correctness metrics are both task-local:

```text
generated/new Triton callable
vs.
benchmarks/tasks/<task>/reference.py
```

Use `run.py --mode correctness` to check one or more baselines across the
paper-style task/model/shape grid:

```bash
uv run python benchmarks/runners/run.py \
  --mode correctness \
  --tasks prefix_lm \
  --models llama2_7b \
  --seq-lens 1024 \
  --dtype bf16 \
  --baselines kernmorph
```

## Benchmarking

Benchmarking uses the same runner with `--mode benchmark`. The canonical paper
comparison is just a baseline list:

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks causal \
  --models llama2_7b \
  --seq-lens 1024 \
  --dtype bf16 \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --best-of-k 10 \
  --output results/performance.jsonl
```

The same command sweeps all tasks, models, and sequence lengths:

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks all \
  --models all \
  --seq-lens all \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --dtype bf16 \
  --best-of-k 10 \
  --continue-on-error \
  --output results/baselines_a100.jsonl \
  --table-output results/baselines_a100.md
```

Benchmark records are JSONL. Successful rows contain `latency_ms`; failed rows
contain `status`, `failure_kind`, and `reason`. The runner does not compute
speedups or FLOP rates. Downstream plotting should derive any normalized metric
from `latency_ms`.

## Baselines

The runner has one row per baseline/configuration. Built-in baselines include
`pytorch_eager`, `torch_compile`, `flex_attention`, `vanilla_llm`,
`react_llm`, and `kernmorph`. `qimeng_attention` is still registered for older
attention-only experiments, but it is not part of the current full benchmark
command above.

After a sweep, summarize the JSONL into one row per baseline:

```bash
uv run python benchmarks/runners/summarize_baselines.py \
  --input results/baselines_a100.jsonl \
  --markdown-output results/baselines_summary.md \
  --json-output results/baselines_summary.json
```

The summary includes status counts, pass rate, LLM `pass@1/5/10` derived from
candidate attempts, sample-level pass rate, and median latency. It does not
compute speedup aggregates.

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
Generate raw LLM responses with an OpenAI-compatible endpoint:

```bash
uv run python benchmarks/runners/generate_llm_response.py \
  --baseline vanilla_llm \
  --task prefix_lm \
  --provider gpt5 \
  --sample 0 \
  --materialize
```

Generate best-of-10 samples for every task by looping over sample ids:

```bash
for task in $(uv run python - <<'PY'
from benchmarks.lib.config import list_tasks
print(" ".join(list_tasks()))
PY
); do
  for sample in $(seq 0 9); do
    uv run python benchmarks/runners/generate_llm_response.py \
      --baseline vanilla_llm \
      --task "$task" \
      --provider gpt5 \
      --sample "$sample" \
      --temperature 0.7 \
      --max-tokens 32768 \
      --timeout 600 \
      --materialize \
      --force
  done
done
```

By default the generator reads `OPENAI_MODEL`, `OPENAI_BASE_URL`, and
`OPENAI_API_KEY`; when those are absent, it falls back to the local Codex
`~/.codex/config.toml` and `~/.codex/auth.json` OpenAI-compatible settings. It
saves the raw response under `generation_results/` and, with `--materialize`,
writes the runnable candidate under `candidates/`.

After manually saving an LLM response under `generation_results/`, materialize
the runnable candidate without rerunning generation:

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

`flex_attention` and `kernmorph` use task-local candidate files under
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

The matmul, softmax, and grouped GEMM sources come from Triton official
tutorials. Quantized GEMM, RMSNorm, embedding, and stencil use task-local Triton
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

Generate all KernMorph candidates:

```bash
for task in $(uv run python - <<'PY'
from benchmarks.lib.config import list_tasks
print(" ".join(list_tasks()))
PY
); do
  uv run python -m kernmorph.cli --task "$task"
done
```

The command prints `output <candidate-path>` on success. Unsupported or failed
tasks should fail explicitly; the benchmark runner records missing candidates as
`status=missing`.
