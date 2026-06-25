# KernMorph Artifact

This repository contains the KernMorph prototype and the benchmark harness used
to evaluate generated Triton kernels against PyTorch, torch.compile,
FlexAttention, and Vanilla LLM baselines.

## Layout

```text
benchmarks/tasks/              task-local source.py, references, inputs, metrics
benchmarks/configs/            paper model and shape sweeps
benchmarks/runners/            benchmark and summary CLIs
baselines/kernmorph/candidates generated KernMorph kernels
baselines/vanilla_llm/         stored LLM candidates and prompts
kernmorph/                     KernMorph implementation
```

Task source provenance is recorded in `benchmarks/tasks/PROVENANCE.md`.

## Environment

The artifact uses `uv`. The locked environment expects Python 3.11, PyTorch
2.8.0, and Triton 3.4.0.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen
uv run python - <<'PY'
import torch, triton
print(torch.__version__, triton.__version__, torch.cuda.is_available())
PY
```

## Generate KernMorph Candidates

Generate one task:

```bash
uv run python -m kernmorph.cli --task causal
```

Generate all tasks:

```bash
for task in $(uv run python - <<'PY'
from benchmarks.lib.config import list_tasks
print(" ".join(list_tasks()))
PY
); do
  uv run python -m kernmorph.cli --task "$task" || true
done
```

Successful generation prints `output <candidate-path>`. Failed or unsupported
tasks do not write placeholders; the benchmark records them as `missing`.

## Run Evaluation

The main experiment uses fp16 and sequence lengths `1024, 2048, 4096` from
`benchmarks/configs/paper_shapes.yaml`.

Single smoke test:

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks causal \
  --models llama2_7b \
  --seq-lens 1024 \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --dtype fp16 \
  --best-of-k 10 \
  --baseline-timeout-seconds 900 \
  --continue-on-error \
  --output results/smoke.jsonl
```

Full sweep:

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks all \
  --models all \
  --seq-lens all \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --dtype fp16 \
  --best-of-k 10 \
  --baseline-timeout-seconds 900 \
  --continue-on-error \
  --output results/full.jsonl \
  --table-output results/full.md
```

`--baseline-timeout-seconds` runs each baseline/configuration in a subprocess.
Timeouts are written as JSON records with `failure_kind="timeout"` instead of
leaving missing rows.

## Summarize Results

```bash
uv run python benchmarks/runners/summarize_baselines.py \
  --input results/full.jsonl \
  --markdown-output results/summary.md \
  --json-output results/summary.json
```

Each JSONL record contains raw `latency_ms` for successful rows. Failed rows
contain `status`, `failure_kind`, and `reason`. The runner intentionally does
not compute speedups or FLOP rates; downstream analysis should derive any
normalized metric from latency.

Common `failure_kind` values:

```text
none         successful run
unsupported baseline does not apply to this task
missing     candidate file is absent
oom         CUDA out of memory
timeout     baseline exceeded the configured timeout
runtime     compiler/runtime failure
numerical   correctness failure
```

## Notes

- Vanilla LLM is file-based during evaluation. The runner loads stored
  candidates under `baselines/vanilla_llm/candidates/<provider>/<task>/` and
  selects the fastest correct sample up to `--best-of-k`.
- FlexAttention is only defined for supported softmax-attention variants.
- The benchmark compares correctness against each task's `reference.py`.
- Generated candidates are ordinary Python files exposing
  `generated_kernel(*task_inputs)`.
