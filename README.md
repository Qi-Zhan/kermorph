# KernMorph Artifact

KernMorph synthesizes Triton kernel variants from high-level semantic edits and
evaluates them against PyTorch, torch.compile, FlexAttention, and LLM Edit.

## Environment

Use a Linux machine with an NVIDIA GPU and CUDA-capable PyTorch.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen
uv run python - <<'PY'
import torch, triton
print("torch", torch.__version__)
print("triton", triton.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
```

## Quick Check

Run one small correctness-and-timing smoke test.

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks causal \
  --models llama2_7b \
  --seq-lens 1024 \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --dtype fp16 \
  --best-of-k 10 \
  --baseline-timeout-seconds 60 \
  --continue-on-error \
  --output results/smoke.jsonl \
  --table-output results/smoke.md
```

## Reproduce RQ1 and RQ2

Run the full attention and non-attention performance sweep.

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark \
  --tasks all \
  --models all \
  --seq-lens all \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernmorph \
  --dtype fp16 \
  --best-of-k 10 \
  --baseline-timeout-seconds 60 \
  --benchmark-speed-only \
  --continue-on-error \
  --output results/full.jsonl \
  --table-output results/full.md
```

Summarize the JSONL output.

```bash
uv run python benchmarks/runners/summarize_baselines.py \
  --input results/full.jsonl \
  --markdown-output results/summary.md \
  --json-output results/summary.json
```

## Reproduce RQ3

Run the synthesis ablation and patch-quality experiments.

```bash
uv run python benchmarks/runners/run_rq3.py \
  --experiments all \
  --tasks rq3 \
  --ablations rq3 \
  --max-candidates 64 \
  --case-timeout-seconds 60 \
  --continue-on-error \
  --output results/rq3.jsonl \
  --table-output results/rq3.md
```

## Regenerate KernMorph Candidates

The repository already contains generated candidates under
`baselines/kernmorph/candidates/`. To regenerate them:

```bash
for task in $(uv run python - <<'PY'
from benchmarks.lib.config import list_tasks
print(" ".join(list_tasks()))
PY
); do
  uv run python -m kernmorph.cli --task "$task" --force || true
done
```

## Outputs

Benchmark records are written as JSONL. Successful rows have
`status="ok"` and `latency_ms`; failures record `failure_kind` such as
`unsupported`, `missing`, `oom`, `timeout`, `runtime`, or `numerical`.
