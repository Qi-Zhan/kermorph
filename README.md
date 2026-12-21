# KMORPH

Code and measurements for **Differential Program Synthesis for Evolving High-Performance Kernels** (ICSE 2027).

KMORPH adapts an optimized Triton kernel using its source and target PyTorch specifications. It extracts changed computations, binds them to source values and loop coordinates, and validates candidate patches. The Python package and CLI use the name `kernmorph`.

## Inspect the paper results

Run this from the repository root with Python 3.11. It reads the checked-in data and requires only the standard library.

```bash
python3 measurements/summarize.py
```

| Paper result | Where to look |
|---|---|
| RQ1 and RQ2 performance | [Paired latencies and outcomes](measurements/cross-architecture.csv) and [workload definitions](measurements/workloads.json) |
| RQ2 structurally distant adaptations | [Four tasks and protocol](benchmarks/adaptations/protocol.json), [outcomes and binding diagnostics](measurements/adaptations/outcomes.json), [held-out checks](measurements/adaptations/heldout.jsonl) |
| Table III, A100/A800 and RTX 5090 | [RTX 5090 validation records](measurements/rtx5090-checks.csv) and [source hashes](measurements/kernel-sources.json) |
| RQ3 ablations | [Ablation runner](benchmarks/runners/run_rq3.py) |
| RQ4 synthesis time and search effort | [Per-task medians](measurements/synthesis-per-task.csv), [all 54 runs](measurements/synthesis-all-repetitions.csv), [KernelAgent costs](measurements/kernelagent-cost.csv) |

The performance matrix has 88 attention and 63 non-attention configurations. Each of the 151 configurations has six method records, including failures and unsupported combinations. See the [measurement notes](measurements/README.md) for units, aggregation, and missing values.

## Run a benchmark

Use Linux, Python 3.11, an NVIDIA GPU and a CUDA-capable PyTorch installation. The experiments used PyTorch 2.8.0 and Triton 3.4.0. Install [uv](https://docs.astral.sh/uv/) and run:

```bash
uv sync --frozen
uv run python -c 'import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0))'
uv run python benchmarks/runners/run.py \
  --mode benchmark --tasks causal --models llama2_7b --seq-lens 1024 \
  --baselines pytorch_eager kernelagent kernmorph --dtype fp16 \
  --warmup 10 --repeat 50 --baseline-timeout-seconds 600 \
  --output results/smoke.jsonl --table-output results/smoke.md
```

The runner compares each candidate with the task reference before timing. JSONL output is appended, so use a fresh output path for each run. The largest shapes require substantial GPU memory.

## RQ1 and RQ2: compare frozen kernels

[KMORPH](baselines/kernmorph/candidates/) includes 18 generated kernels. The [KernelAgent](baselines/kernelagent/candidates/) baseline uses 17 frozen kernels from the hardware-guided search. It runs locally without API calls. Select it explicitly with `--baselines kernelagent` or include it alongside the other methods.

```bash
uv run python benchmarks/runners/run.py \
  --mode benchmark --tasks all --models all --seq-lens all \
  --baselines pytorch_eager torch_compile flex_attention vanilla_llm kernelagent kernmorph \
  --dtype fp16 --best-of-k 10 --baseline-timeout-seconds 600 \
  --continue-on-error --output results/full.jsonl --table-output results/full.md
uv run python benchmarks/runners/summarize_baselines.py \
  --input results/full.jsonl --markdown-output results/summary.md --json-output results/summary.json
```

This sweep tries the Cartesian product of models and lengths, including attention at Llama3.1-405B/4096, which is outside the published matrix. Use [workloads.json](measurements/workloads.json) to identify the paper configurations and timing counts. The general runner evaluates one input seed per invocation and can reselect LLM Edit candidates. The archived cross-architecture comparison used fixed candidates and independent validation inputs. The runner can return a nonzero exit code after recording failed configurations even with `--continue-on-error`.

The [KernelAgent search](https://github.com/meta-pytorch/KernelAgent) used GPT-5.5 with four workers, up to ten refinement rounds and five optimization rounds. The first passing kernel entered hardware-guided search with two parents and two bottleneck directions each. The native evaluator's dtype conversion prevented a valid quantized-GEMM result, recorded as unsupported by the runner. The frozen Global-SW kernel uses 256 global tokens, while the task requires one eighth of the sequence length. It failed validation in five of eight attention settings for this task. KernelAgent always runs a correctness check before timing.

To synthesize a fresh KMORPH candidate in a separate directory and benchmark it:

```bash
uv run python -m kernmorph.cli --task causal --output-dir results/generated
uv run python benchmarks/runners/run.py \
  --mode benchmark --tasks causal --models llama2_7b --seq-lens 1024 \
  --baselines kernmorph --kernmorph-root results/generated --dtype fp16
```

For the compiler design, see [fragment synthesis](docs/inductor_loopbody_patch_synthesis.md) and [zero-contribution loop domains](docs/zero_contribution_domains.md).

## RQ2: structurally distant adaptations

Run the separate four-task protocol on a CUDA GPU with a new output directory:

```bash
uv run python benchmarks/adaptations/run.py --run-root results/adaptations
```

The runner first checks the residual RMSNorm control. It then runs each adaptation in a fresh process with isolated caches. Each task contains the optimized source, source and target references, input construction, and numerical tolerances. The [protocol](benchmarks/adaptations/protocol.json) specifies shapes, independent seeds, input patterns, and the search budget. Inspect `status.json` and each task's `result.json` in the output directory.

| Adaptation | Observed outcome |
|---|---|
| [LayerNorm to RMSNorm](benchmarks/adaptations/tasks/layernorm_to_rmsnorm/) | Bypassed centering, passed 120 independent checks |
| [GELU to packed SwiGLU](benchmarks/adaptations/tasks/gelu_to_packed_swiglu/) | Reindexed input reads could not be bound |
| [Per-channel to group-wise GEMM](benchmarks/adaptations/tasks/perchannel_to_groupwise_gemm/) | The K-group index could not be bound |
| [Attention to QKNorm attention](benchmarks/adaptations/tasks/attention_qknorm/) | Missing correspondence and intermediate reduction bindings |

The three binding failures produced no executable candidate. Reference/oracle preflight checks are recorded separately from generated-kernel validation. These four adaptations are outside the original 18-task performance, ablation and cost summaries.

## RQ3: ablations

```bash
uv run python benchmarks/runners/run_rq3.py \
  --experiments all --tasks rq3 --ablations rq3 \
  --max-candidates 64 --case-timeout-seconds 600 --continue-on-error \
  --output results/rq3.jsonl --table-output results/rq3.md
```

## License and source attribution

KMORPH is released under the [MIT License](LICENSE). Third-party code remains subject to its original licenses.

See the [benchmark provenance](benchmarks/tasks/PROVENANCE.md) and [adaptation sources](benchmarks/adaptations/upstream/provenance.json). The adapted LayerNorm and GELU code includes local wrappers. The upstream [Triton](benchmarks/adaptations/upstream/triton-LICENSE) and [DeepSpeed](benchmarks/adaptations/upstream/deepspeed-LICENSE) notices accompany these files.
