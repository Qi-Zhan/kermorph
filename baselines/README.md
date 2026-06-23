# Baseline Artifacts

Each external baseline owns its own directory under `baselines/<baseline>/`.
Generation and testing artifacts are intentionally separated:

- `prompts/`: generated prompts for LLM-backed baselines.
- `generation_results/`: raw LLM responses, logs, and metadata.
- `candidates/`: runnable Python candidate files consumed by benchmark runners.

Benchmark runners only load `candidates/`. They never call an LLM or regenerate
candidate code.

Use `benchmarks/runners/materialize_llm_candidate.py` to extract runnable Python
code from a saved LLM response into `candidates/` without rerunning generation.
