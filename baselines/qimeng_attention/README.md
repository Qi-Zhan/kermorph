# Qimeng-Attention Baseline

Store generated artifacts under:

- `prompts/<provider>/<task>/prompt_XX.txt`
- `generation_results/<provider>/<task>/sample_XX.json`
- `candidates/<provider>/<task>/candidate_XX.py`

Benchmark runners load only `candidates`.

Use `benchmarks/runners/materialize_llm_candidate.py` to extract a saved response
into `candidates/`.
