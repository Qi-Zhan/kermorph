# Vanilla LLM Baseline

Store generated artifacts under:

- `prompts/<provider>/<task>/prompt_XX.txt`
- `generation_results/<provider>/<task>/sample_XX.json`
- `candidates/<provider>/<task>/candidate_XX.py`

Benchmark runners load only `candidates`.

Use `benchmarks/runners/render_vanilla_llm_prompt.py` to write prompts and
`benchmarks/runners/materialize_llm_candidate.py` to extract a saved response
into `candidates/`.
