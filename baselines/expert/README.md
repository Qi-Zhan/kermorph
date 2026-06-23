# Expert Triton Baseline

Store hand-written or library-backed runnable candidates under:

- `candidates/<task>/candidate.py`

Optional provenance, logs, or generation notes can live under:

- `generation_results/<task>/result.json`

Benchmark runners load only `candidates`.
