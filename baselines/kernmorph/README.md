# KernMorph Candidate Artifacts

`kernmorph.cli` writes runnable candidates under:

- `candidates/<task>/candidate.py`

The full generation record is written under:

- `generation_results/<task>/result.json`

Benchmark runners load only `candidates`.
