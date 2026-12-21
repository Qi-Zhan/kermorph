# Measurement guide

From the repository root, run `python3 measurements/summarize.py` to compute Table III and the synthesis cost summary from the recorded data. This calculation uses only the Python standard library.

## Performance and correctness

- [Workloads](workloads.json) lists the 88 attention and 63 non-attention configurations, the warm-up and timing counts for each point, and the validation and timing seeds.
- [Paired measurements](cross-architecture.csv) has one row per task, model, sequence length and method. Latencies are in milliseconds. A blank latency is unavailable. The status fields give the outcome on each platform. The Ampere device is recorded per row. The `kmorph` method corresponds to `kernmorph` in the CLI.
- For each baseline, Table III uses the intersection of configurations where both methods succeeded on both platforms. On each platform, take the geometric mean of baseline latency divided by KMORPH latency over that intersection. The CSV column `speedup_5090_over_ampere` instead compares the two devices for a single method.
- [RTX 5090 checks](rtx5090-checks.csv) records three independent inputs for each of the 773 method/configuration pairs that reached numerical validation. This includes the five Global-SW configurations where KernelAgent failed. The [source manifest](kernel-sources.json) maps repository paths to SHA-256 digests. The result digests in the paired measurements identify the original run records, separate from these source digests.

## Structurally distant adaptations

[Outcomes](adaptations/outcomes.json) separates source and reference checks from synthesis and binding outcomes. [LayerNorm to RMSNorm](adaptations/layernorm_to_rmsnorm.py) is the only generated kernel in this group. Its [validation records](adaptations/heldout.jsonl) cover five shapes, two dtypes, three seeds and four input patterns. The other three adaptations stopped before candidate generation.

## Synthesis cost

[All repetitions](synthesis-all-repetitions.csv) records three runs for each of 18 tasks. [Per-task results](synthesis-per-task.csv) reports the run with the median total time for each task. Stage shares divide the sum of each stage's time by the sum of total times across those selected runs. Times are in seconds. Candidate counts include the accepted patch. A failed compilation of one tuning configuration can occur within an accepted candidate.

[KernelAgent usage](kernelagent-cost.csv) covers the 17 searches that produced the frozen kernels. Logical call starts include errors and unclosed requests. Token counts include only reported usage. Reasoning tokens are part of completion tokens. Active wall time excludes the pause in the resumed MoE search.
