# KernMorph Boundary

KernMorph is the method layer above the benchmark tasks. Its job is to
transform an optimized source kernel into a target-variant Triton candidate.

## Method Inputs

For a task directory `benchmarks/tasks/<task>/`, KernMorph may read:

```text
source.py      readable optimized source Triton program, P_src
source_reference.py
               readable source-semantics PyTorch program, P_src_ref
reference.py   readable target-semantics PyTorch program, P_tgt_ref
inputs.py      input signature and shape/dtype distribution, X
```

`source.py` is part of the method input, not a baseline stub. Both source and
target references are source-visible. KernMorph should infer the semantic
delta from code, not from black-box output guessing.

The benchmark runner's `make_inputs` functions still accept a `spec` argument
for compatibility with existing task execution. KernMorph treats `inputs.py`
itself as the method input and does not read `spec.py` to sample inputs.

For FX export, `inputs.py` may define a method-local sampler:

```python
def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=8, model=None):
    ...
    return (...task inputs...)
```

The repository tasks define this hook with task-local representative input
configuration. If the hook is absent, KernMorph attempts the legacy
`make_inputs` API with an empty config as a compatibility fallback; KernMorph
still does not import or read `spec.py`.

## Non-Inputs

KernMorph must not use:

```text
spec.py        human/evaluation annotation only
metrics.py     evaluation-only correctness and timing logic
```

`spec.py` can describe the known semantic difference for dataset organization,
but it is not a method input. `metrics.py` belongs only to the benchmark runner.

## Output

KernMorph produces:

```text
P_new          generated Triton candidate
```

The generated candidate must expose a callable matching the task input tuple:

```python
def generated_kernel(*task_inputs):
    ...
```

It is not valid for KernMorph to return a direct wrapper around `reference.py`
as the final solution. The reference source is input evidence for semantic
inference; the output should be a Triton candidate derived from the optimized
source program.

## Current Skeleton

The current implementation records this boundary in the returned pipeline
summary and provides one generation entry point:

```bash
python -m kernmorph.cli --task matmul_bias_gelu --output-dir generated/kernmorph
```

When synthesis is unavailable, the generated candidate remains a placeholder.
For the first supported path, causal attention, KernMorph emits a patched copy
of `source.py` instead of wrapping `reference.py`.

## FX Graph Overlay Diff

The first delta implementation is graph-first and does not use Triton source.
It accepts two exported FX `GraphModule` objects:

```python
from kernmorph.graph_diff import diff_fx_graphs

overlay = diff_fx_graphs(source_graph_module, target_graph_module)
```

The overlay keeps one graph with node and edge membership:

```text
source   present only in source graph
target   present only in target graph
both     present in both graphs
```

The matcher is a labeled-DAG approximation of maximum common subgraph:

```text
1. Build labeled DAGs from FX nodes and data-dependency edges.
2. Match high-confidence anchors from unique labels.
3. Propagate matches with label, edge-role, neighbor, and reachability checks.
4. Build an overlay graph from matched nodes and exact matched edges.
```

It is intentionally general: matching rules use FX op labels, literal args,
edge roles, and DAG reachability, not task names or attention-specific cases.

The task-level entry point wires this into the benchmark layout:

```python
from kernmorph import KernMorph

overlay = KernMorph().infer_delta_for_task("benchmarks/tasks/causal")
```

This reads `source_reference.py`, `reference.py`, and `inputs.py`, exports the
source and target references with `torch.export`, then runs the same overlay
diff.

## Generate Pipeline

`generate` runs the current exchange-diagram pipeline in memory:

```text
source_reference.py  -- infer_graph_delta -->  reference.py
        |                                      |
        | infer_execution_correspondence       | target high-level semantics
        v                                      v
source.py            -- synthesize ----------> generated Triton program
```

The implemented stages are:

```text
infer_graph_delta              FX overlay diff between source_reference.py and reference.py
capture_graph_values           copied FX node values from source_reference.py
capture_source_triton_values   copied Triton runtime assignment values from source.py
infer_execution_correspondence value-based candidate matches between FX and Triton values
synthesize_triton_program      Inductor-guided prototype for causal score masking
```

Large runtime values stay in memory and are not written to disk. The CLI prints
only summaries such as names, shapes, dtypes, counts, and candidate
correspondence pairs.

The current synthesis prototype is Inductor-guided. It compiles the target-only
FX delta region, intercepts Inductor `SchedulerNode` construction, reads the
object-level `LoopBody` FX graph directly, and retargets its scalar expression
into the existing Triton source scope. It does not parse Inductor debug text.
The causal attention path currently lowers the masked-score delta into:

```python
qk = tl.where(start_n + offs_n[None, :] <= offs_m[:, None], qk, -float("inf"))
```

and inserts it after `qk = tl.dot(q, k)` and before the online-softmax `tl.max`
consumer.

## DOT Printing

Overlay graphs can be printed in a Graphviz DOT style:

```python
overlay = KernMorph().infer_delta_for_task("benchmarks/tasks/causal")
overlay.print_dot(name="causal_overlay")
```

or as a string:

```python
dot = overlay.to_dot(name="causal_overlay")
```

Nodes and edges are colored by membership: `both`, `source`, or `target`.
The default detail level is compact and omits tensor metadata so the semantic
delta stays visible. Use `detail="fx"` to include FX-style `num_users`,
`dtype`, `shape`, and `stride`.

The CLI can also write DOT or render SVG:

```bash
uv run python -m kernmorph.cli \
  --task causal \
  --output-dir generated/kernmorph \
  --force \
  --overlay-detail compact \
  --overlay-dot generated/kernmorph/causal/overlay.dot \
  --overlay-svg generated/kernmorph/causal/overlay.svg
```

## Triton Interpreter Execution

KernMorph now keeps a local copy of Triton's numpy-handle interpreter under
`kernmorph/triton/`. This is the execution substrate for `kernel.py` or
`source.py` style Triton programs: tensors are copied to CPU storage, pointer
arguments become numpy-backed `TensorHandle` objects, the grid is interpreted
program by program, and side effects are copied back to the original tensors.

The public entry point is:

```python
from kernmorph.triton import interpret_kernel

interpret_kernel(kernel, grid, *args, **meta_kwargs)
```

`kernel` may be a raw Python function, `@triton.jit` function, or an autotuned
Triton wrapper. KernMorph unwraps it to the original Python function and
temporarily replaces Triton jit/autotune globals in that module with local
interpreted functions, so a kernel can call jit-decorated helper functions.

This layer is only execution infrastructure. KernMorph-specific trace
collection and Triton source rewriting are intentionally not part of this
step.

For value-based analysis, KernMorph can also execute the same kernel while
copying assignment values produced during interpretation:

```python
from kernmorph.triton import interpret_kernel_with_values

capture = interpret_kernel_with_values(kernel, grid, *args, **meta_kwargs)
qk_tiles = capture.by_name("qk")
```

Each captured value is a copy of the runtime value, tagged with the function
name, source line, `program_id`, grid, scalar loop locals such as `start_n`,
shape, and dtype. This is still only runtime evidence; FX correspondence and
patch localization are separate later stages.
