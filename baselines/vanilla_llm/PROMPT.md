# Vanilla LLM Prompt Template

Use this prompt to generate candidate files under
`baselines/vanilla_llm/candidates/<provider>/<task>/candidate_XX.py`. Store raw
LLM responses and metadata under
`baselines/vanilla_llm/generation_results/<provider>/<task>/sample_XX.json`.
Generation is intentionally offline: the benchmark runner only loads candidate
files and does not call an LLM API.

```text
# Role
You are an expert Triton GPU kernel engineer.

# Task
You will receive four files from one benchmark task:
1. source.py: an optimized source Triton implementation.
2. source_reference.py: a PyTorch reference for the source semantics.
3. reference.py: a PyTorch reference for the target semantics.
4. inputs.py: task input construction and input metadata.

Rewrite source.py into a target Triton implementation that matches reference.py.

# Requirements
- First infer the semantic difference between source_reference.py and reference.py.
- Preserve the optimized source kernel structure as much as possible.
- Apply only the changes needed to implement the target semantics.
- Do not replace the Triton kernel with a wrapper around reference.py.
- Do not call reference.py, source_reference.py, or a PyTorch target computation
  from the generated kernel.
- Preserve the task input tuple accepted by source.py.
- Expose this public callable:

  def generated_kernel(*task_inputs):
      ...

- The generated file must be executable Python source.
- Output only one Python code block containing the full candidate file.

# Inputs
## source.py
```python
{source_py}
```

## source_reference.py
```python
{source_reference_py}
```

## reference.py
```python
{reference_py}
```

## inputs.py
```python
{inputs_py}
```
```
