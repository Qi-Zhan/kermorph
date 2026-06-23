#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.baselines import baseline_prompt_root  # noqa: E402
from benchmarks.lib.config import TASK_ROOT, list_tasks, resolve_items  # noqa: E402


LLM_PROMPT_BASELINES = ("vanilla_llm", "qimeng_attention", "react_llm")


METHOD_INPUT_FILES = ("source.py", "source_reference.py", "reference.py", "inputs.py")

PROMPT_TEMPLATE = """# Role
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
"""


def render_prompt(task_dir: Path) -> str:
    task_dir = Path(task_dir).resolve()
    contents: dict[str, str] = {}
    for filename in METHOD_INPUT_FILES:
        path = task_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing Vanilla LLM prompt input: {path}")
        contents[filename] = path.read_text(encoding="utf-8")
    return PROMPT_TEMPLATE.format(
        source_py=contents["source.py"].rstrip(),
        source_reference_py=contents["source_reference.py"].rstrip(),
        reference_py=contents["reference.py"].rstrip(),
        inputs_py=contents["inputs.py"].rstrip(),
    )


def default_output_path(prompt_root: Path, task: str, provider: str, sample: int) -> Path:
    return Path(prompt_root) / provider / task / f"prompt_{sample:02d}.txt"


def render_prompt_file(task: str, provider: str, sample: int, prompt_root: Path, output: Path | None = None) -> Path:
    task_dir = TASK_ROOT / task
    if not task_dir.is_dir():
        raise FileNotFoundError(f"unknown task directory: {task_dir}")

    output_path = output or default_output_path(prompt_root, task, provider, sample)
    prompt = render_prompt(task_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(prompt, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a Vanilla LLM prompt for one benchmark task.")
    parser.add_argument("--baseline", choices=LLM_PROMPT_BASELINES, default="vanilla_llm")
    parser.add_argument("--task", help="Task directory name under benchmarks/tasks")
    parser.add_argument("--tasks", nargs="+", default=None, help="Tasks to render; use 'all' for every task.")
    parser.add_argument("--provider", default="gpt5", help="Provider folder name under the baseline prompt root")
    parser.add_argument("--sample", type=int, default=0, help="Prompt sample index used in the output filename")
    parser.add_argument("--samples", type=int, default=None, help="Render sample indices [0, samples).")
    parser.add_argument("--prompt-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Output prompt path for single-task single-sample mode.")
    args = parser.parse_args()

    if args.output is not None and (args.tasks is not None or args.samples is not None):
        print("error: --output is only valid for single-task single-sample rendering", file=sys.stderr)
        return 2

    prompt_root = args.prompt_root or baseline_prompt_root(args.baseline)
    task_items = args.tasks if args.tasks is not None else ([args.task] if args.task else None)
    if task_items is None:
        print("error: pass --task or --tasks", file=sys.stderr)
        return 2
    samples = range(args.samples) if args.samples is not None else range(args.sample, args.sample + 1)

    try:
        tasks = resolve_items(task_items, list_tasks())
        outputs = [
            render_prompt_file(task, args.provider, sample, prompt_root, args.output if len(tasks) == 1 else None)
            for task in tasks
            for sample in samples
        ]
    except (FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
