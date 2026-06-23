from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from benchmarks.lib.config import REPO_ROOT


BASELINE_ROOT = REPO_ROOT / "baselines"


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata for one evaluation baseline."""

    id: str
    display_name: str
    kind: str
    description: str


BUILTIN_BASELINES: dict[str, BaselineSpec] = {
    "pytorch_eager": BaselineSpec(
        id="pytorch_eager",
        display_name="PyTorch",
        kind="framework",
        description="Target PyTorch eager reference.",
    ),
    "torch_compile": BaselineSpec(
        id="torch_compile",
        display_name="torch.compile",
        kind="compiler",
        description="torch.compile applied to the target PyTorch reference.",
    ),
    "vanilla_llm": BaselineSpec(
        id="vanilla_llm",
        display_name="Vanilla LLM",
        kind="llm",
        description="LLM-written source-kernel rewrite candidates stored as external files.",
    ),
    "flex_attention": BaselineSpec(
        id="flex_attention",
        display_name="FlexAttention",
        kind="compiler",
        description="PyTorch FlexAttention baseline for attention variants.",
    ),
    "qimeng_attention": BaselineSpec(
        id="qimeng_attention",
        display_name="Qimeng-Attention",
        kind="llm",
        description="LLM-generated attention kernels stored as external candidate files.",
    ),
    "expert": BaselineSpec(
        id="expert",
        display_name="Expert Triton",
        kind="expert",
        description="Hand-written or library target implementation stored as an external candidate.",
    ),
    "react_llm": BaselineSpec(
        id="react_llm",
        display_name="GPT-5 + ReAct",
        kind="llm",
        description="Iterative LLM-generated rewrite candidates stored as external files.",
    ),
    "kernmorph": BaselineSpec(
        id="kernmorph",
        display_name="KernMorph",
        kind="method",
        description="KernMorph generated candidate under baselines/kernmorph/candidates/<task>/candidate.py.",
    ),
}


FLEX_ATTENTION_CANDIDATE_TASKS = {
    "causal",
    "prefix_lm",
    "causal_blockwise_mask",
    "share_question_mask",
    "sliding_window",
    "global_sliding_window",
    "softcap",
    "relative_position",
}

FLEX_ATTENTION_UNSUPPORTED_TASKS = {
    "relu_attention": "FlexAttention does not model this non-softmax attention normalization in this baseline.",
    "sigmoid_attention": "FlexAttention does not model this non-softmax attention normalization in this baseline.",
    "combo": "FlexAttention support for this composite variant is not defined.",
}

QIMENG_ATTENTION_TASKS = FLEX_ATTENTION_CANDIDATE_TASKS | set(FLEX_ATTENTION_UNSUPPORTED_TASKS)


def list_baselines() -> list[str]:
    return sorted(BUILTIN_BASELINES)


def load_baseline_spec(baseline_id: str) -> BaselineSpec:
    try:
        return BUILTIN_BASELINES[baseline_id]
    except KeyError as exc:
        raise KeyError(f"unknown baseline {baseline_id!r}; choices: {list_baselines()}") from exc


def resolve_baselines(items: list[str] | None) -> list[BaselineSpec]:
    if not items or items == ["all"]:
        return [load_baseline_spec(name) for name in list_baselines()]
    return [load_baseline_spec(name) for name in items]


def candidate_callable_path(path: Path, function_name: str = "generated_kernel") -> str:
    path = Path(path)
    try:
        module = ".".join(path.with_suffix("").resolve().relative_to(REPO_ROOT).parts)
        return f"{module}:{function_name}"
    except ValueError:
        return f"{path}:{function_name}"


def candidate_display_path(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def task_candidate_path(root: Path, task: str, filename: str = "candidate.py") -> Path:
    return Path(root) / task / filename


def baseline_artifact_root(baseline_id: str) -> Path:
    return BASELINE_ROOT / baseline_id


def baseline_candidate_root(baseline_id: str) -> Path:
    return baseline_artifact_root(baseline_id) / "candidates"


def baseline_prompt_root(baseline_id: str) -> Path:
    return baseline_artifact_root(baseline_id) / "prompts"


def baseline_generation_result_root(baseline_id: str) -> Path:
    return baseline_artifact_root(baseline_id) / "generation_results"


def sampled_candidate_paths(
    root: Path,
    provider: str,
    task: str,
    limit: int | None = None,
) -> tuple[Path, ...]:
    task_dir = Path(root) / provider / task
    if not task_dir.is_dir():
        return ()
    candidates = []
    single = task_dir / "candidate.py"
    if single.is_file():
        candidates.append(single)
    candidates.extend(sorted(task_dir.glob("candidate_*.py")))

    seen: set[Path] = set()
    unique = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(candidate)
    if limit is not None and limit > 0:
        unique = unique[:limit]
    return tuple(unique)


def flex_attention_support(task: str) -> tuple[bool, str | None]:
    if task in FLEX_ATTENTION_UNSUPPORTED_TASKS:
        return False, FLEX_ATTENTION_UNSUPPORTED_TASKS[task]
    if task not in FLEX_ATTENTION_CANDIDATE_TASKS:
        return False, "FlexAttention baseline is only defined for attention variants."
    return True, None


def qimeng_attention_support(task: str) -> tuple[bool, str | None]:
    if task in QIMENG_ATTENTION_TASKS:
        return True, None
    return False, "Qimeng-Attention baseline is only defined for attention variants."
