#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.baselines import baseline_candidate_root, baseline_generation_result_root  # noqa: E402


LLM_BASELINES = ("vanilla_llm", "qimeng_attention", "react_llm")


def default_response_path(baseline: str, provider: str, task: str, sample: int) -> Path:
    result_dir = baseline_generation_result_root(baseline) / provider / task
    json_path = result_dir / f"sample_{sample:02d}.json"
    if json_path.exists():
        return json_path
    return result_dir / f"sample_{sample:02d}.txt"


def default_candidate_path(baseline: str, provider: str, task: str, sample: int) -> Path:
    return baseline_candidate_root(baseline) / provider / task / f"candidate_{sample:02d}.py"


def default_response_dir(baseline: str, provider: str, task: str) -> Path:
    return baseline_generation_result_root(baseline) / provider / task


def default_candidate_dir(baseline: str, provider: str, task: str) -> Path:
    return baseline_candidate_root(baseline) / provider / task


def response_samples(response_dir: Path) -> tuple[tuple[int, Path], ...]:
    selected: dict[int, Path] = {}
    for path in sorted(Path(response_dir).glob("sample_*.txt")):
        sample = _sample_index(path)
        if sample is not None:
            selected[sample] = path
    for path in sorted(Path(response_dir).glob("sample_*.json")):
        sample = _sample_index(path)
        if sample is not None:
            selected[sample] = path
    return tuple((sample, selected[sample]) for sample in sorted(selected))


def load_response_text(path: Path) -> str:
    raw = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix != ".json":
        return raw

    payload = json.loads(raw)
    text = _extract_text_from_json(payload)
    if text is None:
        raise ValueError(f"no text-like response field found in {path}")
    return text


def materialize_candidate(response_path: Path, candidate_path: Path, force: bool = False) -> Path:
    candidate = extract_python_candidate(load_response_text(response_path))
    if "def generated_kernel" not in candidate:
        raise ValueError("candidate does not define generated_kernel")

    output = Path(candidate_path)
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing candidate: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(candidate.rstrip() + "\n", encoding="utf-8")
    return output


def materialize_candidate_batch(response_dir: Path, candidate_dir: Path, force: bool = False) -> tuple[Path, ...]:
    samples = response_samples(response_dir)
    if not samples:
        raise FileNotFoundError(f"no sample_*.json or sample_*.txt responses in {response_dir}")

    outputs = []
    for sample, response_path in samples:
        outputs.append(materialize_candidate(response_path, Path(candidate_dir) / f"candidate_{sample:02d}.py", force=force))
    return tuple(outputs)


def extract_python_candidate(text: str) -> str:
    blocks = _fenced_code_blocks(text)
    if blocks:
        generated_kernel_blocks = [block for block in blocks if "def generated_kernel" in block]
        return (generated_kernel_blocks[0] if generated_kernel_blocks else blocks[0]).strip()

    marker = "def generated_kernel"
    if marker not in text:
        raise ValueError("response does not contain a Python code block or generated_kernel definition")
    return text[text.index(marker) :].strip()


def _fenced_code_blocks(text: str) -> list[str]:
    pattern = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    return [match.group(1) for match in pattern.finditer(text)]


def _sample_index(path: Path) -> int | None:
    match = re.fullmatch(r"sample_(\d+)\.(?:json|txt)", Path(path).name)
    if not match:
        return None
    return int(match.group(1))


def _extract_text_from_json(payload: Any) -> str | None:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, list):
        parts = [_extract_text_from_json(item) for item in payload]
        return "\n".join(part for part in parts if part) or None
    if not isinstance(payload, dict):
        return None

    for key in ("candidate", "code", "output_text", "response", "content", "text"):
        value = payload.get(key)
        text = _extract_text_from_json(value)
        if text:
            return text

    choices = payload.get("choices")
    if isinstance(choices, list):
        parts = []
        for choice in choices:
            if isinstance(choice, dict):
                parts.append(_extract_text_from_json(choice.get("message")))
                parts.append(_extract_text_from_json(choice.get("text")))
        text = "\n".join(part for part in parts if part)
        if text:
            return text

    output = payload.get("output")
    if isinstance(output, list):
        parts = []
        for item in output:
            if isinstance(item, dict):
                parts.append(_extract_text_from_json(item.get("content")))
        text = "\n".join(part for part in parts if part)
        if text:
            return text
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract an LLM response into a runnable candidate file.")
    parser.add_argument("--baseline", choices=LLM_BASELINES, required=True)
    parser.add_argument("--provider", default="gpt5")
    parser.add_argument("--task", required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--response", type=Path, default=None, help="Response txt/json path; defaults to generation_results.")
    parser.add_argument("--response-dir", type=Path, default=None, help="Directory containing sample_*.json/txt for --all.")
    parser.add_argument("--output", type=Path, default=None, help="Candidate output path; defaults to candidates.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Candidate directory for --all.")
    parser.add_argument("--all", action="store_true", help="Materialize every sample_*.json/txt response for the task.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.all:
        response_dir = args.response_dir or default_response_dir(args.baseline, args.provider, args.task)
        candidate_dir = args.output_dir or default_candidate_dir(args.baseline, args.provider, args.task)
        try:
            outputs = materialize_candidate_batch(response_dir, candidate_dir, force=args.force)
        except (FileExistsError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for output in outputs:
            print(output)
        return 0

    response_path = args.response or default_response_path(args.baseline, args.provider, args.task, args.sample)
    candidate_path = args.output or default_candidate_path(args.baseline, args.provider, args.task, args.sample)
    if not response_path.is_file():
        print(f"error: missing response file: {response_path}", file=sys.stderr)
        return 2
    try:
        output = materialize_candidate(response_path, candidate_path, force=args.force)
    except (FileExistsError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
