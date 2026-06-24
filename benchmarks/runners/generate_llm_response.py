#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.lib.baselines import baseline_generation_result_root, baseline_prompt_root  # noqa: E402
from benchmarks.lib.config import list_tasks, resolve_items  # noqa: E402
from benchmarks.runners.materialize_llm_candidate import default_candidate_path, materialize_candidate  # noqa: E402
from benchmarks.runners.render_vanilla_llm_prompt import LLM_PROMPT_BASELINES, default_output_path, render_prompt_file  # noqa: E402


DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_MAX_TOKENS = 32768


def load_openai_compatible_config(model: str | None, base_url: str | None, api_key: str | None) -> tuple[str, str, str]:
    """Resolve model/base URL/API key from CLI, environment, then Codex config."""

    codex_config, codex_auth = _load_codex_config(), _load_codex_auth()
    resolved_model = model or os.environ.get("OPENAI_MODEL") or codex_config.get("model")
    resolved_base_url = (
        base_url
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
        or _codex_base_url(codex_config)
    )
    resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY") or codex_auth.get("OPENAI_API_KEY")

    missing = [
        name
        for name, value in (
            ("model", resolved_model),
            ("base_url", resolved_base_url),
            ("api_key", resolved_api_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"missing OpenAI-compatible config fields: {', '.join(missing)}")
    return str(resolved_model), str(resolved_base_url), str(resolved_api_key)


def default_response_path(baseline: str, provider: str, task: str, sample: int) -> Path:
    return baseline_generation_result_root(baseline) / provider / task / f"sample_{sample:02d}.json"


def generate_response_file(
    baseline: str,
    provider: str,
    task: str,
    sample: int,
    prompt_path: Path,
    output_path: Path,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    force: bool = False,
) -> Path:
    if output_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing response: {output_path}")

    prompt = Path(prompt_path).read_text(encoding="utf-8")
    request_payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert Triton GPU kernel engineer. Output only one Python code block.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    response = create_chat_completion(base_url, api_key, request_payload, timeout)
    record = {
        "baseline": baseline,
        "provider": provider,
        "task": task,
        "sample": sample,
        "prompt_path": _display_path(prompt_path),
        "created_at": int(time.time()),
        "request": {
            "model": model,
            "base_url": base_url,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        "response": response,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def create_chat_completion(base_url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    client = OpenAI(
        api_key=api_key,
        base_url=base_url.rstrip("/") + "/",
        timeout=timeout,
        default_headers={"User-Agent": "OpenAI/Python 1.0"},
    )
    try:
        response = client.chat.completions.create(**payload)
    except OpenAIError as exc:
        raise RuntimeError(f"chat completion failed: {exc}") from exc
    return response.model_dump(mode="json")


def _load_codex_config() -> dict[str, Any]:
    path = Path.home() / ".codex" / "config.toml"
    if not path.is_file():
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _load_codex_auth() -> dict[str, Any]:
    path = Path.home() / ".codex" / "auth.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _codex_base_url(config: dict[str, Any]) -> str | None:
    provider = config.get("model_provider")
    providers = config.get("model_providers")
    if not provider or not isinstance(providers, dict):
        return None
    provider_config = providers.get(provider)
    if not isinstance(provider_config, dict):
        return None
    return provider_config.get("base_url")


def _display_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible API to generate LLM baseline responses.")
    parser.add_argument("--baseline", choices=LLM_PROMPT_BASELINES, default="vanilla_llm")
    parser.add_argument("--task", help="Task directory name under benchmarks/tasks")
    parser.add_argument("--tasks", nargs="+", default=None, help="Tasks to generate; use 'all' for every task.")
    parser.add_argument("--provider", default="gpt5")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--samples", type=int, default=None, help="Generate sample indices [0, samples).")
    parser.add_argument("--prompt", type=Path, default=None, help="Prompt path for single-task single-sample mode.")
    parser.add_argument("--prompt-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Response output path for single-task single-sample mode.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--no-render", action="store_true", help="Require prompt files to already exist.")
    parser.add_argument("--materialize", action="store_true", help="Extract generated candidates after saving responses.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output is not None and (args.tasks is not None or args.samples is not None):
        print("error: --output is only valid for single-task single-sample mode", file=sys.stderr)
        return 2
    if args.prompt is not None and (args.tasks is not None or args.samples is not None):
        print("error: --prompt is only valid for single-task single-sample mode", file=sys.stderr)
        return 2

    task_items = args.tasks if args.tasks is not None else ([args.task] if args.task else None)
    if task_items is None:
        print("error: pass --task or --tasks", file=sys.stderr)
        return 2

    try:
        model, base_url, api_key = load_openai_compatible_config(args.model, args.base_url, args.api_key)
        tasks = resolve_items(task_items, list_tasks())
        samples = range(args.samples) if args.samples is not None else range(args.sample, args.sample + 1)
        prompt_root = args.prompt_root or baseline_prompt_root(args.baseline)
        output_root = args.output_root or baseline_generation_result_root(args.baseline)

        for task in tasks:
            for sample in samples:
                prompt_path = args.prompt or default_output_path(prompt_root, task, args.provider, sample)
                if not prompt_path.is_file():
                    if args.no_render:
                        raise FileNotFoundError(f"missing prompt file: {prompt_path}")
                    prompt_path = render_prompt_file(task, args.provider, sample, prompt_root, args.prompt)

                output_path = args.output or Path(output_root) / args.provider / task / f"sample_{sample:02d}.json"
                response_path = generate_response_file(
                    args.baseline,
                    args.provider,
                    task,
                    sample,
                    prompt_path,
                    output_path,
                    model,
                    base_url,
                    api_key,
                    args.temperature,
                    args.max_tokens,
                    args.timeout,
                    force=args.force,
                )
                print(response_path)
                if args.materialize:
                    candidate_path = default_candidate_path(args.baseline, args.provider, task, sample)
                    print(materialize_candidate(response_path, candidate_path, force=args.force))
    except (FileExistsError, FileNotFoundError, RuntimeError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
