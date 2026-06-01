from __future__ import annotations

import importlib.util
import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import triton

from kernmorph.triton import ValueCapture, interpret_kernel_with_values


class SourceRuntimeCaptureError(RuntimeError):
    pass


@dataclass
class SourceRuntimeCaptureResult:
    status: str
    capture: ValueCapture | None = None
    reason: str | None = None

    def summary(self) -> dict:
        if self.capture is None:
            return {"status": self.status, "reason": self.reason}
        names = Counter(snapshot.name for snapshot in self.capture.snapshots)
        functions = Counter(snapshot.fn_name for snapshot in self.capture.snapshots)
        values: dict[tuple[str | None, str, int | None, tuple[int, ...], str], int] = Counter(
            (
                snapshot.fn_name,
                snapshot.name,
                snapshot.line,
                snapshot.shape,
                snapshot.dtype,
            )
            for snapshot in self.capture.snapshots
        )
        return {
            "status": self.status,
            "snapshots": len(self.capture.snapshots),
            "names": dict(sorted(names.items())),
            "functions": {str(key): value for key, value in sorted(functions.items(), key=lambda item: str(item[0]))},
            "values": [
                {
                    "fn": fn_name,
                    "name": name,
                    "line": line,
                    "shape": list(shape),
                    "dtype": dtype,
                    "count": count,
                }
                for (fn_name, name, line, shape, dtype), count in sorted(values.items(), key=lambda item: str(item[0]))
            ],
        }


def capture_source_triton_values_for_task(
    task_dir: Path,
    example_inputs: tuple[Any, ...],
    *,
    block_m: int = 8,
    block_n: int = 8,
) -> SourceRuntimeCaptureResult:
    try:
        capture = _capture_attention_forward(task_dir, example_inputs, block_m=block_m, block_n=block_n)
    except SourceRuntimeCaptureError as exc:
        return SourceRuntimeCaptureResult(status="unavailable", reason=str(exc))
    return SourceRuntimeCaptureResult(status="available", capture=capture)


def _capture_attention_forward(
    task_dir: Path,
    example_inputs: tuple[Any, ...],
    *,
    block_m: int,
    block_n: int,
) -> ValueCapture:
    source_module = _load_source_module(Path(task_dir).resolve() / "source.py")
    kernel = getattr(source_module, "_attn_fwd", None)
    if kernel is None:
        raise SourceRuntimeCaptureError("source.py does not define _attn_fwd; source runtime capture is attention-only")
    if len(example_inputs) < 4:
        raise SourceRuntimeCaptureError("attention source runtime capture expects q, k, v, params inputs")
    q, k, v, _params = example_inputs[:4]
    if not (torch.is_tensor(q) and torch.is_tensor(k) and torch.is_tensor(v)):
        raise SourceRuntimeCaptureError("attention source runtime capture expects tensor q, k, v")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise SourceRuntimeCaptureError("attention source runtime capture expects q, k, v with shape [B, H, N, D]")
    if q.shape != k.shape or q.shape != v.shape:
        raise SourceRuntimeCaptureError("attention source runtime capture currently expects MHA q/k/v with identical shapes")

    q = q.detach().contiguous()
    k = k.detach().contiguous()
    v = v.detach().contiguous()
    if q.dtype != torch.float16:
        q = q.to(torch.float16)
        k = k.to(torch.float16)
        v = v.to(torch.float16)

    batch, heads, seq_len, head_dim = (int(dim) for dim in q.shape)
    if block_m > seq_len or block_n > seq_len:
        raise SourceRuntimeCaptureError(
            f"attention source runtime block sizes must fit seq_len={seq_len}, got BLOCK_M={block_m}, BLOCK_N={block_n}"
        )
    sm_scale = 1.0 / math.sqrt(head_dim)
    output = torch.empty_like(q)
    m_buffer = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=q.device)
    grid = (triton.cdiv(seq_len, block_m), batch * heads, 1)
    return interpret_kernel_with_values(
        kernel,
        grid,
        sm_scale,
        m_buffer,
        batch,
        heads,
        q,
        k,
        v,
        output,
        N_CTX=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FP8_OUTPUT=False,
        warp_specialize=False,
        IS_HOPPER=False,
    )


def _load_source_module(path: Path) -> ModuleType:
    if not path.is_file():
        raise SourceRuntimeCaptureError(f"missing source file: {path}")
    module_name = f"_kernmorph_source_{hashlib.sha1(str(path).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SourceRuntimeCaptureError(f"could not load source module from {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - preserve source import failure.
        raise SourceRuntimeCaptureError(f"failed to import source.py: {exc}") from exc
    return module
