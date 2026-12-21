from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kernmorph.fx_values import FxValueCapture
from kernmorph.source_ir import SourceNodeId
from kernmorph.triton.values import ValueCapture


MAX_MATCH_ERROR = 0.05


@dataclass(frozen=True)
class ExecutionMatch:
    """Runtime evidence that an FX node value corresponds to a source AST node."""

    fx_node_id: str
    source_node_id: SourceNodeId
    value_error: float
    match_kind: str
    program_id: tuple[int, int, int] | None
    loop_vars: dict[str, Any]
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionCorrespondence:
    """Collection of runtime evidence linking graph values to source AST nodes."""

    matches: list[ExecutionMatch] = field(default_factory=list)

    def summary(self) -> dict:
        kinds = Counter(match.match_kind for match in self.matches)
        return {
            "status": "available" if self.matches else "empty",
            "matches": len(self.matches),
            "kinds": dict(sorted(kinds.items())),
            "pairs": [
                {
                    "fx_node_id": match.fx_node_id,
                    "source_node_id": match.source_node_id,
                    "kind": match.match_kind,
                    "value_error": float(match.value_error),
                    "program_id": list(match.program_id) if match.program_id is not None else None,
                    "loop_vars": _interesting_loop_vars(match.loop_vars),
                    "debug": dict(match.debug),
                }
                for match in self.matches
            ],
        }


def infer_execution_correspondence(
    fx_values: FxValueCapture,
    triton_values: ValueCapture,
) -> ExecutionCorrespondence:
    """Greedily match FX values to source AST nodes by numeric equality."""
    matches: list[ExecutionMatch] = []
    used_triton_ids: set[int] = set()

    for fx_snapshot in fx_values.snapshots:
        best: tuple[float, int, int, ExecutionMatch] | None = None
        for index, triton_snapshot in enumerate(triton_values.snapshots):
            if index in used_triton_ids:
                continue
            if triton_snapshot.source_node_id is None:
                raise ValueError(
                    f"Triton snapshot {triton_snapshot.name!r} in {triton_snapshot.fn_name!r} "
                    "does not carry source_node_id"
                )
            kind, error = _match_snapshot_pair(fx_snapshot.value, triton_snapshot.value)
            if kind is None or error > MAX_MATCH_ERROR:
                continue
            score = -error
            candidate = (
                score,
                -_rank_shape_distance(fx_snapshot.shape, triton_snapshot.shape),
                -index,
                ExecutionMatch(
                    fx_node_id=fx_snapshot.node_name,
                    source_node_id=triton_snapshot.source_node_id,
                    value_error=float(error),
                    match_kind=kind,
                    program_id=triton_snapshot.program_id,
                    loop_vars=dict(triton_snapshot.loop_vars),
                    debug={
                        "source_name": triton_snapshot.assigned_name or triton_snapshot.name,
                        "source_fn": triton_snapshot.fn_name,
                        "source_line": triton_snapshot.line,
                        "source_expr_id": triton_snapshot.source_expr_id,
                        "shape": list(triton_snapshot.shape),
                        "dtype": triton_snapshot.dtype,
                    },
                ),
            )
            if best is None or candidate > best:
                best = candidate

        if best is not None:
            _, _, negative_index, match = best
            used_triton_ids.add(-negative_index)
            matches.append(match)

    existing = {(m.fx_node_id, m.source_node_id) for m in matches}
    for match in _row_coordinate_matches(fx_values, triton_values):
        if (match.fx_node_id, match.source_node_id) not in existing:
            matches.append(match)
            existing.add((match.fx_node_id, match.source_node_id))
    return ExecutionCorrespondence(matches=matches)


def _match_snapshot_pair(fx_value: Any, triton_value: Any) -> tuple[str | None, float]:
    """Compare whole tensors first, then squeezed tensors, then tile windows."""
    fx_array = _as_array(fx_value)
    triton_array = _as_array(triton_value)
    if fx_array is None or triton_array is None:
        return None, float("inf")

    if fx_array.shape == triton_array.shape:
        return "exact", _max_error(fx_array, triton_array)

    fx_squeezed = np.squeeze(fx_array)
    triton_squeezed = np.squeeze(triton_array)
    if fx_squeezed.shape == triton_squeezed.shape:
        return "squeezed", _max_error(fx_squeezed, triton_squeezed)

    if fx_squeezed.ndim >= triton_squeezed.ndim:
        tile = _find_best_tile(fx_squeezed, triton_squeezed)
        if tile is not None:
            return "tile", tile
    return None, float("inf")


def _find_best_tile(fx_array: np.ndarray, triton_array: np.ndarray) -> float | None:
    if triton_array.size > fx_array.size or triton_array.ndim == 0:
        return None
    if triton_array.ndim > fx_array.ndim:
        return None

    max_error = None
    for start in _enumerate_slice_starts(fx_array.shape, triton_array.shape):
        slices = tuple(slice(offset, offset + size) for offset, size in zip(start, triton_array.shape, strict=True))
        candidate = fx_array[slices]
        error = _max_error(candidate, triton_array)
        if max_error is None or error < max_error:
            max_error = error
    return max_error


def _enumerate_slice_starts(fx_shape: tuple[int, ...], tile_shape: tuple[int, ...]):
    if len(tile_shape) > len(fx_shape):
        return []
    if len(tile_shape) != len(fx_shape):
        return []
    ranges = [range(0, fx_dim - tile_dim + 1) for fx_dim, tile_dim in zip(fx_shape, tile_shape, strict=True)]
    if not ranges:
        return [()]
    if any(not list(rng) for rng in ranges):
        return []
    from itertools import product

    return list(product(*ranges))


def _rank_shape_distance(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> int:
    return abs(len(lhs) - len(rhs)) + sum(abs(a - b) for a, b in zip(lhs[-min(len(lhs), len(rhs)):], rhs[-min(len(lhs), len(rhs)):], strict=False))


def _max_error(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs = lhs.astype(np.float32, copy=False)
    rhs = rhs.astype(np.float32, copy=False)
    return float(np.max(np.abs(lhs - rhs))) if lhs.size else 0.0


def _as_array(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        return value
    if np.isscalar(value):
        return np.array(value)
    return None


def _interesting_loop_vars(loop_vars: dict[str, Any]) -> dict[str, Any]:
    keys = ("start_m", "start_n", "BLOCK_M", "BLOCK_N", "HEAD_DIM", "N_CTX")
    return {key: loop_vars[key] for key in keys if key in loop_vars}


def _row_coordinate_matches(fx_values: FxValueCapture, triton_values: ValueCapture):
    """Match a row-per-program layout, checked across distinct program IDs.

    The grid establishes the leading coordinate; no arbitrary rank reshaping
    or search for a numerically convenient row is allowed. This is runtime
    evidence, not a semantic equivalence proof. Padded tails are not inferred.
    """
    groups = {}
    for snapshot in triton_values.snapshots:
        if snapshot.source_node_id is not None:
            groups.setdefault(snapshot.source_node_id, []).append(snapshot)
    for fx in fx_values.snapshots:
        value = _as_array(fx.value)
        if value is None or value.ndim != 2 or value.shape[0] < 2:
            continue
        rows, width = value.shape
        for node_id, snapshots in groups.items():
            if len({s.program_id for s in snapshots}) < 2:
                continue
            errors = []
            for snapshot in snapshots:
                if snapshot.grid != (rows, 1, 1) or snapshot.program_id is None:
                    break
                row, p1, p2 = snapshot.program_id
                tile = _as_array(snapshot.value)
                if p1 or p2 or not 0 <= row < rows or tile is None:
                    break
                if tile.shape != (width,) and not (width == 1 and tile.shape == ()):
                    break
                expected = value[row] if tile.ndim else value[row, 0]
                if not np.all(np.isfinite(tile)) or not np.all(np.isfinite(expected)):
                    break
                if not np.allclose(tile, expected, rtol=1e-5, atol=1e-6):
                    break
                errors.append(_max_error(tile, expected))
            else:
                snapshot = snapshots[0]
                yield ExecutionMatch(
                    fx_node_id=fx.node_name, source_node_id=node_id,
                    value_error=max(errors), match_kind="row_coordinate",
                    program_id=snapshot.program_id, loop_vars=dict(snapshot.loop_vars),
                    debug={"source_name": snapshot.assigned_name or snapshot.name,
                           "source_fn": snapshot.fn_name, "source_line": snapshot.line,
                           "source_expr_id": snapshot.source_expr_id,
                           "shape": list(snapshot.shape), "dtype": snapshot.dtype,
                           "logical_row": "program_id(0)",
                           "checked_program_ids": sorted({s.program_id for s in snapshots})},
                )
