import torch


TOLERANCES = {
    "fp16": {"atol": 0.03, "rtol": 0.03},
    "bf16": {"atol": 0.05, "rtol": 0.05},
    "fp32": {"atol": 0.0005, "rtol": 0.0005},
}


def _unwrap(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def compare(actual, expected, dtype: str):
    actual = _unwrap(actual)
    expected = _unwrap(expected)
    actual_f = actual.float()
    expected_f = expected.float()
    diff = torch.abs(actual_f - expected_f)
    rel = diff / torch.clamp(torch.abs(expected_f), min=1e-6)
    tolerance = TOLERANCES[dtype]
    finite = bool(torch.isfinite(actual).all().item())
    close = bool(torch.allclose(actual, expected, atol=tolerance["atol"], rtol=tolerance["rtol"]))
    return {
        "passed": finite and close,
        "finite": finite,
        "max_abs_err": float(diff.max().item()),
        "max_rel_err": float(rel.max().item()),
        "atol": float(tolerance["atol"]),
        "rtol": float(tolerance["rtol"]),
    }


def timing(latency_ms: float):
    return {"latency_ms": float(latency_ms)}
