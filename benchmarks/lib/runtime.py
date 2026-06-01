from __future__ import annotations

def pick_device(requested: str, allow_cpu: bool) -> str:
    import torch

    if requested != "auto":
        if requested == "cpu" and not allow_cpu:
            raise RuntimeError("CPU execution requires --allow-cpu")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if allow_cpu:
        return "cpu"
    raise RuntimeError("CUDA is not available; pass --allow-cpu to run on CPU")


def unwrap_output(output):
    if isinstance(output, tuple):
        return output[0]
    return output
