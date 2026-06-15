from copy import deepcopy

import torch


def _torch_dtype(dtype: str):
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dtype not in mapping:
        raise KeyError(f"unknown dtype {dtype!r}; choices: {sorted(mapping)}")
    return mapping[dtype]


def _round_down(value: int, multiple: int) -> int:
    return max(multiple, (value // multiple) * multiple)


def make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    shape = spec["shape"]
    multiple = int(shape["multiple"])
    hidden = int(model["q_heads"]) * int(model["head_dim"])
    rows = min(int(shape["max_rows"]), int(seq_len))
    hidden = _round_down(min(hidden, int(shape["max_hidden"])), multiple)
    torch_type = _torch_dtype(dtype)

    x = torch.randn((rows, hidden), device=device, dtype=torch_type)
    residual = torch.randn((rows, hidden), device=device, dtype=torch_type) * 0.1
    weight = torch.randn((hidden,), device=device, dtype=torch_type)
    bias = torch.randn((hidden,), device=device, dtype=torch_type) * 0.01

    params = deepcopy(spec)
    params["rows"] = rows
    params["hidden"] = hidden
    params["seq_len"] = seq_len
    params["model"] = model
    return (x, residual, weight, bias, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "operation": {"eps": 1e-5, "residual_scale": 1.0, "affine": True},
    "shape": {"max_rows": 64, "max_hidden": 64, "multiple": 16},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
