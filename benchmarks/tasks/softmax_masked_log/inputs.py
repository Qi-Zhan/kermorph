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


def make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    shape = spec["shape"]
    batch = max(1, 16384 // int(seq_len))
    rows = min(int(shape["max_rows"]), batch * int(model["q_heads"]))
    cols = min(int(shape["max_cols"]), int(seq_len))
    torch_type = _torch_dtype(dtype)

    x = torch.randn((rows, cols), device=device, dtype=torch_type)
    mask = torch.rand((rows, cols), device=device) > 0.15
    mask[:, 0] = True

    params = deepcopy(spec)
    params["rows"] = rows
    params["cols"] = cols
    params["seq_len"] = seq_len
    params["model"] = model
    return (x, mask, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "operation": {"scale": 0.7071067811865476, "masked_output": 0.0},
    "shape": {"max_rows": 64, "max_cols": 64},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
