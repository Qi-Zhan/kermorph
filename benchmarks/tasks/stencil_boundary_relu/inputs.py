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
    batch = min(int(shape["max_batch"]), max(1, 16384 // int(seq_len)))
    n = min(int(shape["max_n"]), int(seq_len))
    torch_type = _torch_dtype(dtype)

    x = torch.randn((batch, n), device=device, dtype=torch_type)
    coeffs = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=torch_type)

    params = deepcopy(spec)
    params["batch"] = batch
    params["n"] = n
    params["seq_len"] = seq_len
    params["model"] = model
    return (x, coeffs, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "operation": {"dilation": 2, "activation": "relu"},
    "shape": {"max_batch": 16, "max_n": 64},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
