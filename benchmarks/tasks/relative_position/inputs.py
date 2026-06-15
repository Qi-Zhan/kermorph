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


def _resolve_auto(value, seq_len: int):
    if value == "auto_quarter":
        return max(1, seq_len // 4)
    if value == "auto_half":
        return max(1, seq_len // 2)
    if value == "auto_eighth":
        return max(1, seq_len // 8)
    return value


def _walk_auto(value, seq_len: int):
    if isinstance(value, dict):
        return {key: _walk_auto(item, seq_len) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk_auto(item, seq_len) for item in value]
    return _resolve_auto(value, seq_len)


def make_inputs(spec, model, seq_len: int, dtype: str, device: str, seed: int):
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    configured_batch = spec.get("batch")
    if configured_batch is None:
        total_tokens = 16384
        if total_tokens % seq_len != 0:
            raise ValueError(f"seq_len={seq_len} does not divide total tokens {total_tokens}")
        batch = total_tokens // seq_len
    else:
        batch = int(configured_batch)
    q_heads = int(model["q_heads"])
    kv_heads = int(model["kv_heads"])
    head_dim = int(model["head_dim"])
    torch_type = _torch_dtype(dtype)

    q = torch.randn((batch, q_heads, seq_len, head_dim), device=device, dtype=torch_type)
    k = torch.randn((batch, kv_heads, seq_len, head_dim), device=device, dtype=torch_type)
    v = torch.randn((batch, kv_heads, seq_len, head_dim), device=device, dtype=torch_type)
    params = _walk_auto(deepcopy(spec), seq_len)
    params["batch"] = batch
    params["seq_len"] = seq_len
    params["model"] = model
    return (q, k, v, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "batch": 1,
    "score": {"relative_position": {"mode": "signed_distance", "slope": -0.01}},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
