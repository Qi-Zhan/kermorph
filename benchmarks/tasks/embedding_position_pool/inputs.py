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
    batch = min(int(shape["max_batch"]), max(1, 16384 // int(seq_len)))
    seq = min(int(shape["max_seq"]), int(seq_len))
    dim = _round_down(min(hidden, int(shape["max_dim"])), multiple)
    vocab = int(shape["vocab"])
    torch_type = _torch_dtype(dtype)

    table = torch.randn((vocab, dim), device=device, dtype=torch_type)
    token_ids = torch.randint(0, vocab, (batch, seq), device=device, dtype=torch.int64)
    position = torch.randn((seq, dim), device=device, dtype=torch_type) * 0.02
    pool_mask = torch.rand((batch, seq), device=device) > 0.1
    pool_mask[:, 0] = True

    params = deepcopy(spec)
    params["batch"] = batch
    params["seq"] = seq
    params["dim"] = dim
    params["seq_len"] = seq_len
    params["model"] = model
    return (table, token_ids, position, pool_mask, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "operation": {"position_embedding": True, "pooling": "masked_mean"},
    "shape": {"vocab": 256, "max_batch": 16, "max_seq": 64, "max_dim": 64, "multiple": 16},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
