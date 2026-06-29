from copy import deepcopy

import torch

from benchmarks.lib.model_shapes import llm_moe_projection_shape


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

    tokens, k, n, experts = llm_moe_projection_shape(spec, model, seq_len)
    torch_type = _torch_dtype(dtype)

    x = torch.randn((tokens, k), device=device, dtype=torch_type)
    expert_weight = torch.randn((experts, k, n), device=device, dtype=torch_type)
    expert_bias = torch.randn((experts, n), device=device, dtype=torch_type) * 0.05
    tokens_per_expert = (tokens + experts - 1) // experts
    expert_ids = torch.arange(tokens, device=device, dtype=torch.int64) // tokens_per_expert
    expert_ids = torch.clamp(expert_ids, max=experts - 1)
    gate = torch.sigmoid(torch.randn((tokens,), device=device, dtype=torch.float32))

    params = deepcopy(spec)
    params["tokens"] = tokens
    params["k"] = k
    params["n"] = n
    params["seq_len"] = seq_len
    params["model"] = model
    return (x, expert_weight, expert_bias, expert_ids, gate, params)


_DEFAULT_KERNMORPH_MODEL = {"q_heads": 2, "kv_heads": 2, "head_dim": 16, "attention": "MHA"}
_KERNMORPH_INPUT_CONFIG = {
    "operation": {"gate_scaling": True, "bias": True},
    "shape": {"experts": 4, "max_tokens": 64, "max_k": 64, "max_n": 64, "multiple": 16},
}


def _kernmorph_model(model):
    return dict(_DEFAULT_KERNMORPH_MODEL) if model is None else model


def make_kernmorph_inputs(device="cpu", dtype="fp32", seed=17, seq_len=16, model=None):
    return make_inputs(_KERNMORPH_INPUT_CONFIG, _kernmorph_model(model), seq_len, dtype, device, seed)
