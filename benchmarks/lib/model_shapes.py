from __future__ import annotations


def round_down(value: int, multiple: int) -> int:
    return max(multiple, (value // multiple) * multiple)


def attention_hidden_size(model: dict) -> int:
    return int(model["q_heads"]) * int(model["head_dim"])


def hidden_size(model: dict) -> int:
    if "hidden_size" in model:
        return int(model["hidden_size"])
    return attention_hidden_size(model)


def intermediate_size(model: dict) -> int:
    if "intermediate_size" in model:
        return int(model["intermediate_size"])
    return hidden_size(model)


def mlp_tensor_parallel_size(model: dict) -> int:
    return max(1, int(model.get("mlp_tensor_parallel_size", 1)))


def intermediate_shard_size(model: dict) -> int:
    return intermediate_size(model) // mlp_tensor_parallel_size(model)


def resolve_max_tokens(shape: dict, seq_len: int, key: str = "max_m") -> int:
    if key not in shape:
        return int(seq_len)
    value = shape[key]
    if value in (None, "seq_len", "sequence"):
        return int(seq_len)
    return min(int(seq_len), int(value))


def llm_ffn_projection_shape(spec: dict, model: dict, seq_len: int) -> tuple[int, int, int]:
    shape = spec["shape"]
    multiple = int(shape["multiple"])
    m = resolve_max_tokens(shape, seq_len, "max_m")
    k = round_down(min(hidden_size(model), int(shape["max_k"])), multiple)
    n = round_down(min(intermediate_shard_size(model), int(shape["max_n"])), multiple)
    return m, k, n


def llm_embedding_pool_shape(spec: dict, model: dict, seq_len: int) -> tuple[int, int, int, int]:
    shape = spec["shape"]
    multiple = int(shape["multiple"])
    batch_tokens = int(shape.get("batch_tokens", 16384))
    batch = min(int(shape["max_batch"]), max(1, batch_tokens // int(seq_len)))
    seq = resolve_max_tokens(shape, seq_len, "max_seq")
    dim = round_down(min(hidden_size(model), int(shape["max_dim"])), multiple)
    vocab = int(model.get("vocab_size", shape["vocab"]))
    return batch, seq, dim, vocab


def llm_rmsnorm_shape(spec: dict, model: dict, seq_len: int) -> tuple[int, int]:
    shape = spec["shape"]
    multiple = int(shape["multiple"])
    rows = resolve_max_tokens(shape, seq_len, "max_rows")
    hidden = round_down(min(hidden_size(model), int(shape["max_hidden"])), multiple)
    return rows, hidden


def llm_moe_projection_shape(spec: dict, model: dict, seq_len: int) -> tuple[int, int, int, int]:
    shape = spec["shape"]
    multiple = int(shape["multiple"])
    tokens = min(int(seq_len), int(shape["max_tokens"]))
    k = round_down(min(hidden_size(model), int(shape["max_k"])), multiple)
    n = round_down(min(intermediate_shard_size(model), int(shape["max_n"])), multiple)
    experts = int(shape["experts"])
    return tokens, k, n, experts
