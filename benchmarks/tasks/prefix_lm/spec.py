SPEC = {
    "id": "prefix_lm",
    "description": "PrefixLM mask with bidirectional prefix and causal suffix.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "prefix_lm", "prefix_length": "auto_quarter"},
    "norm": {"type": "softmax"},
}

