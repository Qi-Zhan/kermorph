SPEC = {
    "id": "combo",
    "description": "PrefixLM plus softcap plus sigmoid-normalized attention.",
    "score": {"type": "scaled_dot", "softcap": 50.0},
    "mask": {"type": "prefix_lm", "prefix_length": "auto_quarter"},
    "norm": {"type": "sigmoid", "eps": 1.0e-6},
}

