SPEC = {
    "id": "sigmoid_attention",
    "description": "Sigmoid-normalized attention.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "causal"},
    "norm": {"type": "sigmoid", "eps": 1.0e-6},
}

