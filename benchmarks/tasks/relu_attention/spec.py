SPEC = {
    "id": "relu_attention",
    "description": "ReLU-normalized attention.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "causal"},
    "norm": {"type": "relu", "eps": 1.0e-6},
}

