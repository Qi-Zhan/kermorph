SPEC = {
    "id": "softcap",
    "description": "Softcap score transform before softmax.",
    "score": {"type": "scaled_dot", "softcap": 50.0},
    "mask": {"type": "causal"},
    "norm": {"type": "softmax"},
}

