SPEC = {
    "id": "relative_position",
    "description": "Relative position score bias.",
    "score": {
        "type": "scaled_dot",
        "relative_position": {"mode": "signed_distance", "slope": -0.01},
    },
    "mask": {"type": "causal"},
    "norm": {"type": "softmax"},
}

