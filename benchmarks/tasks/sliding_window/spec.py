SPEC = {
    "id": "sliding_window",
    "description": "Local causal sliding-window attention.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "sliding_window", "window_size": 512},
    "norm": {"type": "softmax"},
}

