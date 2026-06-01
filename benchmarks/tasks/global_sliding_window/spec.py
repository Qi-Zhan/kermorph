SPEC = {
    "id": "global_sliding_window",
    "description": "Sliding-window attention with globally visible prefix tokens.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "global_sliding_window", "window_size": 512, "global_tokens": "auto_eighth"},
    "norm": {"type": "softmax"},
}

