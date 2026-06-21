SPEC = {
    "id": "baseline",
    "description": "Dense bidirectional scaled dot-product attention.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "none"},
    "norm": {"type": "softmax"},
    "benchmark": {"speedup": False},
}
