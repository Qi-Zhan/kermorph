SPEC = {
    "id": "causal",
    "description": "Standard causal FlashAttention semantics.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "causal"},
    "norm": {"type": "softmax"},
}

