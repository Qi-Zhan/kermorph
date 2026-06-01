SPEC = {
    "id": "causal_blockwise_mask",
    "description": "Causal attention restricted to tokens in the same block.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "causal_blockwise", "block_size": 128},
    "norm": {"type": "softmax"},
}

