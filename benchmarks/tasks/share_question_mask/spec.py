SPEC = {
    "id": "share_question_mask",
    "description": "Question tokens are shared context; answer tokens are causal.",
    "score": {"type": "scaled_dot"},
    "mask": {"type": "share_question", "question_length": "auto_quarter"},
    "norm": {"type": "softmax"},
}

