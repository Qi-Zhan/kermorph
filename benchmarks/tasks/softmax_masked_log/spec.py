SPEC = {
    "id": "softmax_masked_log",
    "family": "softmax",
    "description": "Row-wise masked log-softmax with a scalar score scale.",
    "source": {
        "kind": "official_triton_tutorial",
        "url": "https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html",
    },
    "operation": {
        "type": "row_log_softmax",
        "mask": "boolean",
        "scale": 0.7071067811865476,
        "masked_output": 0.0,
    },
    "shape": {
        "max_rows": 2048,
        "max_cols": 4096,
    },
}
