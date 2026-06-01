SPEC = {
    "id": "matmul_bias_gelu",
    "family": "matmul",
    "description": "Tiled GEMM variant with output scale, bias, and GELU activation.",
    "source": {
        "kind": "official_triton_tutorial",
        "url": "https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html",
    },
    "operation": {
        "type": "gemm",
        "epilogue": ["scale", "bias", "gelu"],
        "scale": 0.125,
    },
    "shape": {
        "max_m": 2048,
        "max_k": 1024,
        "max_n": 1024,
        "multiple": 32,
    },
}
