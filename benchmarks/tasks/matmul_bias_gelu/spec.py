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
        "workload": "llm_ffn_projection_shard",
        "max_m": "seq_len",
        "max_k": 16384,
        "max_n": 16384,
        "multiple": 32,
    },
}
