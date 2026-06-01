SPEC = {
    "id": "quant_gemm_per_channel",
    "family": "quantized_gemm",
    "description": "Int8 weight GEMM with per-output-channel scale, zero point, bias, and ReLU.",
    "source": {
        "kind": "official_triton_tutorial",
        "url": "https://triton-lang.org/main/getting-started/tutorials/10-block-scaled-matmul.html",
    },
    "operation": {
        "type": "int8_weight_gemm",
        "scale_granularity": "per_output_channel",
        "zero_point": True,
        "epilogue": ["bias", "relu"],
    },
    "shape": {
        "max_m": 2048,
        "max_k": 1024,
        "max_n": 1024,
        "multiple": 32,
    },
}
