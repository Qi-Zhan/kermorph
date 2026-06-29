SPEC = {
    "id": "quant_gemm_per_channel",
    "family": "quantized_gemm",
    "description": "Int8 weight GEMM with per-output-channel scale, zero point, bias, and ReLU.",
    "source": {
        "kind": "task_local_triton_source",
        "url": None,
    },
    "operation": {
        "type": "int8_weight_gemm",
        "scale_granularity": "per_output_channel",
        "zero_point": True,
        "epilogue": ["bias", "relu"],
    },
    "shape": {
        "workload": "llm_ffn_projection_shard",
        "max_m": "seq_len",
        "max_k": 16384,
        "max_n": 16384,
        "multiple": 32,
    },
}
