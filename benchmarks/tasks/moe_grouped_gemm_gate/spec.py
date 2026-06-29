SPEC = {
    "id": "moe_grouped_gemm_gate",
    "family": "moe",
    "description": "Single-expert MoE dispatch using grouped GEMM-style expert weights and gate scaling.",
    "source": {
        "kind": "official_triton_tutorial",
        "url": "https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html",
    },
    "operation": {
        "type": "moe_grouped_gemm",
        "routing": "top1",
        "gate_scaling": True,
        "bias": True,
    },
    "shape": {
        "experts": 8,
        "max_tokens": 128,
        "max_k": 8192,
        "max_n": 8192,
        "multiple": 32,
    },
}
