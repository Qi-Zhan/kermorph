SPEC = {
    "id": "layernorm_rmsnorm",
    "family": "normalization",
    "description": "RMSNorm variant with residual add and affine output.",
    "source": {
        "kind": "official_triton_tutorial",
        "url": "https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html",
    },
    "operation": {
        "type": "rmsnorm",
        "eps": 1e-5,
        "residual_scale": 1.0,
        "affine": True,
    },
    "shape": {
        "max_rows": 4096,
        "max_hidden": 2048,
        "multiple": 16,
    },
}
