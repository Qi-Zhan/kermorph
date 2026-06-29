SPEC = {
    "id": "rmsnorm_residual_affine",
    "family": "normalization",
    "description": "RMSNorm variant with residual add and affine bias output.",
    "source": {
        "kind": "task_local_triton_source",
        "url": None,
    },
    "operation": {
        "type": "rmsnorm_residual_affine",
        "eps": 1e-5,
        "residual_scale": 1.0,
        "affine": True,
    },
    "shape": {
        "max_rows": "seq_len",
        "max_hidden": 16384,
        "multiple": 16,
    },
}
