SPEC = {
    "id": "stencil_boundary_relu",
    "family": "stencil",
    "description": "One-dimensional three-point stencil with zero boundary, dilation, and ReLU.",
    "source": {
        "kind": "local_triton_source",
        "url": None,
    },
    "operation": {
        "type": "stencil_1d",
        "radius": 1,
        "dilation": 2,
        "boundary": "zero",
        "activation": "relu",
    },
    "shape": {
        "max_batch": 64,
        "max_n": 8192,
    },
}
