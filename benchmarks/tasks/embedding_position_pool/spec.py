SPEC = {
    "id": "embedding_position_pool",
    "family": "embedding",
    "description": "Embedding gather with position embedding and masked mean pooling.",
    "source": {
        "kind": "local_triton_source",
        "url": None,
    },
    "operation": {
        "type": "embedding_gather_pool",
        "position_embedding": True,
        "pooling": "masked_mean",
    },
    "shape": {
        "vocab": 32768,
        "max_batch": 32,
        "max_seq": 2048,
        "max_dim": 512,
        "multiple": 16,
    },
}
