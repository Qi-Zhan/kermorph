from benchmarks.lib.eager_attention import eager_attention


def eager(q, k, v, params):
    return eager_attention(q, k, v, params)
