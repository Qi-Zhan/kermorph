from baselines.flex_attention.common import flex_attention_candidate


def generated_kernel(q, k, v, params):
    return flex_attention_candidate("global_sliding_window", q, k, v, params)
