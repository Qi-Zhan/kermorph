from benchmarks.lib.config import load_model_config, load_task_spec
from benchmarks.lib.model_shapes import (
    llm_embedding_pool_shape,
    llm_ffn_projection_shape,
    llm_moe_projection_shape,
    llm_rmsnorm_shape,
)


def test_llm_gemm_shapes_use_practical_mlp_projection_shards():
    spec = load_task_spec("matmul_bias_gelu")

    assert llm_ffn_projection_shape(spec, load_model_config("llama2_7b"), 1024) == (1024, 4096, 11008)
    assert llm_ffn_projection_shape(spec, load_model_config("qwen2_5_72b"), 2048) == (2048, 8192, 7392)
    assert llm_ffn_projection_shape(spec, load_model_config("llama3_1_405b"), 4096) == (4096, 16384, 6656)


def test_quant_gemm_shapes_match_llm_gemm_shapes():
    matmul_spec = load_task_spec("matmul_bias_gelu")
    quant_spec = load_task_spec("quant_gemm_per_channel")
    model = load_model_config("llama3_1_405b")

    assert llm_ffn_projection_shape(quant_spec, model, 4096) == llm_ffn_projection_shape(matmul_spec, model, 4096)


def test_embedding_shapes_use_llm_vocab_sequence_and_hidden_size():
    spec = load_task_spec("embedding_position_pool")
    model = load_model_config("llama3_1_405b")

    assert llm_embedding_pool_shape(spec, model, 4096) == (4, 4096, 16384, 128256)


def test_rmsnorm_shapes_use_sequence_and_hidden_size():
    spec = load_task_spec("rmsnorm_residual_affine")
    model = load_model_config("qwen2_5_72b")

    assert llm_rmsnorm_shape(spec, model, 4096) == (4096, 8192)


def test_moe_shapes_use_hidden_to_intermediate_projection_shard():
    spec = load_task_spec("moe_grouped_gemm_gate")
    model = load_model_config("qwen2_5_72b")

    assert llm_moe_projection_shape(spec, model, 4096) == (128, 8192, 7392, 8)
