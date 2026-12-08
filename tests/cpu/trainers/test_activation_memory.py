"""The activation-bytes estimate: its terms, its exact arithmetic on the judged row's config, and its device guard.

These are fatal-style on purpose: the estimate sizes a memory decision, so a silently changed term is a silently
changed checkpointing placement on every batch.
"""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.activation_memory import (
    activation_bytes_per_token,
    activation_elements_per_token,
    attention_width,
    dtype_bytes,
    estimated_activation_bytes,
    free_device_bytes,
    kv_width,
)

# Qwen/Qwen3-4B-Instruct-2507, the judged offline-GRPO row's model: head_dim 128 x 32 heads is wider than hidden_size.
QWEN3_4B = SimpleNamespace(
    hidden_size=2560,
    intermediate_size=9728,
    num_hidden_layers=36,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
)


def test_the_per_token_terms_are_the_documented_ones():
    """6 hidden widths, 2 attention widths, 2 key/value widths, 3 intermediate widths."""
    assert attention_width(QWEN3_4B) == 32 * 128
    assert kv_width(QWEN3_4B) == 8 * 128
    assert activation_elements_per_token(QWEN3_4B) == 6 * 2560 + 2 * 4096 + 2 * 1024 + 3 * 9728
    assert activation_elements_per_token(QWEN3_4B) == 54784


def test_head_dim_and_kv_width_fall_back_when_the_config_omits_them():
    config = SimpleNamespace(hidden_size=2560, num_attention_heads=32, num_key_value_heads=8)
    assert attention_width(config) == 2560
    assert kv_width(config) == 640


def test_a_moe_layer_prices_every_routed_expert():
    dense = SimpleNamespace(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2)
    moe = SimpleNamespace(**{**dense.__dict__, "num_experts_per_tok": 4})
    assert kv_width(dense) == 32
    assert activation_elements_per_token(dense) == 6 * 64 + 2 * 64 + 2 * 32 + 3 * 128
    assert activation_elements_per_token(moe) == 6 * 64 + 2 * 64 + 2 * 32 + 3 * 128 * 4


def test_the_bytes_are_exact_for_qwen3_4b_in_bf16_and_fp32():
    assert activation_bytes_per_token(QWEN3_4B, torch.bfloat16) == 3_944_448
    assert activation_bytes_per_token(QWEN3_4B, torch.float32) == 7_888_896
    # 8.8k real tokens at the 6144x8 point, ~3.9k at the 6144x1 point.
    assert estimated_activation_bytes(QWEN3_4B, 8800, torch.bfloat16) == 34_711_142_400
    assert estimated_activation_bytes(QWEN3_4B, 3900, torch.bfloat16) == 15_383_347_200


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [(torch.bfloat16, 2), (torch.float16, 2), (torch.float32, 4), (torch.float64, 8), (None, 4)],
)
def test_dtype_bytes(dtype, expected):
    assert dtype_bytes(dtype) == expected


def test_a_non_float_dtype_prices_as_fp32():
    assert dtype_bytes(torch.int64) == 4


def test_zero_tokens_estimate_nothing():
    assert estimated_activation_bytes(QWEN3_4B, 0, torch.bfloat16) == 0


def test_a_cpu_device_has_no_free_memory_query():
    """A CPU probe must read as 'fits' rather than crash: ``mem_get_info`` is CUDA-only."""
    assert free_device_bytes(torch.device("cpu")) is None
    assert free_device_bytes(None) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
