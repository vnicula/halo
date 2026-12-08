"""Worst-case activation bytes of a decoder train forward, priced from the model config alone (no probe)."""

import torch

# Per token, per layer, the tensors autograd holds for its backward, as multiples of the layer's widths. Deliberately
# high: 6 hidden-width tensors are the layer input, the input-norm output, the o projection, the post-attention
# residual, the post-attention norm and the mlp output; 2 attention-width ones are the q projection and the attention
# output; 2 key/value-width ones are k and v; 3 intermediate-width ones are gate, up and the gated product (down_proj's
# input). A flash-attention kernel keeps only per-row softmax statistics, so no [tokens, tokens] attention plane counts.
_HIDDEN_TERMS = 6
_ATTENTION_TERMS = 2
_KV_TERMS = 2
_MLP_TERMS = 3


def head_dim(config) -> int:
    """The per-head width the projections use, which a config may set above ``hidden_size // num_attention_heads``."""
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


def attention_width(config) -> int:
    """The q projection's width: ``num_attention_heads * head_dim``, wider than ``hidden_size`` in Qwen3."""
    return config.num_attention_heads * head_dim(config)


def kv_width(config) -> int:
    """The k and v projections' width: ``num_key_value_heads * head_dim``."""
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    return heads * head_dim(config)


def experts_per_token(config) -> int:
    """A mixture-of-experts layer saves its routed experts' intermediates; a dense layer saves one."""
    return max(1, getattr(config, "num_experts_per_tok", 1) or 1)


def activation_elements_per_token(config) -> int:
    """The elements one token's slice of one layer's saved activations holds, overestimated on purpose."""
    return (
        _HIDDEN_TERMS * config.hidden_size
        + _ATTENTION_TERMS * attention_width(config)
        + _KV_TERMS * kv_width(config)
        + _MLP_TERMS * config.intermediate_size * experts_per_token(config)
    )


def dtype_bytes(dtype) -> int:
    """Byte width of a float parameter dtype; 4 when the model declares none."""
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        return 4
    return max(1, torch.finfo(dtype).bits // 8)


def activation_bytes_per_token(config, dtype) -> int:
    """One token's whole-depth slice of the saved activations, in bytes."""
    return int(config.num_hidden_layers) * activation_elements_per_token(config) * dtype_bytes(dtype)


def estimated_activation_bytes(config, tokens: int, dtype) -> int:
    """What ``tokens`` of train forward keep if no decoder layer checkpoints."""
    return max(int(tokens), 0) * activation_bytes_per_token(config, dtype)


def free_device_bytes(device) -> int | None:
    """Bytes free on ``device`` at the caller's moment, or ``None`` where the query does not apply (a CPU probe)."""
    if device is None:
        return None
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info(device)[0])
