"""The scoped body-norm swap: which norms it takes, which it leaves, and that it restores everything it touched.

The fixture swaps the modeling module's norm class before construction, the order the toolkit's own
load-time applier produces: real ``LigerRMSNorm`` instances, as the offline row's model carries them.
"""

from __future__ import annotations

import functools

import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

from halo.model_loading.liger import native_norm_scope
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from halo.model_loading.liger.native_norm_scope import scoped_native_body_norms


@pytest.fixture
def model(monkeypatch):
    """A tiny Qwen3 whose norms are LigerRMSNorm instances, as the load-time class swap builds them."""
    monkeypatch.setattr(modeling_qwen3, "Qwen3RMSNorm", LigerRMSNorm)
    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=64,
    )
    return Qwen3ForCausalLM(config)


def _body_norms_of(model):
    backbone = model.model
    return [
        *[norm for layer in backbone.layers for norm in (layer.input_layernorm, layer.post_attention_layernorm)],
        backbone.norm,
    ]


def _eager_llama_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x.to(dtype)


def test_the_scope_takes_the_body_norms_and_leaves_the_head_norms(model):
    body = _body_norms_of(model)
    assert all(type(norm).__name__ == "LigerRMSNorm" for norm in body), "the fixture installed no liger norms"
    head = [model.model.layers[0].self_attn.q_norm, model.model.layers[0].self_attn.k_norm]

    with scoped_native_body_norms(model):
        for norm in body:
            assert isinstance(norm.forward, functools.partial), "a body norm was not swapped"
            assert norm.forward.func is native_rms_norm_forward
        for norm in head:
            assert not isinstance(getattr(norm, "forward", None), functools.partial), "a head norm was swapped"

    for norm in [*body, *head]:
        assert "forward" not in norm.__dict__, "the swap left a forward binding behind"
        assert not hasattr(norm, "native_rms_casting_mode"), "the swap left its mode attribute behind"


def test_the_swapped_forward_matches_eager_llama_math(model):
    norm = model.model.layers[0].input_layernorm
    eps = norm.variance_epsilon
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.1)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x = (torch.randn(2, 5, 32) * 3).to(dtype)
        with scoped_native_body_norms(model):
            out = norm(x)
        torch.testing.assert_close(out, _eager_llama_norm(x, norm.weight, eps), rtol=tol, atol=tol)


def test_the_guards_refuse_what_the_fused_kernel_cannot_express(model):
    offset = model.model.layers[0].input_layernorm
    offset.offset = 1.0
    gemma = model.model.layers[0].post_attention_layernorm
    gemma.casting_mode = "gemma"
    hooked = model.model.layers[1].input_layernorm
    hooked.register_forward_hook(lambda module, args, output: output)
    weightless = LigerRMSNorm(32, elementwise_affine=False)
    model.model.layers[1].post_attention_layernorm = weightless
    refused = [offset, gemma, hooked, weightless]
    taken = [model.model.norm]

    with scoped_native_body_norms(model):
        for norm in refused:
            assert not isinstance(getattr(norm, "forward", None), functools.partial), f"{norm} was swapped"
        for norm in taken:
            assert isinstance(norm.forward, functools.partial), "a plain body norm was not swapped"

    for norm in refused:
        assert "forward" not in norm.__dict__


def test_the_knob_off_leaves_the_model_alone(model, monkeypatch):
    monkeypatch.setattr(native_norm_scope, "NATIVE_BODY_NORMS", False)
    with scoped_native_body_norms(model):
        for norm in _body_norms_of(model):
            assert "forward" not in norm.__dict__, "the knob off still swapped a norm"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
