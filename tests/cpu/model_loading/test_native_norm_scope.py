"""The scoped body-norm swap: the norms it takes, the norms it leaves, what it restores, and the bf16-reduction band its
math stays inside.

The fixture swaps the modeling module's norm class before construction, the order the toolkit's own load-time applier
produces: real ``LigerRMSNorm`` instances, as the offline row's model carries them. The fused call is a device kernel, so
the CUDA gate is patched on wherever a test states what the swap does and left alone where it states the refusal.
"""

from __future__ import annotations

import functools
import logging

import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

from halo.model_loading.liger import native_norm_scope
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from halo.model_loading.liger.native_norm_scope import scoped_native_body_norms

_BODY_NORMS = 5
_LINE_PREFIX = "Native body norms:"
_LINE = f"{_LINE_PREFIX} {_BODY_NORMS} LigerRMSNorm decoder norms through torch's fused RMSNorm"
# The band the arm's math stays inside: the liger llama-mode contract in its own reduction order, not a bitwise match.
_TOL = {torch.float32: (1e-5, 1e-6), torch.bfloat16: (2e-2, 2e-2)}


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


def _arm(monkeypatch) -> None:
    """The knob on and the device gate answering CUDA: what a GPU run of the arm looks like."""
    monkeypatch.setattr(native_norm_scope, "NATIVE_BODY_NORMS", True)
    monkeypatch.setattr(native_norm_scope, "_uses_cuda_kernel", lambda module: True)
    monkeypatch.setattr(native_norm_scope, "_reported", False)


def _body_norms_of(model) -> list[torch.nn.Module]:
    backbone = model.model
    return [
        *[norm for layer in backbone.layers for norm in (layer.input_layernorm, layer.post_attention_layernorm)],
        backbone.norm,
    ]


def _head_norms_of(model) -> list[torch.nn.Module]:
    return [model.model.layers[0].self_attn.q_norm, model.model.layers[0].self_attn.k_norm]


def _swapped(norm: torch.nn.Module) -> bool:
    forward = getattr(norm, "forward", None)
    return isinstance(forward, functools.partial) and forward.func is native_rms_norm_forward


def _eager_llama_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The liger llama-mode contract the arm reproduces: ``w * (x.float() * rstd).to(x.dtype)``."""
    dtype = x.dtype
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return weight * normed.to(dtype)


def test_the_scope_takes_the_body_norms_and_leaves_the_head_norms(model, monkeypatch, caplog):
    _arm(monkeypatch)
    body, head = _body_norms_of(model), _head_norms_of(model)
    assert all(isinstance(norm, LigerRMSNorm) for norm in body), "the fixture installed no liger norms"

    with caplog.at_level(logging.INFO, logger=native_norm_scope.__name__):
        for _ in range(2):
            with scoped_native_body_norms(model):
                assert all(_swapped(norm) for norm in body), "a body norm was not swapped"
                assert not any(_swapped(norm) for norm in head), "a head norm was swapped"

    for norm in [*body, *head]:
        assert "forward" not in norm.__dict__, "the swap left a forward binding behind"
        assert not hasattr(norm, "native_rms_casting_mode"), "the swap left its mode attribute behind"
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_LINE_PREFIX)]
    assert lines == [_LINE], f"the engagement line is once per process, at the body's width: {lines}"


def test_the_swapped_norm_matches_the_liger_llama_contract_within_the_bf16_band(model, monkeypatch):
    """Band, not bit-identical: the fused kernel reduces in its own order, inside the loss checks' tolerance."""
    _arm(monkeypatch)
    norm = model.model.layers[0].input_layernorm
    for dtype, (rtol, atol) in _TOL.items():
        with torch.no_grad():
            norm.weight.data = torch.randn(32).to(dtype)
        x = (torch.randn(2, 5, 32) * 3).to(dtype)
        with scoped_native_body_norms(model):
            out = norm(x)
        expected = _eager_llama_norm(x, norm.weight, norm.variance_epsilon)
        assert out.dtype is dtype, f"{dtype}: the arm changed the output dtype"
        assert torch.allclose(out, expected, rtol=rtol, atol=atol), f"{dtype}: the arm left the liger class"


def test_the_guards_refuse_what_the_fused_kernel_cannot_express(model, monkeypatch):
    _arm(monkeypatch)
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
            assert not _swapped(norm), f"{norm} was swapped"
        for norm in taken:
            assert _swapped(norm), "a plain body norm was not swapped"

    for norm in refused:
        assert "forward" not in norm.__dict__


def test_the_scope_restores_the_stock_norms_when_the_forward_raises(model, monkeypatch):
    _arm(monkeypatch)
    body = _body_norms_of(model)

    with pytest.raises(RuntimeError, match="mid-forward"):
        with scoped_native_body_norms(model):
            assert all(_swapped(norm) for norm in body)
            raise RuntimeError("mid-forward")

    assert not any("forward" in norm.__dict__ for norm in body), "an exception leaked the swap"
    assert not any(hasattr(norm, "native_rms_casting_mode") for norm in body), "an exception leaked the mode"


def test_the_arm_refuses_a_host_model(model, monkeypatch):
    """The fused call is a device kernel: a host model keeps Liger's norms on every body slot."""
    monkeypatch.setattr(native_norm_scope, "NATIVE_BODY_NORMS", True)
    monkeypatch.setattr(native_norm_scope, "_reported", False)
    with scoped_native_body_norms(model):
        assert not any(_swapped(norm) for norm in _body_norms_of(model)), "a host model was armed"


def test_the_knob_off_leaves_the_model_alone(model, monkeypatch, caplog):
    monkeypatch.setattr(native_norm_scope, "_uses_cuda_kernel", lambda module: True)
    monkeypatch.setattr(native_norm_scope, "NATIVE_BODY_NORMS", False)
    monkeypatch.setattr(native_norm_scope, "_reported", False)
    with caplog.at_level(logging.INFO, logger=native_norm_scope.__name__):
        with scoped_native_body_norms(model):
            for norm in _body_norms_of(model):
                assert "forward" not in norm.__dict__, "the knob off still swapped a norm"
    assert not [record for record in caplog.records if record.getMessage().startswith(_LINE_PREFIX)], (
        "the knob off logged an engagement line"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
