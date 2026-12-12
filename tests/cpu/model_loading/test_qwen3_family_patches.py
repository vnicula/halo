#!/usr/bin/env python
"""The Qwen3 family patch's wiring, on CPU: the guards that keep upstream's forward, the fused call's arguments and
returns, the attention interface's keyword pass-through, and the MLP's silu gate on halo's GLU combine. The Triton
kernel itself is a recorder here — the GPU probe covers its math."""

import pytest
import torch
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3MLP

import halo.models.families.qwen3 as qwen3_family

_BATCH, _SEQ, _HEADS, _KV_HEADS, _HEAD_DIM = 1, 4, 2, 1, 128
_KNOB = "HALO_QWEN3_FUSED_QK_ROPE"


def _config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=32,
        hidden_size=_HEADS * _HEAD_DIM,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
    )


def _attention() -> Qwen3Attention:
    return Qwen3Attention(_config(), 0)


def _hidden(module) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn((_BATCH, _SEQ, module.q_proj.in_features), generator=generator)


def _embeddings(seq_len: int = _SEQ):
    generator = torch.Generator().manual_seed(1)
    cos = torch.randn((1, seq_len, _HEAD_DIM), generator=generator)
    sin = torch.randn((1, seq_len, _HEAD_DIM), generator=generator)
    return cos, sin


class _KernelRecorder:
    """Stands in for ``qwen3_qk_head_norm_rope``: records its arguments and returns marked BHSD states."""

    def __init__(self):
        self.calls = []

    def __call__(self, q_bshd, q_weight, k_bshd, k_weight, cos, sin, q_eps, k_eps):
        self.calls.append((q_bshd, q_weight, k_bshd, k_weight, cos, sin, q_eps, k_eps))
        return q_bshd.transpose(1, 2) * 0 + 1.0, k_bshd.transpose(1, 2) * 0 + 2.0


class _UpstreamRecorder:
    """Stands in for the captured upstream forward."""

    def __init__(self):
        self.calls = []
        self.output = None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.output


class _InterfaceRecorder:
    def __init__(self):
        self.calls = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        self.calls.append({"query": query, "key": key, "value": value, "mask": attention_mask, **kwargs})
        result = torch.zeros((query.shape[0], query.shape[2], query.shape[1], query.shape[3]), dtype=query.dtype)
        return result, None


class _Gelu(nn.Module):
    """A non-silu activation with ``ACT2FN``'s shape: a module the layer calls."""

    def forward(self, x):
        return F.gelu(x)


@pytest.fixture
def patched(monkeypatch):
    """The patches installed over a forced-upstream forward, with the classes restored at teardown."""
    monkeypatch.setattr(Qwen3Attention, "forward", qwen3_family.UPSTREAM_ATTENTION_FORWARD)
    monkeypatch.setattr(Qwen3MLP, "forward", qwen3_family.UPSTREAM_MLP_FORWARD)
    qwen3_family.apply_qwen3_patches()
    yield monkeypatch


def _fusing(monkeypatch) -> _KernelRecorder:
    """Guards passing on this CPU host: the knob on and the device predicates true."""
    monkeypatch.setenv(_KNOB, "1")
    monkeypatch.setattr(qwen3_family, "_on_cuda", lambda tensor: True)
    recorder = _KernelRecorder()
    monkeypatch.setattr(qwen3_family, "qwen3_qk_head_norm_rope", recorder)
    return recorder


def _routed_upstream(monkeypatch) -> _UpstreamRecorder:
    recorder = _UpstreamRecorder()
    recorder.output = (torch.zeros((_BATCH, _SEQ, _HEADS * _HEAD_DIM)), None)
    monkeypatch.setattr(qwen3_family, "UPSTREAM_ATTENTION_FORWARD", recorder)
    return recorder


def test_the_patch_replaces_both_forwards_and_is_idempotent(patched):
    assert Qwen3Attention.forward is qwen3_family._attention_forward
    assert Qwen3MLP.forward is qwen3_family._mlp_forward
    attention, mlp = Qwen3Attention.forward, Qwen3MLP.forward

    qwen3_family.apply_qwen3_patches()
    qwen3_family.apply_qwen3_patches()

    assert Qwen3Attention.forward is attention
    assert Qwen3MLP.forward is mlp


def test_a_cached_decode_runs_upstream(patched):
    upstream = _routed_upstream(patched)
    module = _attention()
    module(_hidden(module), _embeddings(), None, cache=object())
    assert len(upstream.calls) == 1


def test_a_hooked_norm_runs_upstream(patched):
    upstream = _routed_upstream(patched)
    module = _attention()
    module.q_norm.register_forward_hook(lambda mod, inputs, output: output)
    module(_hidden(module), _embeddings(), None)
    assert len(upstream.calls) == 1


def test_a_norm_weight_that_is_no_parameter_runs_upstream(patched):
    upstream = _routed_upstream(patched)
    module = _attention()
    module.k_norm._parameters.pop("weight")
    module.k_norm.weight = torch.ones(_HEAD_DIM)
    module(_hidden(module), _embeddings(), None)
    assert len(upstream.calls) == 1


def test_the_knob_off_runs_upstream(patched):
    upstream = _routed_upstream(patched)
    patched.setenv(_KNOB, "off")
    module = _attention()
    module(_hidden(module), _embeddings(), None)
    assert len(upstream.calls) == 1


def test_a_non_cuda_hidden_state_runs_upstream(patched):
    upstream = _routed_upstream(patched)
    patched.setenv(_KNOB, "1")
    module = _attention()
    module(_hidden(module), _embeddings(), None)
    assert len(upstream.calls) == 1


def test_the_fused_path_calls_the_kernel_once_and_returns_its_states(patched):
    recorder = _fusing(patched)
    interface = _InterfaceRecorder()
    patched.setattr(
        qwen3_modeling.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda implementation, fallback: interface
    )
    module = _attention()
    hidden_states = _hidden(module)
    cos, sin = _embeddings()

    output, weights = module(hidden_states, (cos, sin), None)

    assert len(recorder.calls) == 1
    q_raw, q_weight, k_raw, k_weight, got_cos, got_sin, q_eps, k_eps = recorder.calls[0]
    assert torch.equal(q_raw, module.q_proj(hidden_states).view(_BATCH, _SEQ, _HEADS, _HEAD_DIM))
    assert torch.equal(k_raw, module.k_proj(hidden_states).view(_BATCH, _SEQ, _KV_HEADS, _HEAD_DIM))
    assert q_weight is module.q_norm.weight
    assert k_weight is module.k_norm.weight
    assert got_cos is cos and got_sin is sin
    assert q_eps == pytest.approx(1e-6) and k_eps == pytest.approx(1e-6)

    assert len(interface.calls) == 1
    seen = interface.calls[0]
    assert torch.equal(seen["query"], q_raw.transpose(1, 2) * 0 + 1.0)
    assert torch.equal(seen["key"], k_raw.transpose(1, 2) * 0 + 2.0)
    assert seen["value"].shape == (_BATCH, _KV_HEADS, _SEQ, _HEAD_DIM)
    assert output.shape == (_BATCH, _SEQ, _HEADS * _HEAD_DIM)
    assert weights is None


def test_the_attention_interface_receives_the_kwargs_and_the_stock_keywords(patched):
    _fusing(patched)
    interface = _InterfaceRecorder()
    patched.setattr(
        qwen3_modeling.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda implementation, fallback: interface
    )
    module = _attention()

    module(_hidden(module), _embeddings(), None, position_ids=None, custom_flag="passthrough")

    seen = interface.calls[0]
    assert seen["custom_flag"] == "passthrough"
    assert seen["position_ids"] is None
    assert seen["scaling"] == module.scaling
    assert seen["sliding_window"] is None
    assert seen["dropout"] == 0.0


def test_a_silu_mlp_runs_the_fused_combine(patched):
    _fusing(patched)
    module = Qwen3MLP(_config())
    x = torch.randn((_BATCH, _SEQ, module.hidden_size))
    expected = module.down_proj(F.silu(module.gate_proj(x)) * module.up_proj(x))
    calls = []

    class _Combine:
        @classmethod
        def silu(cls):
            def combine(gate, up):
                calls.append((gate, up))
                return F.silu(gate) * up

            return combine

    patched.setattr(qwen3_family, "GluCombine", _Combine)

    output = module(x)

    assert len(calls) == 1
    assert torch.equal(output, expected)


def test_a_non_silu_mlp_runs_upstream(patched):
    _fusing(patched)
    upstream = _UpstreamRecorder()
    upstream.output = torch.zeros((_BATCH, _SEQ, _HEADS * _HEAD_DIM))
    patched.setattr(qwen3_family, "UPSTREAM_MLP_FORWARD", upstream)
    module = Qwen3MLP(_config())
    module.act_fn = _Gelu()

    module(torch.randn((_BATCH, _SEQ, module.hidden_size)))

    assert len(upstream.calls) == 1
    assert module._halo_silu is False


def test_a_silu_mlp_with_the_knob_off_runs_upstream(patched):
    _fusing(patched)
    patched.setenv(_KNOB, "0")
    upstream = _UpstreamRecorder()
    upstream.output = torch.zeros((_BATCH, _SEQ, _HEADS * _HEAD_DIM))
    patched.setattr(qwen3_family, "UPSTREAM_MLP_FORWARD", upstream)

    Qwen3MLP(_config())(torch.randn((_BATCH, _SEQ, _HEADS * _HEAD_DIM)))

    assert len(upstream.calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
