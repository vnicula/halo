"""The offline GRPO arm on the packed loss forward: entered where the pack engages and nowhere else — not the padded
per-row fallback, not a no-grad pass, not PP — restoring every binding after the call, the batch byte-identical and the
log-prob grid inside the bf16-reduction band.

No Liger kernel runs on the gate's host, so the arm's fused forward is the only norm forward these models take: the body
norms are LigerRMSNorm instances, and the swap is what lets a packed forward run at all.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager

import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm

from halo.model_loading.liger import native_norm_scope
from halo.trainers.grpo.offline import trainer as offline_trainer
from tests.cpu.trainers.test_offline_grpo_packed_loss_forward import (
    _COMPLETIONS,
    _PROMPTS,
    _batch,
    _host,
    _tiny_qwen3,
)


def _arm(monkeypatch) -> None:
    """The knob on and the device gate answering CUDA: what a GPU run of the arm looks like."""
    monkeypatch.setattr(native_norm_scope, "NATIVE_BODY_NORMS", True)
    monkeypatch.setattr(native_norm_scope, "_uses_cuda_kernel", lambda module: True)
    monkeypatch.setattr(native_norm_scope, "_reported", False)


def _liger_body_norms(model) -> list[torch.nn.Module]:
    """The tiny model's body norms as LigerRMSNorm instances, the slots the arm takes."""
    for layer in model.model.layers:
        for name in ("input_layernorm", "post_attention_layernorm"):
            setattr(layer, name, LigerRMSNorm(model.config.hidden_size))
    model.model.norm = LigerRMSNorm(model.config.hidden_size)
    body = [norm for layer in model.model.layers for norm in (layer.input_layernorm, layer.post_attention_layernorm)]
    return [*body, model.model.norm]


def _fused_calls(monkeypatch) -> list[torch.nn.Module]:
    """Each module the arm routed through the fused forward, in call order."""
    calls = []
    forward = native_norm_scope.native_rms_norm_forward

    def recording(module, hidden_states):
        calls.append(module)
        return forward(module, hidden_states)

    monkeypatch.setattr(native_norm_scope, "native_rms_norm_forward", recording)
    return calls


def _arm_entries(monkeypatch) -> list:
    """Each model the trainer armed: the arm's entry point, wherever the packing gate puts it."""
    entered = []

    @contextmanager
    def recording(model):
        entered.append(model)
        yield

    monkeypatch.setattr(offline_trainer, "scoped_native_body_norms", recording)
    return entered


def _digest(*tensors: torch.Tensor) -> str:
    return hashlib.sha256(b"".join(tensor.numpy().tobytes() for tensor in tensors)).hexdigest()


def test_a_packed_loss_forward_arms_the_body_norms_and_restores_them(monkeypatch):
    """The arm is the packed impl's own block: every body norm through the fused forward, the batch untouched, and the
    grid the objective reads a bf16-reduction-order width from the stock norm's."""
    _arm(monkeypatch)
    calls = _fused_calls(monkeypatch)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    before = _digest(ids, mask)
    armed_model = _tiny_qwen3()
    body = _liger_body_norms(armed_model)

    armed = _host(armed_model)._get_per_token_logps(armed_model, ids, mask, keep)

    assert armed.shape == (len(_PROMPTS), keep)
    assert set(map(id, calls)) == set(map(id, body)), "the arm reached a norm outside the decoder body"
    assert not any("forward" in norm.__dict__ for norm in body), "the arm left a binding behind"
    assert _digest(ids, mask) == before, "the loss forward changed the batch"
    stock_model = _tiny_qwen3()
    stock = _host(stock_model)._get_per_token_logps(stock_model, ids, mask, keep)
    torch.testing.assert_close(armed, stock, rtol=1e-5, atol=1e-6)


def test_the_padded_per_row_fallback_never_reaches_the_arm(monkeypatch):
    """A batch the pack refuses — one row here — scores on the padded per-row forward, which never arms."""
    entered = _arm_entries(monkeypatch)
    model = _tiny_qwen3()
    ids, mask, keep, _ = _batch(_PROMPTS[:1], _COMPLETIONS[:1])

    logps = _host(model)._get_per_token_logps(model, ids, mask, keep)

    assert logps.shape == (1, keep)
    assert not entered, "the padded per-row forward armed the body norms"


def test_a_no_grad_pass_never_reaches_the_arm(monkeypatch):
    """The reference and recompute passes score under ``no_grad``: the pack leaves them on the path they had."""
    entered = _arm_entries(monkeypatch)
    model = _tiny_qwen3()
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)

    with torch.no_grad():
        logps = _host(model)._get_per_token_logps(model, ids, mask, keep)

    assert logps.shape == (len(_PROMPTS), keep)
    assert not entered, "a no-grad pass armed the body norms"


def test_a_pipeline_forward_never_reaches_the_arm(monkeypatch):
    """PP scores on its own stage's path, never the full-logits one the arm lives under."""
    entered = _arm_entries(monkeypatch)
    model = _tiny_qwen3()
    host = _host(model)
    monkeypatch.setattr(host, "_pp_runner", object())
    monkeypatch.setattr(
        host, "_chunked_completion_logps", lambda model, ids, mask, keep: (torch.zeros(len(ids), keep), None)
    )
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)

    host._get_per_token_logps(model, ids, mask, keep)

    assert not entered, "a PP forward armed the body norms"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
