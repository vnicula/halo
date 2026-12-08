#!/usr/bin/env python
"""The offline GRPO trainer's packed loss forward: one varlen backbone call over the batch's real tokens, engaged only
where the padded forward wastes positions, and the ``[b, C]`` log-prob grid the objective reads off it unchanged."""

import logging
import subprocess
import sys
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers import head_projection
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

_VOCAB = 96
_PROMPTS = [3, 5, 2, 6]
_COMPLETIONS = [4, 2, 5, 1]
_ADVANTAGES = [0.5, -0.4, 0.2, -0.3]
_TOL = {"rtol": 1e-5, "atol": 1e-6}
_MODE_LINE = "Packed loss forward:"


def _tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    """A seeded two-layer SDPA Qwen3, small enough to forward on the host."""
    config = Qwen3Config(
        vocab_size=_VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(config)


def _host(model) -> OfflineGRPOTrainer:
    """The trainer's own scorer, built without ``__init__``: the full-logits path, single process, no PP."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model, host.ref_model = model, None
    host.args = types.SimpleNamespace(
        per_device_train_batch_size=max(len(_PROMPTS), len(_COMPLETIONS)),
        per_device_eval_batch_size=max(len(_PROMPTS), len(_COMPLETIONS)),
        policy_gradient_formulation="reinforce",
        kl_beta=0.0,
    )
    host.accelerator = types.SimpleNamespace(
        unwrap_model=lambda unwrapped: unwrapped,
        num_processes=1,
        sync_gradients=True,
        is_main_process=True,
        device=torch.device("cpu"),
    )
    host.temperature = 1.0
    host.beta = 0.0
    host.min_log_prob = None
    host.loss_type = "dapo"
    host.max_completion_length = max(_COMPLETIONS)
    host._use_chunked_grpo_logprobs = False
    host._packs_microbatches = False
    host._pp_runner = None
    host.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
    return host


def _padded_forward(model):
    """:func:`_host` as the padded full-logits path, with the pack refused outright: the reference side of an A/B."""
    host = _host(model)
    host._packed_loss_logps = lambda *args, **kwargs: None
    return host


def _batch(prompt_lens: list[int], completion_lens: list[int], seed: int = 3):
    """Left-padded prompts joined to right-padded completions, as the collator hands them over."""
    gen = torch.Generator().manual_seed(seed)
    rows, prompt_width, completion_width = len(prompt_lens), max(prompt_lens), max(completion_lens)
    prompt_mask = (torch.arange(prompt_width) >= prompt_width - torch.tensor(prompt_lens)[:, None]).long()
    completion_mask = (torch.arange(completion_width) < torch.tensor(completion_lens)[:, None]).long()
    prompt = torch.randint(1, _VOCAB, (rows, prompt_width), generator=gen) * prompt_mask
    completion = torch.randint(1, _VOCAB, (rows, completion_width), generator=gen) * completion_mask
    ids = torch.cat([prompt, completion], dim=1)
    return ids, torch.cat([prompt_mask, completion_mask], dim=1), completion_width, completion_mask


def _backbone_calls(monkeypatch, model) -> list[tuple[tuple[int, ...], bool]]:
    """Each shape the decoder is handed, and whether it was forwarded without an attention mask (packed)."""
    calls = []
    forward = model.model.forward

    def recording(*args, **kwargs):
        calls.append((tuple(kwargs["input_ids"].shape), kwargs.get("attention_mask") is None))
        return forward(*args, **kwargs)

    monkeypatch.setattr(model.model, "forward", recording)
    return calls


def _dapo_loss(host, logps: torch.Tensor, completion_mask: torch.Tensor) -> float:
    """The row's objective and reduction, as ``compute_loss`` reads the grid."""
    advantages = torch.tensor(_ADVANTAGES, dtype=logps.dtype)
    per_token, _ = host._token_objective(logps, advantages, None, host._live_min_log_prob)
    loss = offline_loss(
        per_token,
        completion_mask,
        torch.ones_like(advantages),
        loss_type=host.loss_type,
        max_completion_length=host.max_completion_length,
    )
    return float(loss.detach())


def test_a_padded_batch_scores_as_one_varlen_call_and_matches_the_padded_forward(monkeypatch):
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    stock_model, packed_model = _tiny_qwen3(), _tiny_qwen3()
    stock_calls, packed_calls = _backbone_calls(monkeypatch, stock_model), _backbone_calls(monkeypatch, packed_model)
    stock = _padded_forward(stock_model)._get_per_token_logps(stock_model, ids, mask, keep)
    packed = _host(packed_model)._get_per_token_logps(packed_model, ids, mask, keep)

    assert stock_calls == [(tuple(ids.shape), False)], f"the reference must forward the padded batch: {stock_calls}"
    assert packed_calls == [((1, int(mask.sum())), True)], (
        f"the rows must reach the backbone as one flattened call over their real tokens: {packed_calls}"
    )
    assert packed.shape == stock.shape == (len(_PROMPTS), keep)
    real = completion_mask.bool()
    torch.testing.assert_close(packed[real], stock[real], **_TOL)

    (packed[real]).sum().backward()
    packed_grads = {name: p.grad for name, p in packed_model.named_parameters() if p.grad is not None}
    (stock[real]).sum().backward()
    stock_grads = {name: p.grad for name, p in stock_model.named_parameters() if p.grad is not None}
    assert packed_grads and packed_grads.keys() == stock_grads.keys()
    for name, grad in packed_grads.items():
        torch.testing.assert_close(grad, stock_grads[name], rtol=1e-4, atol=1e-6, msg=f"{name} gradient")


def test_the_dapo_loss_matches_the_padded_forward():
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    stock_model, packed_model = _tiny_qwen3(), _tiny_qwen3()
    stock = _padded_forward(stock_model)._get_per_token_logps(stock_model, ids, mask, keep)
    packed = _host(packed_model)._get_per_token_logps(packed_model, ids, mask, keep)
    stock_loss = _dapo_loss(_host(stock_model), stock, completion_mask)
    packed_loss = _dapo_loss(_host(packed_model), packed, completion_mask)
    assert abs(stock_loss) > 1e-3, "a vanishing loss compares nothing"
    assert packed_loss == pytest.approx(stock_loss, rel=1e-4, abs=1e-6)


def test_the_packed_grid_zero_fills_every_position_past_a_rows_completion():
    """The ``[b, C]`` contract: only real completion positions carry a value, the window's tail is exactly zero."""
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    packed = _host(_tiny_qwen3())._get_per_token_logps(_tiny_qwen3(), ids, mask, keep)
    padded = ~completion_mask.bool()
    assert padded.any(), "the batch must pad a completion for this to say anything"
    assert int(packed[padded].abs().gt(0).sum()) == 0
    assert packed[completion_mask.bool()].abs().gt(0).all()


def test_a_single_row_batch_keeps_the_padded_forward(monkeypatch):
    """The batch-1 point is untouched: one row forwards padded, never through the pack."""
    ids, mask, keep, _ = _batch([4], [3])
    mask = torch.cat([torch.zeros(1, 2, dtype=mask.dtype), mask], dim=1)
    ids = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids], dim=1)
    model = _tiny_qwen3()
    calls = _backbone_calls(monkeypatch, model)
    host = _host(model)
    logps = host._get_per_token_logps(model, ids, mask, keep)
    assert host._packable_row_spans(model, mask, keep) is None
    assert calls == [(tuple(ids.shape), False)], f"a single row must keep the padded forward: {calls}"
    assert logps.shape == (1, keep)


def test_a_batch_with_no_padding_keeps_the_padded_forward(monkeypatch):
    ids, mask, keep, _ = _batch([4, 4], [3, 3])
    assert int(mask.sum()) == mask.numel()
    model = _tiny_qwen3()
    calls = _backbone_calls(monkeypatch, model)
    host = _host(model)
    host._get_per_token_logps(model, ids, mask, keep)
    assert host._packable_row_spans(model, mask, keep) is None
    assert calls == [(tuple(ids.shape), False)], f"nothing to pack, so the padded forward stays: {calls}"


def test_a_row_whose_mask_has_a_hole_keeps_the_padded_forward(monkeypatch):
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    mask = mask.clone()
    mask[0, mask[0].nonzero()[0] + 1] = 0
    model = _tiny_qwen3()
    calls = _backbone_calls(monkeypatch, model)
    host = _host(model)
    host._get_per_token_logps(model, ids, mask, keep)
    assert host._packable_row_spans(model, mask, keep) is None
    assert calls == [(tuple(ids.shape), False)], f"a non-contiguous mask must fall back, not raise: {calls}"


def test_a_forward_without_gradient_keeps_the_padded_forward(monkeypatch):
    """The run-start reference sweep and evaluation score the padded path: only the loss forward packs."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    calls = _backbone_calls(monkeypatch, model)
    host = _host(model)
    with torch.no_grad():
        logps = host._get_per_token_logps(model, ids, mask, keep)
    assert calls == [(tuple(ids.shape), False)]
    assert logps.shape == (len(_PROMPTS), keep)


def test_the_mode_line_is_logged_once_per_process(monkeypatch, caplog):
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    host = _host(model)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        host._get_per_token_logps(model, ids, mask, keep)
        host._get_per_token_logps(model, ids, mask, keep)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_MODE_LINE)]
    assert lines == [
        f"{_MODE_LINE} {int(mask.numel())} -> {int(mask.sum())} tokens ({int(mask.sum()) / mask.numel():.2f}x)"
    ]


def _spy_chunked_head(monkeypatch) -> list[str]:
    """Record every route-A call into the fp32 chunked sweep: route B must reach it zero times."""
    calls = []
    sweep = head_projection.chunked_head_logprobs

    def recording(*args, **kwargs):
        calls.append("chunked")
        return sweep(*args, **kwargs)

    monkeypatch.setattr(head_projection, "chunked_head_logprobs", recording)
    return calls


def test_the_head_knob_is_a_module_constant_that_defaults_to_route_a():
    """Unset or unparsable reads as ``chunked`` (today's route A), ``bf16`` selects route B, once at import."""
    script = (
        "import os, sys\n"
        "mode = sys.argv[1]\n"
        "os.environ.pop('HALO_PACKED_LOSS_HEAD', None)\n"
        "if mode != 'unset':\n"
        "    os.environ['HALO_PACKED_LOSS_HEAD'] = mode\n"
        "from halo.trainers.grpo.logprob_scoring import PACKED_LOSS_HEAD\n"
        "print(PACKED_LOSS_HEAD)\n"
    )
    for mode, expected in (("unset", "chunked"), ("nonsense", "chunked"), ("BF16", "bf16")):
        result = subprocess.run([sys.executable, "-c", script, mode], capture_output=True, text=True, check=True)
        assert result.stdout.strip().splitlines()[-1] == expected, result.stderr


def test_route_b_scores_the_packed_rows_with_the_bf16_head(monkeypatch, caplog):
    """The knob on: the packed rows go through the head's logits plane and TRL's selective_log_softmax, never the
    fp32 chunked sweep, and the grid matches the stock padded forward."""
    monkeypatch.setattr(logprob_scoring, "PACKED_LOSS_HEAD", "bf16")
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)
    sweep = _spy_chunked_head(monkeypatch)
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    stock_model, packed_model = _tiny_qwen3(), _tiny_qwen3()
    stock = _padded_forward(stock_model)._get_per_token_logps(stock_model, ids, mask, keep)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        packed = _host(packed_model)._get_per_token_logps(packed_model, ids, mask, keep)

    assert sweep == [], "route B must not reach the fp32 chunked sweep"
    real = completion_mask.bool()
    torch.testing.assert_close(packed[real], stock[real], **_TOL)
    assert int(packed[~real].abs().gt(0).sum()) == 0
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_MODE_LINE)]
    real_tokens = int(mask.sum())
    assert lines == [
        f"{_MODE_LINE} {int(mask.numel())} -> {real_tokens} tokens ({real_tokens / int(mask.numel()):.2f}x; bf16 head)"
    ]


def test_the_guard_falls_back_to_route_a_when_the_planes_do_not_fit(monkeypatch, caplog):
    """A scored plane that cannot fit the free memory keeps the fp32 chunked head and does not claim the bf16 one."""
    monkeypatch.setattr(logprob_scoring, "PACKED_LOSS_HEAD", "bf16")
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)
    monkeypatch.setattr(logprob_scoring, "packed_bf16_head_fits", lambda *args, **kwargs: False)
    sweep = _spy_chunked_head(monkeypatch)
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    stock_model, packed_model = _tiny_qwen3(), _tiny_qwen3()
    stock = _padded_forward(stock_model)._get_per_token_logps(stock_model, ids, mask, keep)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        packed = _host(packed_model)._get_per_token_logps(packed_model, ids, mask, keep)

    assert sweep, "a plane that does not fit must keep the fp32 chunked head"
    real = completion_mask.bool()
    torch.testing.assert_close(packed[real], stock[real], **_TOL)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_MODE_LINE)]
    assert lines and not lines[0].endswith("bf16 head)")


def test_the_guard_sizes_the_real_scored_rows_against_the_free_memory(monkeypatch):
    """The guard's arithmetic: ``scored_rows × vocab × FULL_LOGITS_BYTES_PER_LOGIT`` against the free bytes, at the
    row's real vocabulary and widths."""
    device = torch.device("cuda")
    per_row = 151936 * logprob_scoring.FULL_LOGITS_BYTES_PER_LOGIT
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (3300 * per_row - 1, 0))
    assert logprob_scoring.packed_bf16_head_fits(3300, 151936, device) is False
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (3300 * per_row, 0))
    assert logprob_scoring.packed_bf16_head_fits(3300, 151936, device) is True
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (per_row, 0))
    assert logprob_scoring.packed_bf16_head_fits(1, 151936, device) is True
    assert logprob_scoring.packed_bf16_head_fits(2, 151936, device) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
