#!/usr/bin/env python
"""The offline GRPO trainer's packed loss forward: one varlen backbone call over the batch's real tokens, engaged only
where the padded forward wastes positions, and the ``[b, C]`` log-prob grid the objective reads off it unchanged."""

import importlib
import logging
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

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


def _fa4(monkeypatch, *, row_positions: bool = False):
    """A model whose selectors answer FA4: the attention the loader picks on a Blackwell host. The forward itself
    still runs SDPA on the CPU — the tests pin the pack's gate, not the kernel."""
    monkeypatch.setattr(logprob_scoring, "effective_attn_implementation", lambda config: "flash_attention_4")
    monkeypatch.setattr(logprob_scoring, "attention_reads_row_positions", lambda config: row_positions)
    return _tiny_qwen3()


def test_fa4_refuses_the_pack_when_the_knob_is_off(monkeypatch):
    """On a Blackwell host the loader picks FA4; the knob's ``off`` spelling is the rollback, keeping today's
    padded path."""
    model = _fa4(monkeypatch)
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", False)
    assert host._packable_row_spans(model, mask, keep) is None


def test_the_knob_packs_under_fa4_and_logs_it_once(monkeypatch, caplog):
    model = _fa4(monkeypatch)
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", True)
    monkeypatch.setattr(logprob_scoring, "_reported_fa4_pack", False)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        assert host._packable_row_spans(model, mask, keep) is not None
        assert host._packable_row_spans(model, mask, keep) is not None
    lines = [r.getMessage() for r in caplog.records if "under FA4" in r.getMessage()]
    assert lines == [f"Packed loss forward under FA4 ({logprob_scoring.PACK_FA4_KNOB}=on)"]


def test_the_loss_forward_packs_under_fa4_with_the_knob(monkeypatch):
    """The whole chain under (simulated) FA4: one packed call, no attention mask, the padded forward's log-probs on
    every real position (the grids' pad columns differ by design: the padded forward leaves non-zero values there,
    the pack zero-fills them, and the objective masks both)."""
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    monkeypatch.setattr(logprob_scoring, "effective_attn_implementation", lambda config: "flash_attention_4")
    monkeypatch.setattr(logprob_scoring, "attention_reads_row_positions", lambda config: False)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", True)
    stock, packed = _padded_forward(_tiny_qwen3(0)), _host(_tiny_qwen3(0))
    calls = _backbone_calls(monkeypatch, packed.model)
    real = completion_mask.bool()
    torch.testing.assert_close(
        packed._get_per_token_logps(packed.model, ids, mask, keep)[real],
        stock._get_per_token_logps(stock.model, ids, mask, keep)[real],
        **_TOL,
    )
    assert calls and all(mask_free for _, mask_free in calls)


def test_row_position_families_stay_per_row_under_the_knob(monkeypatch):
    model = _fa4(monkeypatch, row_positions=True)
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", True)
    assert host._packable_row_spans(model, mask, keep) is None


def test_a_single_row_stays_refused_under_the_knob_and_fa4(monkeypatch):
    model = _fa4(monkeypatch)
    host = _host(model)
    ids, mask, keep, _ = _batch([4], [3])
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", True)
    assert host._packable_row_spans(model, mask, keep) is None


def test_the_knob_defaults_on_and_off_spellings_roll_it_back(monkeypatch, caplog):
    """Shipped behavior: pack under FA4 (the judged Blackwell host) unless the run says ``off``."""
    monkeypatch.delenv(logprob_scoring.PACK_FA4_KNOB, raising=False)
    assert importlib.reload(logprob_scoring).PACK_FA4 is True
    monkeypatch.setenv(logprob_scoring.PACK_FA4_KNOB, "off")
    assert importlib.reload(logprob_scoring).PACK_FA4 is False
    monkeypatch.setenv(logprob_scoring.PACK_FA4_KNOB, "banana")
    with caplog.at_level(logging.WARNING, logger=logprob_scoring.__name__):
        reloaded = importlib.reload(logprob_scoring)
    assert reloaded.PACK_FA4 is True
    assert logprob_scoring.PACK_FA4_KNOB in caplog.records[0].getMessage()
    monkeypatch.delenv(logprob_scoring.PACK_FA4_KNOB)
    importlib.reload(logprob_scoring)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
