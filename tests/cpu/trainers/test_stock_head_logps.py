#!/usr/bin/env python
"""The armed head scoring's stock full-logits plane: both call sites take it when its guards pass, every refusal falls
back to route A, the packed arm prefers it over the fused sweep, and the engagement line lands once. The gate's host
has no GPU, so the plane is stood in for and these tests pin the wiring; the plane's numbers are the 4090 probe's."""

import logging

import pytest
import torch

from halo.models.head_transform import HeadTransform
from halo.trainers.grpo import logprob_scoring
from halo.trainers.head_projection import HeadProjector
from tests.cpu.trainers.test_offline_grpo_packed_loss_forward import (
    _COMPLETIONS,
    _PROMPTS,
    _batch,
    _host,
    _tiny_qwen3,
)

_LINE = "Stock head plane:"
_ROWS = sum(max(length, 1) for length in _COMPLETIONS)  # the packed arm's completion-token count for the test batch
# The tiny model's widths: the plane's second dimension is its vocabulary, its last the head's input width.
_VOCAB, _HIDDEN = 96, 32


def _knob(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(logprob_scoring, "stock_head_logps_enabled", lambda: on)


def _cuda(monkeypatch) -> None:
    """Stand the device guard in: the gate's host has no GPU, and the plane's numbers are the probe's."""
    monkeypatch.setattr(logprob_scoring, "_plane_on_cuda", lambda scaled, weight: True)


def _free(monkeypatch, free: int = 1 << 40) -> None:
    """Answer the free-memory query the guard weighs the plane against."""
    monkeypatch.setattr(logprob_scoring, "free_device_bytes", lambda device: free)


def _plane(monkeypatch) -> list:
    """Stand the plane's selective in: record each ``(logits shape, target count)`` and answer zeros of the target's
    shape, so the arm's values are distinguishable from the incumbent's."""
    seen = []

    def selective(logits, index):
        seen.append((tuple(logits.shape), int(index.numel())))
        return torch.zeros(index.shape, dtype=torch.float32)

    monkeypatch.setattr(logprob_scoring, "selective_log_softmax", selective)
    return seen


def _packed(monkeypatch, ids=None, mask=None, keep=None):
    """``(logps, model)`` from the trainer's own ``_get_per_token_logps``: the train-mode packed loss forward."""
    if ids is None:
        ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    return _host(model)._get_per_token_logps(model, ids, mask, keep), model


def _incumbent(monkeypatch, ids, mask, keep):
    """The same batch on today's route: the knob off, so route A scores it."""
    _knob(monkeypatch, False)
    return _packed(monkeypatch, ids, mask, keep)[0]


def _chunked(monkeypatch, ids, mask, keep, batch_size: int = 0):
    """``(logps, host)`` from the chunked scorer's per-row arm: the chunked path on, one padded forward per chunk."""
    model = _tiny_qwen3()
    host = _host(model)
    host._use_chunked_grpo_logprobs = True
    if batch_size:
        host.args.per_device_train_batch_size = batch_size
    return host._get_per_token_logps(model, ids, mask, keep), host


def _record_reports(monkeypatch) -> None:
    monkeypatch.setattr(logprob_scoring, "_reported_stock_head_plane", False)
    monkeypatch.setattr(logprob_scoring, "_reported_fused_head_logps", False)
    monkeypatch.setattr(logprob_scoring, "_reported_forced_pack", False)
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)


def _head(*, transform: HeadTransform | None = None, adapters: tuple = (), bias: torch.Tensor | None = None):
    """A head the guard matrix reads: the tiny model's own shapes, with the field under test replaced."""
    return HeadProjector(
        weight=torch.zeros(_VOCAB, _HIDDEN),
        bias=bias,
        adapters=adapters,
        transform=transform or HeadTransform(),
        casts_adapter_input=True,
    )


def test_a_packed_batch_takes_the_stock_plane(monkeypatch):
    """The x8 point: the arm puts the batch's head rows on one ``[rows, V]`` plane and the grid is unchanged."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    _free(monkeypatch)
    seen = _plane(monkeypatch)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert seen == [((_ROWS, _VOCAB), _ROWS)], f"the plane must take the packed rows once: {seen}"
    assert logps.shape == incumbent.shape
    assert int(logps.abs().sum()) == 0, "the stood-in plane's zeros are what the window carried"
    assert int(incumbent.abs().sum()) > 0, "the incumbent's own values are what the arm replaced"


def test_the_per_row_arm_takes_the_stock_plane_too(monkeypatch):
    """The per-row arm — the path a ``use_chunked_grpo_logprobs`` config scores — takes the plane as well: a target of
    the knob, not a refusal. (This row leaves that flag off, so its single-row batches never reach this arm.)"""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent, _ = _chunked(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    _free(monkeypatch)
    seen = _plane(monkeypatch)
    logps, host = _chunked(monkeypatch, ids, mask, keep)
    assert host._packs_microbatches is False, "the per-row arm is the path under test, not the pack"
    assert seen == [((*ids.shape[:1], keep, _VOCAB), int(logps.numel()))], f"the per-row plane: {seen}"
    assert int(logps.abs().sum()) == 0
    assert int(incumbent.abs().sum()) > 0


def test_a_single_row_on_the_chunked_path_takes_the_stock_plane(monkeypatch):
    """One row through the chunked scorer's per-row arm, nothing to pack: the plane still scores it. The arm serves a
    chunked-flag-on config with a one-row micro-batch, not this row's x1 point."""
    ids, mask, keep, _ = _batch([4], [3])
    mask = torch.cat([torch.zeros(1, 2, dtype=mask.dtype), mask], dim=1)
    ids = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids], dim=1)
    model = _tiny_qwen3()
    host = _host(model)
    assert host._packable_row_spans(model, mask, keep) is None, "a single row is the point that never packs"
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    _free(monkeypatch)
    seen = _plane(monkeypatch)
    # A micro-batch of 2 over a one-row batch: the trainer's own batch size, the deal's last short chunk.
    logps, entropies, term = host._chunked_logps_impl(model, ids, mask, keep, 2, False)
    assert seen == [((1, keep, _VOCAB), keep)], f"the one padded row reaches the plane: {seen}"
    assert logps.shape == (1, keep) and entropies is None and term is None


def test_a_single_row_this_rows_config_scores_the_trainers_own_stock_branch(monkeypatch):
    """``use_chunked_grpo_logprobs`` off — this row — a single row never reaches the chunked scorer at all: it takes
    the trainer's own stock branch (TRL's selective on the model's logits), and the knob is inert there by path."""
    ids, mask, keep, _ = _batch([4], [3])
    mask = torch.cat([torch.zeros(1, 2, dtype=mask.dtype), mask], dim=1)
    ids = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids], dim=1)
    _knob(monkeypatch, False)
    incumbent = _packed(monkeypatch, ids, mask, keep)[0]
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    _free(monkeypatch)
    seen = _plane(monkeypatch)
    model = _tiny_qwen3()
    host = _host(model)
    assert host._scores_full_logits and host._packable_row_spans(model, mask, keep) is None
    monkeypatch.setattr(host, "_chunked_logps_impl", lambda *args, **kwargs: pytest.fail("no packed row, no chunk"))
    logps = host._get_per_token_logps(model, ids, mask, keep)
    assert seen == [], "the arm is off this path, not refused by a guard"
    assert logps.shape == (1, keep)
    torch.testing.assert_close(logps, incumbent, rtol=0, atol=0)


def test_a_refused_arm_scores_route_a_unchanged(monkeypatch):
    """The knob on and the device guard refusing (this host has no GPU): today's values, untouched."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    seen = _plane(monkeypatch)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert seen == [], f"a refusal builds no plane: {seen}"
    torch.testing.assert_close(logps, incumbent, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "the knob off",
        "not cuda",
        "entropy",
        "a temperature the row does not run",
        "a lora delta on the head",
        "a logit scale",
        "a softcap",
        "an armed candidate set",
        "a target that is not one id per row",
        "a row off the head's width",
        "a plane past the free memory",
    ],
)
def test_each_guard_keeps_route_a(monkeypatch, case):
    """Each refusal stands on its own: the plane would score something the row does not run, or not fit the host."""
    _knob(monkeypatch, case != "the knob off")
    if case != "not cuda":
        _cuda(monkeypatch)
    _free(monkeypatch, 1024 if case == "a plane past the free memory" else 1 << 40)
    seen = _plane(monkeypatch)
    head, compute_entropy, targets, inputs = _head(), False, torch.zeros(_ROWS, dtype=torch.long), None
    host = _host(_tiny_qwen3())
    if case == "entropy":
        compute_entropy = True
    elif case == "a temperature the row does not run":
        host.temperature = 0.9
    elif case == "a lora delta on the head":
        head = _head(adapters=(object(),))
    elif case == "a logit scale":
        head = _head(transform=HeadTransform(logit_scale=0.5))
    elif case == "a softcap":
        head = _head(transform=HeadTransform(softcap=30.0))
    elif case == "an armed candidate set":
        host._armed_candidate_ids = torch.zeros(_ROWS, 1, dtype=torch.long)
    elif case == "a target that is not one id per row":
        targets = torch.zeros(_ROWS, 1, dtype=torch.long)
    elif case == "a row off the head's width":
        inputs = (torch.zeros(_ROWS, _HIDDEN + 1),)
    try:
        scaled = inputs or (torch.zeros(_ROWS, _HIDDEN),)
        assert host._stock_head_logps(scaled, targets, head, compute_entropy) is None, f"{case} must refuse"
    finally:
        host._armed_candidate_ids = None
    assert seen == [], f"{case} must not build the plane: {seen}"


def test_the_memory_guard_weighs_two_planes_and_a_third(monkeypatch):
    """The guard's formula: the forward's logits, the log-softmax the backward keeps, and 1.3 for the transients."""
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    head = _head()
    plane = _ROWS * head.width * torch.float32.itemsize
    targets = torch.zeros(_ROWS, dtype=torch.long)
    host = _host(_tiny_qwen3())
    for free, engages in ((int(plane * 2.6) - 1, False), (int(plane * 2.6) + 1, True)):
        _free(monkeypatch, free)
        seen = _plane(monkeypatch)
        scored = host._stock_head_logps((torch.zeros(_ROWS, _HIDDEN),), targets, head, compute_entropy=False)
        assert (scored is not None) is engages, f"{free} free bytes against a {plane * 2.6:.0f}-byte plane"
        assert len(seen) == int(engages)


def test_the_stock_plane_wins_over_the_fused_sweep(monkeypatch):
    """Both knobs on at the packed arm: the plane the probe measured faster than the fused sweep takes the rows."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    _knob(monkeypatch, True)
    monkeypatch.setattr(logprob_scoring, "fused_head_logps_enabled", lambda: True)
    monkeypatch.setattr(logprob_scoring, "FUSED_HEAD_LOGPS_MIN_ROWS", 1)
    monkeypatch.setattr(
        logprob_scoring, "fused_head_logprobs", lambda *args, **kwargs: pytest.fail("the stock plane wins first")
    )
    _cuda(monkeypatch)
    _free(monkeypatch)
    seen = _plane(monkeypatch)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert seen == [((_ROWS, _VOCAB), _ROWS)]
    assert int(logps.abs().sum()) == 0


def test_the_engagement_line_is_written_once_per_process(monkeypatch, caplog):
    """The measure's proof, once per process on the main rank, in the shape of the pack's own lines."""
    _record_reports(monkeypatch)
    _knob(monkeypatch, True)
    _cuda(monkeypatch)
    _free(monkeypatch)
    _plane(monkeypatch)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    host = _host(model)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        host._get_per_token_logps(model, ids, mask, keep)
        host._get_per_token_logps(model, ids, mask, keep)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_LINE)]
    assert lines == [f"{_LINE} {_ROWS} rows on the full logits plane (HALO_GRPO_STOCK_HEAD_LOGPS=on)"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
