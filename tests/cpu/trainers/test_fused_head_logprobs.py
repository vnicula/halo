#!/usr/bin/env python
"""The packed GRPO arm's fused head sweep: the M-thresholded routing both ways, the single row that never reaches it,
the knob off, and the guards that keep a head the kernel would score differently on route A. The gate's host has no
GPU, so the kernel itself is mocked and these tests pin the wiring; the kernel's numbers are the probe's."""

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

_LINE = "Fused head logprobs:"
_ROWS = sum(max(length, 1) for length in _COMPLETIONS)  # the packed arm's completion-token count for the test batch
_BELOW = _ROWS + 1
_ABOVE = _ROWS


def _knob(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(logprob_scoring, "fused_head_logps_enabled", lambda: on)


def _threshold(monkeypatch, rows: int) -> None:
    monkeypatch.setattr(logprob_scoring, "FUSED_HEAD_LOGPS_MIN_ROWS", rows)


def _spy(monkeypatch, *, answers: bool = True) -> list:
    """Stand the kernel in: record each call, and answer zeros of the target's shape or ``None`` (its own refusal)."""
    seen = []

    def fused(hidden, weight, bias, targets, temperature):
        seen.append((tuple(hidden.shape), int(targets.numel())))
        return torch.zeros_like(targets, dtype=torch.float32) if answers else None

    monkeypatch.setattr(logprob_scoring, "fused_head_logprobs", fused)
    return seen


def _packed(monkeypatch, ids=None, mask=None, keep=None):
    """``(logps, model, host)`` from the trainer's own ``_get_per_token_logps``: the train-mode loss forward's path."""
    if ids is None:
        ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    return _host(model)._get_per_token_logps(model, ids, mask, keep), model


def _incumbent(monkeypatch, ids, mask, keep):
    """The same batch on today's route: the knob off, so route A scores it."""
    _knob(monkeypatch, False)
    return _packed(monkeypatch, ids, mask, keep)[0]


def _record_reports(monkeypatch) -> None:
    monkeypatch.setattr(logprob_scoring, "_reported_fused_head_logps", False)
    monkeypatch.setattr(logprob_scoring, "_reported_forced_pack", False)
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)


def _head(*, transform: HeadTransform | None = None, adapters: tuple = ()) -> HeadProjector:
    """A head the guard matrix reads: the tiny model's own shapes, with the field under test replaced."""
    return HeadProjector(
        weight=torch.zeros(96, 32),
        bias=None,
        adapters=adapters,
        transform=transform or HeadTransform(),
        casts_adapter_input=True,
    )


def test_a_packed_batch_at_the_threshold_runs_on_the_fused_sweep(monkeypatch):
    """The x8 point: the arm takes the batch's head rows and the grid the objective reads comes back unchanged."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    _threshold(monkeypatch, _ABOVE)
    seen = _spy(monkeypatch)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert seen == [((_ROWS, 32), _ROWS)], f"the fused sweep must take the packed rows once: {seen}"
    assert logps.shape == incumbent.shape
    assert int(logps.abs().sum()) == 0, "the mocked sweep's zeros are what the window carried"
    assert int(incumbent.abs().sum()) > 0, "the incumbent's own values are what the arm replaced"


def test_below_the_threshold_the_incumbent_scores_the_rows(monkeypatch):
    """Under the pinned width the packed arm keeps route A: nothing is handed to the kernel."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    _threshold(monkeypatch, _BELOW)
    seen = _spy(monkeypatch)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert seen == [], f"a batch under the threshold calls no kernel: {seen}"
    torch.testing.assert_close(logps, incumbent, rtol=0, atol=0)


def test_the_knob_off_is_inert_whatever_the_width(monkeypatch):
    """``HALO_GRPO_FUSED_HEAD_LOGPS`` off is the rollback: the kernel is never consulted, above the threshold or at it."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _threshold(monkeypatch, 1)
    _knob(monkeypatch, False)
    monkeypatch.setattr(
        logprob_scoring, "fused_head_logprobs", lambda *args, **kwargs: pytest.fail("the knob off reads no kernel")
    )
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    torch.testing.assert_close(logps, incumbent, rtol=0, atol=0)


def test_a_kernel_refusal_falls_back_to_route_a(monkeypatch):
    """A host the kernel does not apply to (its own ``None``) keeps today's path, not a crash."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    incumbent = _incumbent(monkeypatch, ids, mask, keep)
    _knob(monkeypatch, True)
    _threshold(monkeypatch, _ABOVE)
    seen = _spy(monkeypatch, answers=False)
    logps, _ = _packed(monkeypatch, ids, mask, keep)
    assert len(seen) == 1, "the arm offered the rows once"
    torch.testing.assert_close(logps, incumbent, rtol=0, atol=0)


def test_a_single_row_takes_the_per_row_path_whatever_the_build(monkeypatch):
    """The x1 point: one row never packs, so the head kernel is never offered its rows and the padded forward runs."""
    ids, mask, keep, _ = _batch([4], [3])
    mask = torch.cat([torch.zeros(1, 2, dtype=mask.dtype), mask], dim=1)
    ids = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids], dim=1)
    _knob(monkeypatch, True)
    _threshold(monkeypatch, 1)
    monkeypatch.setattr(
        logprob_scoring,
        "fused_head_logprobs",
        lambda *args, **kwargs: pytest.fail("a single row calls no head kernel"),
    )
    model = _tiny_qwen3()
    host = _host(model)
    logps = host._get_per_token_logps(model, ids, mask, keep)
    assert host._packable_row_spans(model, mask, keep) is None
    assert logps.shape == (1, keep)


@pytest.mark.parametrize(
    "case",
    ["a lora delta on the head", "a logit scale", "a softcap", "entropy", "an armed candidate set", "below the width"],
)
def test_a_head_the_kernel_does_not_reproduce_keeps_route_a(monkeypatch, case):
    """Each guard refuses the arm on its own: the kernel scores ``hidden @ W.T + bias`` for one id per row, nothing else."""
    _knob(monkeypatch, True)
    _threshold(monkeypatch, _ABOVE)
    seen = _spy(monkeypatch)
    targets = torch.zeros(_ABOVE, dtype=torch.long)
    head, compute_entropy, armed = _head(), False, False
    if case == "a lora delta on the head":
        head = _head(adapters=(object(),))
    elif case == "a logit scale":
        head = _head(transform=HeadTransform(logit_scale=0.5))
    elif case == "a softcap":
        head = _head(transform=HeadTransform(softcap=30.0))
    elif case == "entropy":
        compute_entropy = True
    elif case == "an armed candidate set":
        armed = True
    else:
        _threshold(monkeypatch, _BELOW)
    host = _host(_tiny_qwen3())
    if armed:
        host._armed_candidate_ids = torch.zeros(1, _ABOVE, 2, dtype=torch.long)
    try:
        assert host._fused_head_logps((torch.zeros(_ABOVE, 32),), targets, head, compute_entropy) is None
    finally:
        host._armed_candidate_ids = None
    assert seen == [], f"{case} must not reach the kernel: {seen}"


def test_the_engagement_line_is_written_once_per_process(monkeypatch, caplog):
    """The measure's proof, once per process on the main rank, in the shape of the pack's own lines."""
    _record_reports(monkeypatch)
    _knob(monkeypatch, True)
    _threshold(monkeypatch, _ABOVE)
    _spy(monkeypatch)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    host = _host(model)
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        host._get_per_token_logps(model, ids, mask, keep)
        host._get_per_token_logps(model, ids, mask, keep)
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_LINE)]
    assert lines == [f"{_LINE} {_ROWS} rows on the fused sweep (HALO_GRPO_FUSED_HEAD_LOGPS=on)"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
