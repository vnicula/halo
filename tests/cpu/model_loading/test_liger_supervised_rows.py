#!/usr/bin/env python
"""``score_supervised_only`` on the fused causal-LM loss: the head projection is restricted to the rows the loss
scores, and every guard that cannot prove a selection leaves today's whole plane in place."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.model_loading.liger import cross_entropy
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM

BATCH, SEQ, HIDDEN, VOCAB = 2, 6, 4, 10


def _labels() -> torch.Tensor:
    """A completion-only batch: two prompt tokens at the front and a trailing pad, the rest scored."""
    torch.manual_seed(0)
    labels = torch.randint(0, VOCAB, (BATCH, SEQ))
    labels[:, :2] = cross_entropy.LABEL_IGNORE_INDEX
    labels[:, -1] = cross_entropy.LABEL_IGNORE_INDEX
    return labels


def _shifted(labels: torch.Tensor) -> torch.Tensor:
    """Liger's shift, recomputed from first principles: right-pad with the ignore index, then drop the first column."""
    pad = torch.full((labels.shape[0], 1), cross_entropy.LABEL_IGNORE_INDEX, dtype=labels.dtype)
    return torch.cat((labels[:, 1:], pad), dim=1)


def _model() -> nn.Module:
    class _HeadOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

    model = _HeadOnly()
    model.training = True
    return model


class _Recorder:
    """Stands in for ``LigerForCausalLMLoss``, keeping every kwarg the fused loss hands it."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return kwargs["hidden_states"].sum() * 0.0, None, torch.zeros((), dtype=torch.float32), None


def _call(monkeypatch, hidden, labels=None, shift_labels=None, score_supervised_only=None, kwargs=None):
    """One ``_fused_causal_lm_loss`` call against a recording stand-in; returns the model and what it was handed."""
    recorder = _Recorder()
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recorder)
    model = _model()
    kwargs = {"num_items_in_batch": torch.tensor(8)} if kwargs is None else kwargs
    flag = {} if score_supervised_only is None else {"score_supervised_only": score_supervised_only}
    cross_entropy._fused_causal_lm_loss(model, IDENTITY_HEAD_TRANSFORM, hidden, labels, shift_labels, kwargs, **flag)
    return model, recorder.kwargs, kwargs


def test_only_the_supervised_rows_reach_the_fused_loss(monkeypatch):
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    model, seen, passed = _call(monkeypatch, hidden, labels=labels, score_supervised_only=True)

    shifted = _shifted(labels)
    keep = shifted.reshape(-1) != cross_entropy.LABEL_IGNORE_INDEX
    assert keep.sum() == (labels[..., 1:] != cross_entropy.LABEL_IGNORE_INDEX).sum()
    assert 0 < int(keep.sum()) < BATCH * SEQ, "the fixture no longer masks anything or masks everything"

    assert seen["hidden_states"].shape == (int(keep.sum()), HIDDEN)
    assert torch.equal(seen["hidden_states"], hidden.reshape(-1, HIDDEN)[keep])
    assert torch.equal(seen["shift_labels"], shifted.reshape(-1)[keep])
    assert seen["labels"] is None, "labels must be None, or Liger shifts a second time"
    assert seen["num_items_in_batch"] is passed["num_items_in_batch"], "num_items_in_batch must pass through untouched"
    assert seen["lm_head_weight"] is model.lm_head.weight
    assert seen["hidden_size"] == model.lm_head.weight.shape[-1]


@pytest.mark.parametrize("flag", [None, False])
def test_without_the_flag_the_whole_plane_reaches_the_loss(monkeypatch, flag):
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    _, seen, _ = _call(monkeypatch, hidden, labels=labels, score_supervised_only=flag)

    assert seen["hidden_states"] is hidden
    assert seen["labels"] is labels
    assert seen["shift_labels"] is None


@pytest.mark.parametrize(
    ("hidden", "labels", "shift_labels"),
    [
        pytest.param(torch.randn(BATCH * SEQ, HIDDEN), None, None, id="2d-hidden"),
        pytest.param(torch.randn(BATCH, SEQ, HIDDEN), _labels()[:, : SEQ - 1], None, id="labels-shape"),
        pytest.param(
            torch.randn(BATCH, SEQ, HIDDEN),
            torch.full((BATCH, SEQ), cross_entropy.LABEL_IGNORE_INDEX, dtype=torch.long),
            None,
            id="nothing-scored",
        ),
        pytest.param(
            torch.randn(BATCH, SEQ, HIDDEN), None, torch.full((SEQ,), 3, dtype=torch.long), id="shift-labels-length"
        ),
    ],
)
def test_a_plane_it_cannot_cut_is_passed_whole(monkeypatch, hidden, labels, shift_labels):
    _, seen, _ = _call(monkeypatch, hidden, labels=labels, shift_labels=shift_labels, score_supervised_only=True)

    # Every guard falls back to the whole plane, the 2-D one included.
    assert seen["hidden_states"] is hidden
    assert seen["labels"] is labels
    assert seen["shift_labels"] is shift_labels


def test_an_explicit_shift_labels_selects_the_same_rows(monkeypatch):
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    shifted = _shifted(labels)
    _, from_labels, _ = _call(monkeypatch, hidden, labels=labels, score_supervised_only=True)
    _, from_shift, _ = _call(monkeypatch, hidden, shift_labels=shifted.contiguous(), score_supervised_only=True)

    assert from_shift["labels"] is None
    assert torch.equal(from_shift["hidden_states"], from_labels["hidden_states"])
    assert torch.equal(from_shift["shift_labels"], from_labels["shift_labels"])


def test_every_other_loss_kwarg_is_passed_through(monkeypatch):
    """The selection moves the rows; nothing else about the call changes."""
    kwargs = {
        "num_items_in_batch": torch.tensor(9),
        "return_token_accuracy": True,
        "use_token_scaling": True,
        "label_smoothing": 0.1,
    }
    _, seen, _ = _call(
        monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=_labels(), score_supervised_only=True, kwargs=kwargs
    )

    for key, value in kwargs.items():
        assert seen[key] is value


def test_the_cut_is_reported_once(monkeypatch, caplog):
    """A flat A/B has to be readable from the log: one line, with the counts, on the process's first cut."""
    monkeypatch.setattr(cross_entropy, "_subset_reported", False)
    labels = _labels()
    kept = int((_shifted(labels).reshape(-1) != cross_entropy.LABEL_IGNORE_INDEX).sum())

    with caplog.at_level("INFO", logger="halo.model_loading.liger.cross_entropy"):
        _call(monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=labels, score_supervised_only=True)
        _call(monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=labels, score_supervised_only=True)

    reports = [record.getMessage() for record in caplog.records if "Fused loss scores" in record.getMessage()]
    assert len(reports) == 1, reports
    assert f"{kept:,} of {BATCH * SEQ:,} rows" in reports[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
