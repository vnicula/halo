#!/usr/bin/env python
"""The fused causal-LM loss restricted to the rows it scores: the head projection is cut to the supervised rows
from the targets themselves, and every guard that cannot prove a selection leaves today's whole plane in place."""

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


def _call(monkeypatch, hidden, labels=None, shift_labels=None, kwargs=None):
    """One ``_fused_causal_lm_loss`` call against a recording stand-in; returns the model and what it was handed."""
    recorder = _Recorder()
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recorder)
    model = _model()
    kwargs = {"num_items_in_batch": torch.tensor(8)} if kwargs is None else kwargs
    cross_entropy._fused_causal_lm_loss(model, IDENTITY_HEAD_TRANSFORM, hidden, labels, shift_labels, kwargs)
    return model, recorder.kwargs, kwargs


def test_only_the_supervised_rows_reach_the_fused_loss(monkeypatch):
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    model, seen, passed = _call(monkeypatch, hidden, labels=labels)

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


def test_a_fully_supervised_batch_reaches_the_loss_whole(monkeypatch):
    """Nothing is masked: the shift ignores each row's last target and nothing else, so a cut buys nothing."""
    for batch in (1, 2):
        hidden = torch.randn(batch, SEQ, HIDDEN)
        labels = torch.randint(0, VOCAB, (batch, SEQ))
        _, seen, _ = _call(monkeypatch, hidden, labels=labels)
        assert seen is not None

        assert int((_shifted(labels).reshape(-1) == cross_entropy.LABEL_IGNORE_INDEX).sum()) == batch
        assert seen["hidden_states"] is hidden, f"batch {batch} was cut for one ignored row per sequence"
        assert seen["labels"] is labels
        assert seen["shift_labels"] is None


def test_a_compiled_graph_keeps_the_whole_plane(monkeypatch):
    """A row count that changes every step would retrace the graph, so the selection stands down under compile."""
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    _, seen, _ = _call(monkeypatch, hidden, labels=labels)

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
    _, seen, _ = _call(monkeypatch, hidden, labels=labels, shift_labels=shift_labels)

    # Every guard falls back to the whole plane, the 2-D one included.
    assert seen["hidden_states"] is hidden
    assert seen["labels"] is labels
    assert seen["shift_labels"] is shift_labels


def test_an_explicit_shift_labels_selects_the_same_rows(monkeypatch):
    hidden = torch.randn(BATCH, SEQ, HIDDEN)
    labels = _labels()
    shifted = _shifted(labels)
    _, from_labels, _ = _call(monkeypatch, hidden, labels=labels)
    _, from_shift, _ = _call(monkeypatch, hidden, shift_labels=shifted.contiguous())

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
    _, seen, _ = _call(monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=_labels(), kwargs=kwargs)

    for key, value in kwargs.items():
        assert seen[key] is value


def test_the_cut_is_reported_once(monkeypatch, caplog):
    """A flat A/B has to be readable from the log: one line, with the counts, on the process's first cut."""
    monkeypatch.setattr(cross_entropy, "_subset_reported", False)
    labels = _labels()
    kept = int((_shifted(labels).reshape(-1) != cross_entropy.LABEL_IGNORE_INDEX).sum())

    with caplog.at_level("INFO", logger="halo.model_loading.liger.cross_entropy"):
        _call(monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=labels)
        _call(monkeypatch, torch.randn(BATCH, SEQ, HIDDEN), labels=labels)

    reports = [record.getMessage() for record in caplog.records if "Fused loss scores" in record.getMessage()]
    assert len(reports) == 1, reports
    assert f"{kept:,} of {BATCH * SEQ:,} rows" in reports[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
