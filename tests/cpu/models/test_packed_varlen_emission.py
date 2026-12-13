#!/usr/bin/env python
"""``HALO_PACKED_VARLEN_KWARGS`` emits a packed row's flash varlen set from the build, so no attention layer derives
it from ``position_ids`` (a device drain a layer): the values are transformers' own derivation's, tensor for tensor,
and a forward run on them leaves every layer's probe and the logits where they were."""

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.qwen3 import Qwen3Config

from halo.models.segment_markers import (
    VARLEN_KWARGS_KNOB,
    SegmentMarkers,
    document_ids,
    packed_row_segment_kwargs,
    segment_markers_for,
)
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.length_deal import ragged_round, scoring_host, single_process_accelerator, stacked, tiny_llama
from tests.common.packed_flash_varlen import VARLEN_KEYS, assert_transformers_derivation, install_reference_flash
from tests.common.segment_isolation import tiny_model

# The offline row's shape: eight documents, 3277 tokens.
DOCUMENTS = (410, 512, 384, 256, 512, 401, 512, 290)
FA2 = "flash_attention_2"
# The transformers module globals the reference kernels and the derivation counters rebind.
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_process_flash_kwargs_fn",
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
)


@pytest.fixture(autouse=True)
def _flash_state(monkeypatch):
    """Restore every flash-path global a test rebinds."""
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))


def _dense_qwen3() -> SegmentMarkers:
    return segment_markers_for(Qwen3Config(num_hidden_layers=1))


def _packed_row() -> torch.Tensor:
    return torch.cat([torch.arange(length) for length in DOCUMENTS]).unsqueeze(0)


def test_the_row_and_the_family_are_the_ones_the_probe_paid_in():
    """Anti-vacuity: eight restarts on dense Qwen3, whose markers ask for no varlen set at all."""
    assert _packed_row().shape == (1, sum(DOCUMENTS)) and len(DOCUMENTS) == 8
    assert _dense_qwen3() == SegmentMarkers()


def test_the_emitted_set_is_what_transformers_derives(monkeypatch):
    """The exactness claim: same int32 offsets, same host int max lengths, value for value."""
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    position_ids = _packed_row()
    assert_transformers_derivation(packed_row_segment_kwargs(position_ids, _dense_qwen3()), position_ids)


def test_the_knob_off_emits_todays_empty_dict(monkeypatch):
    monkeypatch.delenv(VARLEN_KWARGS_KNOB, raising=False)
    assert packed_row_segment_kwargs(_packed_row(), _dense_qwen3()) == {}


def test_the_knob_on_emits_the_rows_own_boundaries(monkeypatch):
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    kwargs = packed_row_segment_kwargs(_packed_row(), _dense_qwen3())
    assert sorted(kwargs) == sorted(VARLEN_KEYS), sorted(kwargs)
    assert kwargs["cu_seq_lens_q"].tolist() == [0, *torch.tensor(DOCUMENTS).cumsum(0).tolist()]
    assert kwargs["cu_seq_lens_q"].dtype == torch.int32
    assert torch.equal(kwargs["cu_seq_lens_q"], kwargs["cu_seq_lens_k"])
    assert (kwargs["max_length_q"], kwargs["max_length_k"]) == (max(DOCUMENTS), max(DOCUMENTS))
    assert type(kwargs["max_length_q"]) is int


def test_the_knob_on_leaves_a_row_that_does_not_restart_to_transformers(monkeypatch):
    """A plain batch never reaches the varlen branch, so a set here would change its kernel."""
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    assert packed_row_segment_kwargs(torch.arange(16).unsqueeze(0), _dense_qwen3()) == {}


def test_a_seq_idx_family_keeps_its_marker_beside_the_set(monkeypatch):
    monkeypatch.delenv(VARLEN_KWARGS_KNOB, raising=False)
    markers = SegmentMarkers(seq_idx=True)
    alone = packed_row_segment_kwargs(_packed_row(), markers)
    assert sorted(alone) == ["seq_idx"]
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    kwargs = packed_row_segment_kwargs(_packed_row(), markers)
    assert sorted(kwargs) == ["cu_seq_lens_k", "cu_seq_lens_q", "max_length_k", "max_length_q", "seq_idx"]
    assert torch.equal(kwargs["seq_idx"], alone["seq_idx"])
    assert torch.equal(kwargs["seq_idx"], document_ids(_packed_row()))


def _built_rows(documents=(40, 24, 56, 17)):
    """``build_packed_rows`` over ``documents``, under the knob as the environment stands."""
    width = max(documents)
    input_ids = torch.arange(4, 4 + width).repeat(len(documents), 1)
    spans = [(0, length) for length in documents]
    return build_packed_rows(input_ids, spans, [1] * len(documents), SegmentMarkers())


def _logits_and_counts(model, rows) -> tuple[torch.Tensor, dict[str, int]]:
    _kernels, counts = install_reference_flash(attn_implementation=FA2)
    with torch.no_grad():
        logits = model(input_ids=rows.input_ids, position_ids=rows.position_ids, use_cache=False, **rows.kwargs).logits
    return logits, dict(counts)


def test_no_layer_derives_the_set_and_the_forward_is_unchanged(monkeypatch):
    """Same kernel arguments by construction: the probes go and the logits stay bitwise where they were."""
    model = tiny_model("qwen3", FA2)
    monkeypatch.delenv(VARLEN_KWARGS_KNOB, raising=False)
    derived_logits, derived = _logits_and_counts(model, _built_rows())
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    handed_logits, handed = _logits_and_counts(model, _built_rows())
    layers = model.config.num_hidden_layers
    assert derived["_is_packed_sequence"] == derived["_prepare_from_posids"] == layers, derived
    assert handed["_is_packed_sequence"] == handed["_prepare_from_posids"] == 0, handed
    assert torch.equal(handed_logits, derived_logits)


class _Handed(Exception):
    """Stops the backbone call, carrying the kwargs the packed forward spread into it."""


def test_the_fa4_arm_hands_the_set_to_the_forward_seam(monkeypatch):
    """The arm that forces no kernel (FA4 is already a varlen flash) takes the emitted set all the same."""
    monkeypatch.setenv(VARLEN_KWARGS_KNOB, "on")
    ids, mask, _ = stacked(ragged_round([3, 1, 5, 2, 4, 1, 3], [4, 2, 1, 5, 3, 1, 6], vocab=64, seed=3))
    host = scoring_host(tiny_llama(64, 0), None, chunks=4, accelerator=single_process_accelerator())
    model = host.model
    model.config._attn_implementation = "flash_attention_4"
    assert logprob_scoring._fa4_arm_only(model), "the FA4 arm is the one that forces no varlen build"
    spans = [(int(row.nonzero()[0]), int(row.nonzero()[-1]) + 1) for row in mask]
    rows = build_packed_rows(ids, spans, [1] * len(spans), segment_markers_for(model.config))
    handed = {}

    def backbone(_model):
        def forward(**kwargs):
            handed.update(kwargs)
            raise _Handed

        return forward

    monkeypatch.setattr(logprob_scoring, "hidden_state_backbone", backbone)
    with pytest.raises(_Handed):
        host._packed_hidden_state(model, rows)
    assert set(VARLEN_KEYS) <= set(handed), sorted(handed)
    assert_transformers_derivation({key: handed[key] for key in VARLEN_KEYS}, handed["position_ids"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
