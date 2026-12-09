"""The offline GRPO train loss's per-batch checkpointing placement: the knobs, the four policies, the fit predicate's
fallback, the once-per-process log and the wrap-safety no-op."""

import importlib
import logging
import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline import checkpoint_policy as policy
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

GIB = 1024**3


@pytest.fixture
def model():
    """A checkpointed tiny Qwen3: every decoder layer on, the non-reentrant function installed."""
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, pad_token_id=0, eos_token_id=1))
    model.activation_checkpointing_enable()
    return model


def flags(model) -> list[bool]:
    return [layer.gradient_checkpointing for layer in policy.checkpoint_layers(model)]


def placement(mode, tokens=3900, estimated=15_000_000_000, free=41 * GIB):
    return policy.Placement(mode, tokens, estimated, free)


def test_the_default_policy_is_adaptive(monkeypatch):
    """The shipped behavior is the fit predicate; `layer` is the rollback setting, never the default."""
    for knob in (policy.POLICY_KNOB, policy.STRIDE_KNOB, policy.SAFETY_KNOB):
        monkeypatch.delenv(knob, raising=False)
    reloaded = importlib.reload(policy)
    assert (reloaded.POLICY, reloaded.STRIDE_LAYERS, reloaded.SAFETY) == ("adaptive", 2, 2.5)


def test_the_env_knobs_are_read_at_import(monkeypatch):
    monkeypatch.setenv(policy.POLICY_KNOB, "stride")
    monkeypatch.setenv(policy.STRIDE_KNOB, "4")
    monkeypatch.setenv(policy.SAFETY_KNOB, "1.5")
    reloaded = importlib.reload(policy)
    assert (reloaded.POLICY, reloaded.STRIDE_LAYERS, reloaded.SAFETY) == ("stride", 4, 1.5)
    monkeypatch.delenv(policy.POLICY_KNOB)
    monkeypatch.delenv(policy.STRIDE_KNOB)
    monkeypatch.delenv(policy.SAFETY_KNOB)
    importlib.reload(policy)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("adaptive", "adaptive"), ("layer", "layer"), (" NONE ", policy.NONE), ("stride", "stride")],
)
def test_the_policy_knob_spellings(monkeypatch, raw, expected):
    monkeypatch.setenv(policy.POLICY_KNOB, raw)
    assert policy._read_policy() == expected


def test_an_unknown_policy_falls_back_to_adaptive_and_warns(monkeypatch, caplog):
    monkeypatch.setenv(policy.POLICY_KNOB, "selective")
    with caplog.at_level(logging.WARNING, logger=policy.__name__):
        assert policy._read_policy() == "adaptive"
    assert policy.POLICY_KNOB in caplog.records[0].getMessage()


def test_out_of_range_numbers_fall_back_to_the_defaults(monkeypatch, caplog):
    monkeypatch.setenv(policy.STRIDE_KNOB, "1")
    monkeypatch.setenv(policy.SAFETY_KNOB, "0.5")
    with caplog.at_level(logging.WARNING, logger=policy.__name__):
        assert policy._read_stride() == 2
        assert policy._read_safety() == 2.5
    assert len(caplog.records) == 2
    monkeypatch.setenv(policy.SAFETY_KNOB, "not-a-number")
    assert policy._read_safety() == 2.5


def test_policy_layer_keeps_todays_checkpointing_on(model, monkeypatch):
    monkeypatch.setattr(policy, "POLICY", "layer")
    decided = policy.decide_placement(5000, model, torch.bfloat16, torch.device("cpu"))
    assert (decided.mode, decided.checkpoints) == ("layer", True)
    with policy.placed_checkpointing(model, decided):
        assert all(flags(model))
    assert all(flags(model))


def test_policy_none_turns_every_flag_off_and_restores_them(model, monkeypatch):
    monkeypatch.setattr(policy, "POLICY", "none")
    with policy.placed_checkpointing(model, placement("none")):
        assert not any(flags(model))
    assert all(flags(model))


def test_policy_stride_checkpoints_every_kth_layer(model, monkeypatch):
    monkeypatch.setattr(policy, "STRIDE_LAYERS", 3)
    with policy.placed_checkpointing(model, placement("stride")):
        assert flags(model) == [index % 3 == 0 for index in range(len(flags(model)))]
    assert all(flags(model))


def test_adaptive_on_a_cpu_device_trivially_fits(model, monkeypatch):
    """``mem_get_info`` is CUDA-only: a CPU probe must read as fits, not crash."""
    monkeypatch.setattr(policy, "POLICY", "adaptive")
    assert policy.decide_placement(1_000_000, model, torch.bfloat16, torch.device("cpu")).mode == "none"


def test_a_batch_that_does_not_fit_keeps_full_checkpointing(model, monkeypatch):
    """Force the predicate's other side: this config's 8.8k-token estimate against 256 MiB free leaves today's flags
    on (the estimate is 270 MB, and the safety multiplier is 2.5)."""
    monkeypatch.setattr(policy, "POLICY", "adaptive")
    monkeypatch.setattr(policy, "free_device_bytes", lambda device: 256 * 1024**2)
    decided = policy.decide_placement(8800, model, torch.bfloat16, torch.device("cuda:0"))
    assert (decided.mode, decided.checkpoints) == ("layer", True)
    with policy.placed_checkpointing(model, decided):
        assert all(flags(model))


def test_a_batch_that_fits_drops_checkpointing(model, monkeypatch):
    monkeypatch.setattr(policy, "POLICY", "adaptive")
    monkeypatch.setattr(policy, "free_device_bytes", lambda device: 64 * GIB)
    decided = policy.decide_placement(3900, model, torch.bfloat16, torch.device("cuda:0"))
    assert decided.mode == "none"
    with policy.placed_checkpointing(model, decided):
        assert not any(flags(model))


def test_the_decision_is_logged_once_per_process_and_once_per_flip(monkeypatch, caplog):
    monkeypatch.setattr(policy, "_reported", None)
    monkeypatch.setattr(policy, "is_global_main_process", lambda: True)
    with caplog.at_level(logging.INFO, logger=policy.__name__):
        policy.report_placement(placement("none", tokens=3863, estimated=5_800_000_000))
        policy.report_placement(placement("none", tokens=3863, estimated=5_800_000_000))
        policy.report_placement(placement("layer", tokens=9000, estimated=30_000_000_000))
        policy.report_placement(placement("layer", tokens=9000, estimated=30_000_000_000))
    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 2, lines
    assert lines[0] == "Checkpoint policy: none for 3863 tokens (est 5.4 GiB, 41.0 GiB free)"
    assert lines[1].startswith("Checkpoint policy: flipped to layer for 9000 tokens")


def test_off_the_main_rank_it_says_nothing(monkeypatch, caplog):
    monkeypatch.setattr(policy, "_reported", None)
    monkeypatch.setattr(policy, "is_global_main_process", lambda: False)
    with caplog.at_level(logging.INFO, logger=policy.__name__):
        policy.report_placement(placement("none"))
    assert not caplog.records


def test_a_model_with_no_decoder_layers_keeps_todays_behavior():
    """Nothing to place on: the context must be inert rather than raise or guess, even for a mode that sets flags."""
    plain = torch.nn.Linear(4, 4)
    with policy.placed_checkpointing(plain, placement("stride")):
        pass
    assert policy.checkpoint_layers(plain) == []


def test_the_placement_target_is_none_on_a_probe_stub(model):
    """A stub trainer hands ``_compute_loss_inner`` namespaces and bare modules: the seam must go inert, not raise."""
    assert policy.placement_target(types.SimpleNamespace(), types.SimpleNamespace(module=object())) is None
    assert policy.placement_target(None, torch.nn.Linear(4, 4)) is None
    model.eval()
    assert policy.placement_target(types.SimpleNamespace(unwrap_model=lambda m: m), model) is None
    model.train()
    assert policy.placement_target(types.SimpleNamespace(unwrap_model=lambda m: m), model) is model
    assert policy.placement_target(None, model) is model


def test_a_mixed_layer_stack_is_left_alone(model):
    """``plan_layers`` refuses a stack that is not all ``GradientCheckpointingLayer``: no flag may move."""
    model.model.layers[-1] = torch.nn.Identity()
    assert policy.checkpoint_layers(model) == []
    with policy.placed_checkpointing(model, placement("none")):
        assert [model.model.layers[0].gradient_checkpointing] == [True]


def test_a_wrapped_model_still_resolves_its_decoder_layers(model):
    """A wrapper above the model must not hide the layers: the trainer unwraps, and this is the safety net under it."""

    class _Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

    wrapped = _Wrapped(model)
    with policy.placed_checkpointing(wrapped, placement("none")):
        assert not any(flags(model))
    assert all(flags(model))
    assert all(isinstance(layer, GradientCheckpointingLayer) for layer in policy.checkpoint_layers(wrapped))


def test_the_loss_forward_prices_a_packable_batch_at_its_real_tokens(model):
    """The priced call is the made call: a packable multi-row batch counts its flattened real tokens (the span
    widths), never the padded numel — a padded-numel regression here would silently flip the 6144x8 point back
    to full checkpointing (its padded estimate, 64.7 GiB at safety 2, does not fit) with every other test green."""
    host = types.SimpleNamespace()
    host._scores_full_logits = True
    host._packable_row_spans = types.MethodType(LogprobScoringMixin._packable_row_spans, host)
    price = types.MethodType(OfflineGRPOTrainer._loss_forward_tokens, host)
    two_rows = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    # Spans [2,6) and [0,5): 9 real tokens against 16 padded.
    assert price(model, two_rows, two_rows, 2) == 9
    # A single row never packs (its own width is its price), and the chunked path prices the padded numel.
    assert price(model, two_rows[:1], two_rows[:1], 2) == 8
    host._scores_full_logits = False
    assert price(model, two_rows, two_rows, 2) == 16
    host._scores_full_logits = True
    # A batch the pack predicate refuses (a hole in a row's mask) falls back to the padded numel too.
    holed = torch.tensor([[0, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    assert price(model, holed, holed, 2) == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
