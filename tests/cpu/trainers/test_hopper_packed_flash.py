#!/usr/bin/env python
"""The packed offline-GRPO loss forward's forced-varlen arm: the implementation a packed call may force on a model
whose own level resolved a dense attention, the scope that holds it through the forward and each checkpointed
layer's recompute, and the gate that leaves every other path exactly where it was. No flash build exists on the
gate's CPU host, so every probe is mocked and the forward itself always runs SDPA."""

import logging
import types

import pytest
import torch

from halo.models.attention import scoped_flash
from halo.trainers.grpo import logprob_scoring
from tests.cpu.trainers.test_offline_grpo_packed_loss_forward import (
    _COMPLETIONS,
    _MODE_LINE,
    _PROMPTS,
    _batch,
    _host,
    _tiny_qwen3,
)

_FORCED_FA3 = "Packed loss forward forced to flash_attention_3 (model-level sdpa)"
_REFUSALS = (
    "attention_reads_row_positions",
    "has_head_dim_beyond_flash",
    "has_attention_logit_softcap",
    "uses_gpt_oss_sinks",
    "remote_code_flash_loses_window",
    "config_declares_multimodality",
)
_ALL_IMPLS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})


@pytest.fixture(autouse=True)
def _cold_probe():
    """The build probe is cached per process; each test starts from an unprobed host."""
    scoped_flash._build_imports.cache_clear()
    yield
    scoped_flash._build_imports.cache_clear()


def _probe(monkeypatch, *, importable, preferred="flash_attention_3"):
    """Only ``importable`` answers ``_flash_build_imports``, and the architecture prefers ``preferred``."""
    monkeypatch.setattr(scoped_flash, "_flash_build_imports", lambda attn_impl: attn_impl in importable)
    monkeypatch.setattr(scoped_flash, "preferred_flash_impl", lambda: preferred)
    scoped_flash._build_imports.cache_clear()


def _backbone_calls(monkeypatch, model) -> list[tuple[tuple[int, ...], bool]]:
    """Each shape the decoder is handed, and whether it was forwarded without an attention mask (packed)."""
    calls = []
    forward = model.model.forward

    def recording(*args, **kwargs):
        calls.append((tuple(kwargs["input_ids"].shape), kwargs.get("attention_mask") is None))
        return forward(*args, **kwargs)

    monkeypatch.setattr(model.model, "forward", recording)
    return calls


def _record_impl_at_pack(monkeypatch, host, model_level: str) -> list:
    """The config's ``_attn_implementation`` at the instant the packed forward starts. The forward itself then runs on
    the model's own implementation: this host has no flash build, so the test pins the scope's window, not a kernel."""
    seen = []
    impl = host._packed_loss_logps_impl

    def recording(unwrapped_model, *args):
        seen.append(unwrapped_model.config._attn_implementation)
        unwrapped_model.config._attn_implementation = model_level
        return impl(unwrapped_model, *args)

    monkeypatch.setattr(host, "_packed_loss_logps_impl", recording)
    return seen


def _fa4(monkeypatch, *, row_positions: bool = False):
    """A model whose selectors answer FA4, the attention a Blackwell host's loader picks."""
    monkeypatch.setattr(logprob_scoring, "effective_attn_implementation", lambda config: "flash_attention_4")
    monkeypatch.setattr(scoped_flash, "effective_attn_implementation", lambda config: "flash_attention_4")
    monkeypatch.setattr(logprob_scoring, "attention_reads_row_positions", lambda config: row_positions)
    monkeypatch.setattr(scoped_flash, "attention_reads_row_positions", lambda config: row_positions)
    return _tiny_qwen3()


def _quiet_reports(monkeypatch) -> None:
    monkeypatch.setattr(logprob_scoring, "_packed_loss_forward_reported", False)
    monkeypatch.setattr(logprob_scoring, "_reported_forced_pack", False)
    monkeypatch.setattr(logprob_scoring, "_reported_fa4_pack", False)


def _lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _pass_through(function, *args, **kwargs):
    """A stand-in for a layer's checkpoint function: it calls the wrapped body, as ``torch.utils.checkpoint`` does."""
    return function(*args, **kwargs)


def test_the_model_level_already_on_fa4_packs_without_forcing_anything(monkeypatch):
    """Today's arm: an FA4 host never probes a build and never enters the scope."""
    model = _fa4(monkeypatch)
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", True)
    monkeypatch.setattr(
        logprob_scoring,
        "resolve_packed_flash_impl",
        lambda *args, **kwargs: pytest.fail("an FA4 model has nothing to force"),
    )
    monkeypatch.setattr(scoped_flash, "_flash_build_imports", lambda impl: pytest.fail("no probe on the FA4 arm"))
    calls = _backbone_calls(monkeypatch, model)
    logps = host._get_per_token_logps(model, ids, mask, keep)
    assert logps.shape == (len(_PROMPTS), keep)
    assert calls == [((1, int(mask.sum())), True)], f"the FA4 arm must pack: {calls}"


def test_a_sdpa_model_packs_on_the_forced_flash_build_and_is_restored(monkeypatch, caplog):
    """A Hopper run's model level: SDPA on the config, FA3 importable. The packed call sees FA3 and the config is back
    on SDPA (the same object, the same label) once the call returns."""
    _probe(monkeypatch, importable={"flash_attention_3"})
    _quiet_reports(monkeypatch)
    model = _tiny_qwen3()
    host = _host(model)
    config = model.config
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    seen = _record_impl_at_pack(monkeypatch, host, "sdpa")
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        logps = host._get_per_token_logps(model, ids, mask, keep)
    assert seen == ["flash_attention_3"], "the packed forward must start with the config on the forced build"
    assert config is model.config and config._attn_implementation == "sdpa", "the model level must be restored"
    assert logps.shape == (len(_PROMPTS), keep)
    lines = _lines(caplog)
    assert lines.count(_FORCED_FA3) == 1, lines
    assert any(line.startswith(_MODE_LINE) for line in lines), "the token line must still be written"


def test_the_forced_line_is_written_once_per_process(monkeypatch, caplog):
    _probe(monkeypatch, importable={"flash_attention_3"})
    _quiet_reports(monkeypatch)
    model = _tiny_qwen3()
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    _record_impl_at_pack(monkeypatch, host, "sdpa")
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        host._get_per_token_logps(model, ids, mask, keep)
        host._get_per_token_logps(model, ids, mask, keep)
    lines = _lines(caplog)
    assert lines.count(_FORCED_FA3) == 1, lines
    assert sum(line.startswith(_MODE_LINE) for line in lines) == 1


def test_an_unimportable_flash_build_packs_on_the_models_own_attention(monkeypatch, caplog):
    """No build answers: the pack keeps the attention the model resolved, which is the path this row ran before the
    forced arm existed (nothing is forced, nothing is refused)."""
    _probe(monkeypatch, importable=set())
    _quiet_reports(monkeypatch)
    model = _tiny_qwen3()
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    seen = _record_impl_at_pack(monkeypatch, host, "sdpa")
    with caplog.at_level(logging.INFO, logger=logprob_scoring.__name__):
        logps = host._get_per_token_logps(model, ids, mask, keep)
    assert seen == ["sdpa"]
    assert model.config._attn_implementation == "sdpa"
    assert logps.shape == (len(_PROMPTS), keep)
    assert not [line for line in _lines(caplog) if "forced to" in line]


def test_the_knob_off_refuses_the_pack_on_every_arm(monkeypatch):
    """``HALO_GRPO_PACK_FA4=off`` is the master rollback: no packing on an FA4 host and none on a forced-varlen one."""
    _probe(monkeypatch, importable=_ALL_IMPLS)
    monkeypatch.setattr(logprob_scoring, "PACK_FA4", False)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    for model in (_tiny_qwen3(), _fa4(monkeypatch)):
        host, calls = _host(model), _backbone_calls(monkeypatch, model)
        assert host._packable_row_spans(model, mask, keep) is None
        assert host._packed_loss_logps(model, ids, mask, keep) is None
        host._get_per_token_logps(model, ids, mask, keep)
        assert len(calls) == 1 and not calls[0][1], f"the knob off must keep the padded forward: {calls}"


def test_a_single_row_takes_the_per_row_path_whatever_the_build(monkeypatch):
    """The x1 point: one row never packs, so no probe is consulted and nothing is forced."""
    monkeypatch.setattr(scoped_flash, "_flash_build_imports", lambda impl: pytest.fail("a single row probes nothing"))
    ids, mask, keep, _ = _batch([4], [3])
    mask = torch.cat([torch.zeros(1, 2, dtype=mask.dtype), mask], dim=1)
    ids = torch.cat([torch.zeros(1, 2, dtype=ids.dtype), ids], dim=1)
    model = _tiny_qwen3()
    host, calls = _host(model), _backbone_calls(monkeypatch, model)
    logps = host._get_per_token_logps(model, ids, mask, keep)
    assert host._packable_row_spans(model, mask, keep) is None
    assert calls == [(tuple(ids.shape), False)], f"a single row must keep the padded forward: {calls}"
    assert logps.shape == (1, keep)


def test_a_row_position_family_stays_per_row_even_on_a_forced_arm(monkeypatch):
    _probe(monkeypatch, importable=_ALL_IMPLS)
    model = _fa4(monkeypatch, row_positions=True)
    host = _host(model)
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    assert host._packable_row_spans(model, mask, keep) is None


def test_an_exception_inside_the_scope_restores_every_config_and_func():
    model = _tiny_qwen3()
    config = model.config
    layer = model.model.layers[0]
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = _pass_through
    with pytest.raises(RuntimeError, match="boom"):
        with scoped_flash.scoped_packed_flash_attention(model, "flash_attention_3"):
            assert config._attn_implementation == "flash_attention_3"
            assert layer._gradient_checkpointing_func is not _pass_through
            raise RuntimeError("boom")
    assert config is model.config and config._attn_implementation == "sdpa"
    assert layer._gradient_checkpointing_func is _pass_through


def test_every_config_level_is_set_and_each_restored_exactly():
    """A composite records the label on the root and its text tower; both are set, both come back to their own value."""
    text = types.SimpleNamespace(_attn_implementation="sdpa")
    root = types.SimpleNamespace(_attn_implementation="sdpa", get_text_config=lambda: text)
    model = torch.nn.Module()
    model.config = root
    with scoped_flash.scoped_packed_flash_attention(model, "flash_attention_3"):
        assert root._attn_implementation == "flash_attention_3"
        assert text._attn_implementation == "flash_attention_3"
    assert root._attn_implementation == "sdpa"
    assert text._attn_implementation == "sdpa"
    assert root.get_text_config() is text


def test_a_checkpointed_layer_refuses_its_recompute_and_a_plain_layer_is_never_wrapped():
    model = _tiny_qwen3()
    config = model.config
    checkpointed, plain = model.model.layers[0], model.model.layers[1]
    seen = []

    def body():
        seen.append(config._attn_implementation)
        return "recomputed"

    checkpointed.gradient_checkpointing = True
    checkpointed._gradient_checkpointing_func = _pass_through
    plain.gradient_checkpointing = False
    plain._gradient_checkpointing_func = _pass_through
    with scoped_flash.scoped_packed_flash_attention(model, "flash_attention_3"):
        wrapped = checkpointed._gradient_checkpointing_func
        assert wrapped is not _pass_through and wrapped._packed_flash_forced
        assert plain._gradient_checkpointing_func is _pass_through, "a layer outside the checkpoint is never wrapped"
        assert wrapped(body) == "recomputed"
        assert seen == ["flash_attention_3"], "the forward's body must run on the forced build"
        assert config._attn_implementation == "flash_attention_3", "the call's own restore leaves the scope's label"
    assert checkpointed._gradient_checkpointing_func is _pass_through
    assert config is model.config and config._attn_implementation == "sdpa"
    # The recompute during backward re-invokes the callable the checkpoint kept, after the scope exited: it still
    # runs the body on the forced build and leaves the model level where it found it.
    assert wrapped(body) == "recomputed"
    assert seen[-1] == "flash_attention_3", "a recompute outside the scope must re-force the build"
    assert config._attn_implementation == "sdpa"


def test_a_model_already_on_the_forced_build_is_a_no_op():
    model = _tiny_qwen3()
    model.config._attn_implementation = "flash_attention_3"
    layer = model.model.layers[0]
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = _pass_through
    with scoped_flash.scoped_packed_flash_attention(model, "flash_attention_3"):
        assert layer._gradient_checkpointing_func is _pass_through
        assert model.config._attn_implementation == "flash_attention_3"
    assert layer._gradient_checkpointing_func is _pass_through


def test_the_resolution_order_is_requested_then_preferred_then_flash_attention_2(monkeypatch):
    model = _tiny_qwen3()
    _probe(monkeypatch, importable={"flash_attention_2"})
    assert scoped_flash.resolve_packed_flash_impl(model) == "flash_attention_2"
    _probe(monkeypatch, importable={"flash_attention_3", "flash_attention_2"})
    assert scoped_flash.resolve_packed_flash_impl(model) == "flash_attention_3"
    _probe(monkeypatch, importable={"flash_attention_4", "flash_attention_3"})
    assert scoped_flash.resolve_packed_flash_impl(model) == "flash_attention_3", "the architecture's pick wins"
    _probe(monkeypatch, importable={"flash_attention_2", "flash_attention_3"})
    assert scoped_flash.resolve_packed_flash_impl(model, "flash_attention_2") == "flash_attention_2"
    _probe(monkeypatch, importable={"flash_attention_3"})
    assert scoped_flash.resolve_packed_flash_impl(model, "flash_attention_2") == "flash_attention_3", (
        "a dead request falls through to the architecture's pick"
    )


def test_a_model_already_on_a_varlen_flash_has_nothing_to_force(monkeypatch):
    _probe(monkeypatch, importable=_ALL_IMPLS)
    monkeypatch.setattr(scoped_flash, "effective_attn_implementation", lambda config: "flash_attention_4")
    monkeypatch.setattr(scoped_flash, "_flash_build_imports", lambda impl: pytest.fail("nothing to probe"))
    assert scoped_flash.resolve_packed_flash_impl(_tiny_qwen3()) is None


@pytest.mark.parametrize("predicate", _REFUSALS)
def test_a_disqualifying_model_property_refuses_the_force(monkeypatch, predicate):
    _probe(monkeypatch, importable=_ALL_IMPLS)
    monkeypatch.setattr(scoped_flash, predicate, lambda config: True)
    assert scoped_flash.resolve_packed_flash_impl(_tiny_qwen3()) is None


def test_a_model_training_with_attention_dropout_keeps_its_own_attention(monkeypatch):
    """The varlen flash kernels FA3 and FA4 drop attention dropout, so a forced call would silently change a dropout
    model's training."""
    model = _tiny_qwen3()
    model.config.attention_dropout = 0.1
    _probe(monkeypatch, importable=_ALL_IMPLS)
    assert scoped_flash.resolve_packed_flash_impl(model) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
