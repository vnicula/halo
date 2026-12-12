#!/usr/bin/env python
"""The offline GRPO trainer's step orchestration: the pack's span table built once per step and handed to the scoring
call, the armed-table agreement check that must not become a host read, and the two init-time instrument wirings —
the host-identity line and the phase timers behind ``HALO_GRPO_PHASE_TIMING``."""

import logging
import types

import pytest
import torch

from halo.callbacks.phase_timer_callback import MICRO_STEP_END, PhaseTimerCallback
from halo.diagnostics.phase_timers import Phase
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.offline import trainer as offline_trainer
from halo.trainers.grpo.offline.trainer import PHASE_TIMING_KNOB, OfflineGRPOTrainer
from halo.trainers.grpo.phase_timing import PHASE_TIME_PREFIX
from tests.cpu.trainers.test_offline_grpo_packed_loss_forward import (
    _COMPLETIONS,
    _PROMPTS,
    _backbone_calls,
    _batch,
    _dapo_loss,
    _host,
    _tiny_qwen3,
)


def _step(host, model, ids, mask, keep):
    """One loss forward as ``_compute_loss_inner`` runs it: the placement's block, then the scoring call inside it."""
    with host._loss_forward_checkpointing(model, ids, mask, keep):
        return host._get_per_token_logps(model, ids, mask, keep)


def _refuse_host_read(name: str):
    def refuse(self, *args, **kwargs):
        raise AssertionError(f"a {tuple(self.shape)} tensor called .{name}() mid-step")

    return refuse


def _zero_loss(model, inputs, normalizer=None):
    """The loss body the phase-timer probe replaces: only the span around ``compute_loss`` is under test."""
    return torch.zeros((), requires_grad=True)


def _timer_host() -> OfflineGRPOTrainer:
    """A stub with only the wirings' dependencies: the callback registry and a training model."""
    host = object.__new__(OfflineGRPOTrainer)
    host.model = types.SimpleNamespace(training=True)
    host.callbacks = []
    host.add_callback = host.callbacks.append
    return host


def test_a_train_step_builds_the_span_table_once_and_the_scoring_call_reads_it(monkeypatch):
    """The placement prices the batch off one table and the loss forward scores off that same object: a second build
    is a second device-to-host copy, which drains the queued work on the step's critical path."""
    ids, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    host = _host(model)
    calls = _backbone_calls(monkeypatch, model)
    builds, host_reads, handed = [], [], []
    build, copy = logprob_scoring.row_spans_on_device, torch.Tensor.cpu
    spans_for = type(host)._row_spans_for

    def counting_build(*args, **kwargs):
        builds.append(1)
        return build(*args, **kwargs)

    def counting_copy(self, *args, **kwargs):
        host_reads.append(tuple(self.shape))
        return copy(self, *args, **kwargs)

    def recording(self, attention_mask, logits_to_keep):
        handed.append(self._given_row_spans)
        return spans_for(self, attention_mask, logits_to_keep)

    monkeypatch.setattr(logprob_scoring, "row_spans_on_device", counting_build)
    monkeypatch.setattr(torch.Tensor, "cpu", counting_copy)
    # Bound on the instance: a reload of the module in a sibling test rebinds the class, not this host's MRO.
    host._row_spans_for = types.MethodType(recording, host)
    logps = _step(host, model, ids, mask, keep)

    assert calls == [((1, int(mask.sum())), True)], f"the step must pack the batch into one varlen call: {calls}"
    assert logps.shape == (len(_PROMPTS), keep)
    assert len(builds) == 1, f"the span table was built {len(builds)} times in one step"
    # The step's other device copy is the packed rows' segment kwargs (``segment_markers``), untouched here; the
    # table's own copy is what the duplicate build used to take twice.
    table_copy = (len(_PROMPTS), int(logprob_scoring.RowSpan.MALFORMED) + 1)
    assert [shape for shape in host_reads if shape == table_copy] == [table_copy], (
        f"the step copied the span table {host_reads.count(table_copy)} times: {host_reads}"
    )
    assert handed and all(spans is handed[0] and spans is not None for spans in handed), handed


def test_the_threaded_table_scores_the_same_logps_and_loss_as_the_call_that_builds_its_own():
    """Refactoring the build's owner may not move a number: the two paths run the same pack over the same spans."""
    ids, mask, keep, completion_mask = _batch(_PROMPTS, _COMPLETIONS)
    model = _tiny_qwen3()
    host = _host(model)
    threaded = _step(host, model, ids, mask, keep)
    rebuilt = host._get_per_token_logps(model, ids, mask, keep)
    assert threaded.shape == rebuilt.shape
    assert torch.equal(threaded, rebuilt)
    assert _dapo_loss(host, threaded, completion_mask) == _dapo_loss(host, rebuilt, completion_mask)


def test_the_armed_table_check_never_reads_the_host(monkeypatch):
    """A stashed table is checked against the mask the forward reads by a device-side compare: reading the tally per
    micro-batch would drain the queue on the step's critical path."""
    _, mask, keep, _ = _batch(_PROMPTS, _COMPLETIONS)
    host = _host(_tiny_qwen3())
    table = logprob_scoring.row_spans_on_device(mask, keep)[:, logprob_scoring.STASHED_COLUMNS].contiguous()
    host._armed_row_spans, host._row_span_mismatches = table, None
    for name in ("cpu", "item"):
        monkeypatch.setattr(torch.Tensor, name, _refuse_host_read(name))

    spans, completions = host._row_spans_for(mask, keep)
    tally = host._row_span_mismatches
    monkeypatch.undo()

    assert tally is not None and isinstance(tally, torch.Tensor), "the tally left the device"
    assert not tally.any().item()
    assert spans == list(zip(table[:, 0].tolist(), table[:, 1].tolist(), strict=True))
    assert completions == table[:, 2].tolist()


def test_the_phase_timers_stay_off_without_the_knob(monkeypatch):
    monkeypatch.delenv(PHASE_TIMING_KNOB, raising=False)
    host = _timer_host()
    host._wire_phase_timers()

    assert host._phase_timers.enabled is False
    assert host.callbacks == []
    with host._phase_timers.span(Phase.MICRO_STEP):
        pass
    host._phase_timers.finish_step()
    assert host._phase_timers.drain() == {}


def test_the_knob_arms_the_offline_step_timers(monkeypatch):
    monkeypatch.setenv(PHASE_TIMING_KNOB, "1")
    host = _timer_host()
    host._wire_phase_timers()

    assert host._phase_timers.enabled is True
    assert len(host.callbacks) == 1 and isinstance(host.callbacks[0], PhaseTimerCallback)
    with host._phase_timers.span(Phase.MICRO_STEP):
        pass
    host._phase_timers.checkpoint(MICRO_STEP_END)
    host._phase_timers.finish_step()
    assert f"{PHASE_TIME_PREFIX}{Phase.MICRO_STEP}_s" in host._reduce_phase_times()


def test_compute_loss_is_timed_as_the_loss_forward_phase(monkeypatch):
    """The span that prices the step's loss forward wraps the offline trainer's own ``compute_loss``, which never
    routes through the mixin's ``_compute_loss`` seam."""
    monkeypatch.setenv(PHASE_TIMING_KNOB, "1")
    host = _timer_host()
    host._wire_phase_timers()
    host.accelerator = types.SimpleNamespace(device=torch.device("cpu"))
    host._peft_has_been_casted_to_bf16 = False
    host._compute_loss_inner = _zero_loss

    with host._phase_timers.span(Phase.MICRO_STEP):
        host.compute_loss(host.model, {})
    host._phase_timers.finish_step()

    assert Phase.LOSS_FORWARD in host._phase_timers.drain()


def test_the_host_identity_line_names_the_cpu_once_on_the_main_rank(monkeypatch, caplog):
    monkeypatch.setattr(offline_trainer, "is_global_main_process", lambda: True)
    monkeypatch.setattr(offline_trainer, "_host_identity", lambda: "test-processor / Test CPU")
    host = _timer_host()
    with caplog.at_level(logging.INFO, logger=offline_trainer.__name__):
        host._log_host_identity()
    assert [record.getMessage() for record in caplog.records] == ["Host: test-processor / Test CPU"]

    caplog.clear()
    monkeypatch.setattr(offline_trainer, "is_global_main_process", lambda: False)
    host._log_host_identity()
    assert not caplog.records


def test_the_host_identity_is_never_empty():
    """``platform.processor()`` is blank on many hosts and ``/proc/cpuinfo`` is absent off Linux: the line must name
    something either way."""
    assert offline_trainer._host_identity().strip()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
