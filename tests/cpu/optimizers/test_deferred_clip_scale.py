"""The EP and single-device clips hand their coefficient to the optimizer only when it steps exactly the clipped
parameters that hold gradients; anything else keeps the in-place gradient scaling."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient
from halo.trainers.parallelism.mode_setup import ModeSetupMixin

MAX_NORM = 0.5


def _params(n: int) -> list[nn.Parameter]:
    params = [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(n)]
    for p in params:
        p.grad = torch.ones_like(p)
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _target(trainer, params):
    return GradientClippingMixin._grad_scale_deferring_optimizer(trainer, params)


class _RecordingOptimizer(torch.optim.Optimizer):
    """Records the coefficient it is handed instead of stepping; it owns every clipped parameter."""

    def __init__(self, params):
        super().__init__(params, {})
        self.deferred: list[torch.Tensor] = []

    def defer_grad_scale(self, scale) -> None:
        self.deferred.append(scale)


class _SingleDeviceTrainer(ModeSetupMixin, GradientClippingMixin):
    """One rank, no device mesh, no FSDP wrapper: the plain single-device launch's mode ladder. With
    ``accelerate_managed`` it is a single-process ``accelerate launch`` instead, which owns the wrap and wraps nothing."""

    def __init__(self, optimizer, *, accelerate_managed: bool = False):
        self.optimizer = optimizer
        self.model = nn.Linear(4, 4)
        self.accelerator = SimpleNamespace(clip_grad_norm_=None, state=SimpleNamespace(fsdp_plugin=None))
        self.parallelism_config = SimpleNamespace(
            is_pp_mode=False,
            is_tp_mode=False,
            is_cp_mode=False,
            has_ep_group=False,
            stage_world_size=1,
            needs_ep_layers=False,
        )
        self._accelerate_manages_wrap = accelerate_managed
        self._accelerate_manages_fsdp = False
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._ep_config = None
        self._pp_chain_group = None
        self._wrap_for_parallel_mode()

    def _ep_layers(self) -> list:
        return []

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return set()

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()


def _rand_params(n: int = 3, dtype: torch.dtype = torch.float32, seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for _ in range(n)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(dtype)  # Well past MAX_NORM.
    return params


def _assert_within_one_ulp(got: torch.Tensor, want: torch.Tensor) -> None:
    """One ulp of the largest element in ``want``'s dtype: the deferred path may differ by rounding noise alone."""
    torch.testing.assert_close(got, want, rtol=0, atol=torch.finfo(want.dtype).eps * want.abs().max().item())


def test_adamw_bf16_owning_every_param_takes_the_scale():
    params = _params(3)
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params) is optimizer
    assert _target(SimpleNamespace(optimizer=SimpleNamespace(optimizer=optimizer)), params) is optimizer


def test_a_clipped_param_outside_the_optimizer_keeps_in_place_scaling():
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is None


def test_an_optimizer_stepping_unclipped_grads_keeps_in_place_scaling():
    # The step would scale params[2] although the clip did not select it.
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params))), params[:2]) is None


def test_unclipped_optimizer_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params[:2]) is optimizer


def test_an_optimizer_without_deferral_keeps_in_place_scaling():
    params = _params(2)
    assert _target(SimpleNamespace(optimizer=torch.optim.AdamW(params)), params) is None
    assert _target(SimpleNamespace(optimizer=None), params) is None


def test_a_group_added_after_the_first_clip_is_weighed_too():
    """The fused step would scale a gradient the clip never measured."""
    params = _params(2)
    optimizer = AdamWBF16(_named(params[:1]))
    trainer = SimpleNamespace(optimizer=optimizer)
    assert _target(trainer, params[:1]) is optimizer
    optimizer.add_param_group({"params": _named(params)[1:]})
    assert _target(trainer, params[:1]) is None
    assert _target(trainer, params) is optimizer


def test_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is not None


def test_a_single_device_clip_hands_its_coefficient_to_the_optimizer():
    """The mode ladder installs the deferring clip, and no ``_foreach_mul_`` pass touches the gradients."""
    params = _rand_params()
    grads_before = [p.grad.clone() for p in params]
    optimizer = _RecordingOptimizer(params)
    trainer = _SingleDeviceTrainer(SimpleNamespace(optimizer=optimizer))  # accelerate's wrapper

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    (coefficient,) = optimizer.deferred
    assert coefficient.item() < 1.0  # Premise: a coefficient that would move the gradients.
    torch.testing.assert_close(coefficient, clip_coefficient(MAX_NORM, norm))
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before), "the single-device clip must not take a second pass over the grads"


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_a_single_device_step_matches_clip_then_step(dtype):
    """The coefficient lands inside the fused step, rounding as ``grad.mul_(scale)`` would."""
    params = _rand_params(dtype=dtype)
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _SingleDeviceTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)
    optimizer.step()

    reference = AdamWBF16(_named(_rand_params(dtype=dtype)), lr=1e-2)
    for p in reference.param_groups[0]["params"]:
        p.grad.mul_(clip_coefficient(MAX_NORM, norm))
    reference.step()
    for p, want in zip(params, reference.param_groups[0]["params"], strict=True):
        _assert_within_one_ulp(p.detach(), want.detach())
        # A first Adam step is nearly scale-invariant (``m / sqrt(v)``), so the moment shows the scale applied.
        _assert_within_one_ulp(optimizer.state[p]["exp_avg"], reference.state[want]["exp_avg"])


@pytest.mark.parametrize("max_norm", (0.0, None), ids=("zero", "unset"))
def test_a_disabled_single_device_clip_leaves_the_gradients_alone_and_returns_the_norm(max_norm):
    params = _rand_params()
    grads_before = [p.grad.clone() for p in params]
    optimizer = _RecordingOptimizer(params)
    trainer = _SingleDeviceTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, max_norm)

    assert optimizer.deferred == []
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before)
    expected = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )
    torch.testing.assert_close(norm, expected, rtol=1e-6, atol=0)


def test_a_zero_norm_leaves_the_gradients_alone():
    params = _rand_params()
    for p in params:
        p.grad.zero_()
    optimizer = _RecordingOptimizer(params)
    trainer = _SingleDeviceTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert norm.item() == 0.0
    (coefficient,) = optimizer.deferred
    assert coefficient.item() == 1.0


def test_a_nan_norm_leaves_the_gradients_alone():
    params = _rand_params()
    params[0].grad[0, 0] = float("nan")
    grads_before = [p.grad.clone() for p in params]
    optimizer = _RecordingOptimizer(params)
    trainer = _SingleDeviceTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert norm.isnan()
    (coefficient,) = optimizer.deferred
    assert coefficient.item() == 1.0
    for p, before in zip(params, grads_before, strict=True):
        torch.testing.assert_close(p.grad, before, rtol=0, atol=0, equal_nan=True)


def test_a_single_device_clip_scales_in_place_when_the_optimizer_cannot_defer():
    """No ``defer_grad_scale``: the old two-pass scale must still run, never leave grads unclipped."""
    params = _rand_params()
    grads_before = [p.grad.clone() for p in params]
    trainer = _SingleDeviceTrainer(torch.optim.SGD(params, lr=1e-2))

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, before in zip(params, grads_before, strict=True):
        torch.testing.assert_close(p.grad, before * coefficient, rtol=0, atol=0)


def test_a_single_device_clip_scales_in_place_when_the_step_covers_other_params():
    """The clip selected a parameter the step would not scale, so the deferral is refused and the pass runs."""
    params = _rand_params()
    grads_before = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params[:2]))
    trainer = _SingleDeviceTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert optimizer._grad_scale is None
    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, before in zip(params, grads_before, strict=True):
        torch.testing.assert_close(p.grad, before * coefficient, rtol=0, atol=0)


@pytest.mark.parametrize("accelerate_managed", (False, True), ids=("bare", "accelerate"))
def test_both_single_device_ladders_install_and_name_the_mode(accelerate_managed, caplog):
    """Both sites install the same clip and report it once: the bare ladder's ``else`` and accelerate's single-process
    arm. One log line per process, the same text, or the two paths drift apart again."""
    with caplog.at_level(logging.INFO, logger="halo.trainers.parallelism.mode_setup"):
        trainer = _SingleDeviceTrainer(
            SimpleNamespace(optimizer=_RecordingOptimizer(_params(2))), accelerate_managed=accelerate_managed
        )

    assert trainer.accelerator.clip_grad_norm_ is not None, "no clip installed"
    reported = [
        record.getMessage() for record in caplog.records if "single device mode configured" in record.getMessage()
    ]
    assert reported == ["✓ single device mode configured"], reported


@pytest.mark.parametrize("deferring", (True, False), ids=("deferred", "in-place"))
def test_the_clip_reports_which_branch_it_took_once(deferring, caplog):
    """The mode line says a clip was installed; this one says which branch it took at clip time, once per process, so
    a run can be read for "the fast path engaged" instead of inferring it from timings."""
    params = _rand_params()
    optimizer = _RecordingOptimizer(params) if deferring else AdamWBF16(_named(params[:2]))
    trainer = _SingleDeviceTrainer(optimizer)

    with caplog.at_level(logging.INFO, logger="halo.trainers.parallelism.grad_clipping"):
        trainer.accelerator.clip_grad_norm_(params, MAX_NORM)
        trainer.accelerator.clip_grad_norm_(params, MAX_NORM)  # A second step must not repeat the line.

    reported = [
        record.getMessage() for record in caplog.records if "Gradient clip (single-device)" in record.getMessage()
    ]
    assert len(reported) == 1, reported
    assert ("deferred to _RecordingOptimizer" in reported[0]) is deferring, reported


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
