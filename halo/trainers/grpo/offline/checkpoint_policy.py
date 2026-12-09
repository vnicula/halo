"""Per-batch placement of gradient checkpointing on the offline GRPO train loss: when the batch's saved activations fit
the free device memory the decoder layers run without it, and otherwise today's per-layer checkpointing stands."""

import logging
import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from halo.env import env_float, env_int, env_str
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy, plan_layers
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process
from halo.trainers.activation_memory import estimated_activation_bytes, free_device_bytes

logger = logging.getLogger(__name__)

POLICY_KNOB = "HALO_GRPO_CHECKPOINT_POLICY"
STRIDE_KNOB = "HALO_GRPO_CHECKPOINT_STRIDE"
SAFETY_KNOB = "HALO_GRPO_ACTIVATION_SAFETY"
# ``adaptive`` is the shipped policy: the fit predicate decides per batch. ``layer`` is today's behavior and the
# rollback setting, ``none`` is the upper bound that never checkpoints the train loss, ``stride`` checkpoints layer
# ``i`` iff ``i % k == 0`` (transformers' ``every_n_layers`` rule).
ADAPTIVE, LAYER, NONE, STRIDE = "adaptive", "layer", "none", "stride"
POLICIES = (ADAPTIVE, LAYER, NONE, STRIDE)
DEFAULT_STRIDE = 2
# The estimate prices the tensors a train forward SAVES; the transients a backward adds on top are covered by this
# factor. Measured on the row (grpo-g2-ab): true activations ran 1.57x the estimate at ~3.3k real tokens, so 2.0
# left only ~1.27x of true headroom — 2.5 restores it for smaller hosts and sibling rows. The judged row is
# unaffected: at both its points the estimate times 2.5 (1.8-4.5 and 24-35.5 GiB) still fits the ~131.7 GiB the
# launch log measured free, so engagement is identical and the banked A/B verdict transfers (logs/2026-12-08-grpo-g2-ab-verdict.md).
DEFAULT_SAFETY = 2.5


def _read_policy() -> str:
    """``POLICY_KNOB``, once at import: an unknown value warns and falls back to :data:`ADAPTIVE`."""
    raw = (env_str(POLICY_KNOB, ADAPTIVE) or ADAPTIVE).strip().lower()
    if raw not in POLICIES:
        logger.warning(
            f"Ignoring invalid {POLICY_KNOB}={raw!r} (expected one of {', '.join(POLICIES)}); using {ADAPTIVE}."
        )
        return ADAPTIVE
    return raw


def _read_stride() -> int:
    """``STRIDE_KNOB``, once at import: a stride below 2 is full per-layer checkpointing, so it warns and falls back."""
    stride = env_int(STRIDE_KNOB, DEFAULT_STRIDE)
    if stride < 2:
        logger.warning(f"Ignoring {STRIDE_KNOB}={stride!r} (expected an integer >= 2); using {DEFAULT_STRIDE}.")
        return DEFAULT_STRIDE
    return stride


def _read_safety() -> float:
    """``SAFETY_KNOB``, once at import: a multiplier below 1 would size activations *under* their estimate."""
    safety = env_float(SAFETY_KNOB, DEFAULT_SAFETY)
    if safety < 1.0:
        logger.warning(f"Ignoring {SAFETY_KNOB}={safety!r} (expected a number >= 1.0); using {DEFAULT_SAFETY}.")
        return DEFAULT_SAFETY
    return safety


POLICY = _read_policy()
# The ``stride`` policy's k, distinct from the mode name :data:`STRIDE`.
STRIDE_LAYERS = _read_stride()
SAFETY = _read_safety()


@dataclass(frozen=True)
class Placement:
    """The checkpointing decision for one train loss forward, with the sizing numbers behind it."""

    mode: str
    tokens: int
    estimated_bytes: int
    free_bytes: int | None

    @property
    def checkpoints(self) -> bool:
        return self.mode in (LAYER, STRIDE)


def decide_placement(tokens: int, model, dtype, device) -> Placement:
    """This batch's placement: the knob's mode, or under ``adaptive`` the fit verdict against the free device memory.

    ``model`` is :func:`placement_target`'s model, so the estimate is priced against the config that owns the decoder
    stack (a composite's text tower config, not the aggregate). The estimate is a per-token worst case, so ``fits`` is
    a conservative test: a batch the predicate refuses keeps today's full per-layer checkpointing, which is the memory
    profile the row's config was measured at.
    """
    estimated = estimated_activation_bytes(decoder_config(model), tokens, dtype)
    free = free_device_bytes(device)
    if POLICY in (LAYER, NONE, STRIDE):
        return Placement(POLICY, tokens, estimated, free)
    fits = free is None or estimated * SAFETY <= free
    return Placement(NONE if fits else LAYER, tokens, estimated, free)


_LAYERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def checkpoint_layers(model) -> list:
    """The model's text decoder layers, resolved once per model; empty when they are unreachable or are not
    ``GradientCheckpointingLayer``, which leaves today's behavior in place rather than guessing at a placement."""
    layers = _LAYERS.get(model)
    if layers is None:
        layers = _LAYERS[model] = plan_layers(model)
    return layers


def decoder_config(model):
    """The config of the module that owns the decoder stack. A multimodal composite answers its text tower's config:
    transformers refuses the aggregate's global per-layer attributes (``num_hidden_layers`` and friends)."""
    backbone = backbone_with_layers(base_transformers_model(model))
    return getattr(backbone, "config", None) if backbone is not None else None


def placement_target(accelerator, model):
    """The unwrapped model this policy may place checkpointing on, or ``None`` where today's flags must stand: no torch
    module to set (a probe stub), a model outside a train-mode forward (eval, reference scoring), no config, or no text
    decoder stack of ``GradientCheckpointingLayer``. Asked before the loss forward, so nothing here may raise."""
    unwrap = getattr(accelerator, "unwrap_model", None)
    unwrapped = unwrap(model) if unwrap is not None else model
    if not isinstance(unwrapped, torch.nn.Module) or not getattr(unwrapped, "training", False):
        return None
    if decoder_config(unwrapped) is None or not checkpoint_layers(unwrapped):
        return None
    return unwrapped


@contextmanager
def placed_checkpointing(model, placement: Placement):
    """Set the decoder layers' checkpointing flags for one forward and restore them after it.

    Restoring, rather than leaving the flags where the last batch put them, keeps the model exactly as the config, the
    run's ``gradient_checkpointing_plan`` or another trainer left it, so this call's policy cannot leak past it.
    """
    layers = checkpoint_layers(model) if placement.mode != LAYER else []
    if not layers:
        yield
        return
    previous = [layer.gradient_checkpointing for layer in layers]
    try:
        if placement.mode == NONE:
            for layer in layers:
                layer.gradient_checkpointing = False
        else:
            apply_checkpointing_policy(model, STRIDE_LAYERS)
        yield
    finally:
        for layer, flag in zip(layers, previous, strict=True):
            layer.gradient_checkpointing = flag


_reported: str | None = None


def report_placement(placement: Placement) -> None:
    """Log the decision once per process on the global main rank, and again only when it flips a mode already logged.

    A steady run prints one line; the second one exists so a batch whose estimate stopped fitting (a longer row, less
    free memory) is visible instead of the run silently reverting to full checkpointing.
    """
    global _reported
    if not is_global_main_process() or placement.mode == _reported:
        return
    first, _reported = _reported is None, placement.mode
    gib = 1024**3
    headroom = (
        "free memory unknown: non-CUDA device, the predicate fits"
        if placement.free_bytes is None
        else f"{placement.free_bytes / gib:.1f} GiB free"
    )
    flip = "" if first else "flipped to "
    logger.info(
        f"Checkpoint policy: {flip}{placement.mode} for {placement.tokens} tokens "
        f"(est {placement.estimated_bytes / gib:.1f} GiB, {headroom})"
    )
