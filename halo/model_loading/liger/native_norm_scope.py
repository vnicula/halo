"""The train loss forward's decoder body norms on torch's fused RMSNorm, scoping out Liger's per-call dispatch.

The per-head ``q_norm``/``k_norm`` stay on Liger (torch's kernel is slower at their many narrow rows); the
scope's contextmanager states the swap's reach, exactness and restore."""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm

from halo.env import env_flag
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

NATIVE_BODY_NORM_KNOB = "HALO_NATIVE_BODY_NORMS"


def _read_knob() -> bool:
    """``NATIVE_BODY_NORM_KNOB`` once at import: the swap is on unless the run turns it off."""
    return env_flag(NATIVE_BODY_NORM_KNOB, True)


NATIVE_BODY_NORMS = _read_knob()

_LAYER_NORM_ATTRIBUTES = ("input_layernorm", "post_attention_layernorm")


def _has_hooks(module: torch.nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _swappable(norm: torch.nn.Module | None) -> bool:
    """A llama-cast LigerRMSNorm the fused kernel expresses exactly: affine, offset 0, unrowed, unhooked."""
    return (
        isinstance(norm, LigerRMSNorm)
        and type(norm.weight) is torch.nn.Parameter
        and float(norm.offset) == 0.0
        and norm.casting_mode == "llama"
        and norm.row_mode is None
        and not _has_hooks(norm)
    )


def _body_norms(model: torch.nn.Module) -> list[torch.nn.Module]:
    """The decoder's per-layer and final body norms, the attributes Liger fills on every family here."""
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        return []
    norms = [
        norm
        for layer in decoder_layers(backbone)
        for norm in (getattr(layer, name, None) for name in _LAYER_NORM_ATTRIBUTES)
        if _swappable(norm)
    ]
    final = getattr(backbone, "norm", None)
    return [*norms, final] if _swappable(final) else norms


_reported = False


def _report(count: int) -> None:
    """Once per process, on the main rank: the swap's reach, so a launch log carries its own engagement line."""
    global _reported
    if _reported or not is_global_main_process():
        return
    _reported = True
    logger.info(f"Native body norms: {count} LigerRMSNorm decoder norms through torch's fused RMSNorm")


@contextmanager
def scoped_native_body_norms(model: torch.nn.Module) -> Iterator[None]:
    """Swap the decoder body norms' forwards to :func:`native_rms_norm_forward` for one train loss forward.

    A LigerRMSNorm call pays an autograd.Function dispatch and a Triton launch on top of its kernel, which
    a launch-bound step cannot hide: at the offline-GRPO row's shapes the swap saves ~90 us a call, forward
    and backward, at small token counts and about breaks even at the widest. Backward runs the graph the
    forward recorded — the fused op's own — and a checkpointed layer's recompute keeps Liger's forward, a
    bf16-reduction-order difference inside the loss checks' tolerance. Eval and reference scoring keep the
    flags the model was built with: the swap lasts one loss forward and restores every binding after it."""
    norms = _body_norms(model) if NATIVE_BODY_NORMS else []
    if not norms:
        yield
        return
    _report(len(norms))
    saved = [
        (
            norm,
            "forward" in norm.__dict__,
            norm.__dict__.get("forward"),
            hasattr(norm, "native_rms_casting_mode"),
        )
        for norm in norms
    ]
    try:
        for module in norms:
            module.native_rms_casting_mode = "llama"
            module.forward = functools.partial(native_rms_norm_forward, module)
        yield
    finally:
        for module, had_forward, previous, had_mode in saved:
            if had_forward:
                module.__dict__["forward"] = previous
            else:
                module.__dict__.pop("forward", None)
            if not had_mode:
                module.__dict__.pop("native_rms_casting_mode", None)
