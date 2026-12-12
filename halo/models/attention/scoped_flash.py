"""The varlen flash implementation a packed attention call may force on a model whose own level resolved a dense one,
and the scope that forces it through the call and through each checkpointed layer's recompute."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.selection import (
    _flash_build_imports,
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    is_flash_attn_implementation,
    preferred_flash_impl,
    remote_code_flash_loses_window,
)
from halo.models.introspection.config_access import config_sources
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.moe.family_specs import attention_reads_row_positions

logger = logging.getLogger(__name__)

# Where transformers records a config's (and its text sub-config's) attention implementation, and the checkpoint
# function a layer recomputes through.
_ATTN_IMPL_ATTR = "_attn_implementation"
_CHECKPOINT_ATTR = "_gradient_checkpointing_func"


def _packed_flash_refusal(model_config) -> str | None:
    """Why a forced flash call cannot honor this model, or ``None``: the model-level properties the loader reads before
    it picks a kernel — attention that reads a token's row index, a head wider than flash takes, a softcap, live GptOss
    sinks, a remote-code tower whose sliding window a flash call may silently drop, a composite's multimodal towers,
    attention dropout the varlen flash kernels FA3 and FA4 would drop."""
    if attention_reads_row_positions(model_config):
        return "its attention reads each token's row index"
    if has_head_dim_beyond_flash(model_config):
        return "a query/key head wider than flash attention takes"
    if has_attention_logit_softcap(model_config):
        return "attention logit softcapping"
    if uses_gpt_oss_sinks(model_config):
        return "GptOss's learnable attention sinks"
    if remote_code_flash_loses_window(model_config):
        return "a remote-code tower whose sliding window a flash call may run as full attention"
    if config_declares_multimodality(model_config):
        return "a composite's multimodal tower declarations"
    if (dropout := _attention_dropout(model_config)) > 0.0:
        return f"attention dropout {dropout} (the varlen flash kernels drop it)"
    return None


def _attention_dropout(model_config) -> float:
    """The attention dropout any config level declares: a model that trains with it keeps its own attention rather
    than a forced flash call that would silently drop the dropout."""
    for level in config_sources(model_config):
        value = getattr(level, "attention_dropout", None)
        if value:
            return float(value)
    return 0.0


@functools.cache
def _build_imports(attn_impl: str) -> bool:
    """Probed once per implementation, as a flash build's importability does not change inside a process."""
    return _flash_build_imports(attn_impl)


def resolve_packed_flash_impl(model, requested: str | None = None) -> str | None:
    """The varlen flash implementation a packed call may force on ``model``, or ``None``. Nothing to force on a model
    level that already resolves a varlen flash (an FA4 host keeps today's path), and none on a model whose properties a
    forced flash call cannot honor (:func:`_packed_flash_refusal`). Otherwise the first candidate an installed build
    answers for: ``requested`` when the caller named one, then the architecture's preference
    (:func:`preferred_flash_impl` — FA4 on Blackwell, FA3 on Hopper, FA2 elsewhere), then ``flash_attention_2``."""
    model_config = getattr(model, "config", None)
    if model_config is None or is_flash_attn_implementation(effective_attn_implementation(model_config)):
        return None
    if _packed_flash_refusal(model_config) is not None:
        return None
    seen: list[str] = []
    for candidate in (requested, preferred_flash_impl(), "flash_attention_2"):
        if candidate is None or candidate in seen or not is_flash_attn_implementation(candidate):
            continue
        seen.append(candidate)
        if _build_imports(candidate):
            return candidate
    return None


def _config_levels(model) -> list:
    """Every config level of ``model`` that records an attention implementation: the root and its text sub-config."""
    model_config = getattr(model, "config", None)
    return [level for level in config_sources(model_config) if level is not None and hasattr(level, _ATTN_IMPL_ATTR)]


def _read_impls(levels: list) -> list[tuple[object, object]]:
    """Each level beside the implementation it records now, for an exact restore."""
    return [(level, getattr(level, _ATTN_IMPL_ATTR)) for level in levels]


def _write_impls(snapshot: list[tuple[object, object]]) -> None:
    for level, attn_impl in snapshot:
        setattr(level, _ATTN_IMPL_ATTR, attn_impl)


def _checkpointed_layers(model) -> list:
    """The layers that recompute behind their own checkpoint function."""
    return [
        module
        for module in model.modules()
        if getattr(module, "gradient_checkpointing", False) and getattr(module, _CHECKPOINT_ATTR, None) is not None
    ]


def _forcing_checkpoint_func(inner: Callable, levels: list, attn_impl: str) -> Callable:
    """``inner`` with the body it checkpoints wrapped so every invocation — the forward and each recompute during
    backward — runs with the config levels at ``attn_impl``: the checkpoint keeps the callable it was handed and
    re-invokes it after the scope around the forward exited, and the attention reads the config at call time."""

    @functools.wraps(inner)
    def forced(function: Callable, *args, **kwargs):
        @functools.wraps(function)
        def reforcing(*call_args, **call_kwargs):
            saved = _read_impls(levels)
            for level in levels:
                setattr(level, _ATTN_IMPL_ATTR, attn_impl)
            try:
                return function(*call_args, **call_kwargs)
            finally:
                _write_impls(saved)

        return inner(reforcing, *args, **kwargs)

    forced._packed_flash_forced = True
    return forced


@contextmanager
def scoped_packed_flash_attention(model, attn_impl: str) -> Iterator[None]:
    """Sets every config level's ``_attn_implementation`` to ``attn_impl`` for the block, and wraps each checkpointed
    layer's ``_gradient_checkpointing_func`` so its recompute (which runs after this block exited) re-sets the same
    levels for the duration of each call. Both are restored exactly, in ``finally``, on an exception too; a model that
    already runs ``attn_impl`` on every level is a no-op."""
    levels = _config_levels(model)
    if not levels or all(getattr(level, _ATTN_IMPL_ATTR) == attn_impl for level in levels):
        yield
        return
    saved = _read_impls(levels)
    wrapped: list[tuple[object, Callable]] = []
    try:
        _write_impls([(level, attn_impl) for level, _ in saved])
        for layer in _checkpointed_layers(model):
            inner = getattr(layer, _CHECKPOINT_ATTR)
            wrapped.append((layer, inner))
            setattr(layer, _CHECKPOINT_ATTR, _forcing_checkpoint_func(inner, levels, attn_impl))
        yield
    finally:
        for layer, inner in wrapped:
            setattr(layer, _CHECKPOINT_ATTR, inner)
        _write_impls(saved)
