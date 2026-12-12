"""Toolkit patches for the upstream Qwen3 dense modeling: one fused q/k head-norm plus RoPE launch per attention layer,
and the silu gate×up combine on halo's GLU kernel. All idempotent; a renamed upstream internal fails loud."""

from __future__ import annotations

import logging

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.qwen3_head_norm_rope import qwen3_qk_head_norm_rope
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

UPSTREAM_ATTENTION_FORWARD = qwen3_modeling.Qwen3Attention.forward
UPSTREAM_MLP_FORWARD = qwen3_modeling.Qwen3MLP.forward

# The parameter names each replacement is written against, verified before it is installed.
_ATTENTION_PARAMETERS = ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs")
_MLP_PARAMETERS = ("self", "x")

# Liger's swap keeps the module's class chain and replaces only ``weight``'s consumer; the name is the tell.
_LIGER_NORM_NAME = "LigerRMSNorm"

_engagement_reported = False


def fused_qk_rope_enabled() -> bool:
    """Read per call, so an env flag set by the launcher reaches a model patched at import."""
    return env_flag("HALO_QWEN3_FUSED_QK_ROPE", False)


def _on_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _no_hooks(module: nn.Module) -> bool:
    return not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _norm_eps(module: nn.Module) -> float:
    return float(getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6)))


def _is_standard_rms_norm(module: object) -> bool:
    """Whether the module is a plain per-head norm whose ``weight`` the kernel may read: upstream's, or Liger's swap
    of it (same class chain, ``forward`` replaced), which adds a zero offset and keeps the weight a parameter."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, nn.Parameter) or not _no_hooks(module):
        return False
    if isinstance(module, Qwen3RMSNorm):
        return True
    return type(module).__name__ == _LIGER_NORM_NAME and float(getattr(module, "offset", 0.0)) == 0.0


def _report_engagement(n_q_heads: int, n_k_heads: int) -> None:
    """One line per process, on the global main rank, at the first call that actually takes the fused path."""
    global _engagement_reported
    if _engagement_reported or not is_global_main_process():
        return
    _engagement_reported = True
    logger.info(f"Qwen3 fused qk norm+rope: {n_q_heads} q + {n_k_heads} k heads per layer through one Triton launch")


def _attention_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    """Upstream's forward with the q/k head-norms, both transposes and the rotary replaced by one fused launch.

    Every other step is upstream's: the three projections and their views, the attention interface with the same
    keyword set, the reshape and the output projection. A guard outside the kernel's contract (cached decoding, a
    hooked or weightless norm, another device) runs upstream's forward unchanged.
    """
    if (
        not fused_qk_rope_enabled()
        or not _on_cuda(hidden_states)
        or cache is not None
        or not _is_standard_rms_norm(self.q_norm)
        or not _is_standard_rms_norm(self.k_norm)
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    q_raw = self.q_proj(hidden_states).view(hidden_shape)
    k_raw = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = qwen3_qk_head_norm_rope(
        q_raw,
        self.q_norm.weight,
        k_raw,
        self.k_norm.weight,
        cos,
        sin,
        _norm_eps(self.q_norm),
        _norm_eps(self.k_norm),
    )
    _report_engagement(query_states.shape[1], key_states.shape[1])

    attention_interface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, qwen3_modeling.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _mlp_forward(self, x):
    """Upstream's ``down_proj(act(gate) * up)`` with the silu combine on halo's GLU kernel, once the layer's activation
    is known to be exactly ``F.silu`` (probed at construction, cached on the module)."""
    if not fused_qk_rope_enabled() or not _on_cuda(x):
        return UPSTREAM_MLP_FORWARD(self, x)
    if getattr(self, "_halo_silu", None) is None:
        self._halo_silu = is_silu_activation(self.act_fn)
    if not self._halo_silu or not fused_glu_enabled():
        return UPSTREAM_MLP_FORWARD(self, x)
    return self.down_proj(GluCombine.silu()(self.gate_proj(x), self.up_proj(x)))


def apply_qwen3_patches() -> None:
    """Install both replacements over the upstream forwards, once; a forward already replaced by another toolkit patch
    is left alone rather than double-wrapped."""
    for owner, upstream, replacement, parameters, name in (
        (
            qwen3_modeling.Qwen3Attention,
            UPSTREAM_ATTENTION_FORWARD,
            _attention_forward,
            _ATTENTION_PARAMETERS,
            "_attention_forward",
        ),
        (qwen3_modeling.Qwen3MLP, UPSTREAM_MLP_FORWARD, _mlp_forward, _MLP_PARAMETERS, "_mlp_forward"),
    ):
        if owner.forward is not upstream:
            continue
        verify_upstream_parameters(upstream, parameters, name)
        patch_layer_forward(owner, replacement)
