"""Compile the offline GRPO train loss forward's backbone behind ``HALO_GRPO_COMPILE_POLICY``: the per-step cost curve
puts the residual on per-layer launch overhead, which Dynamo's fusion removes, and ``off`` (the shipped default) keeps
the stock call byte-identical. Unlike the checkpoint placement beside it, compile is not bit-identical: fusion
reassociates some floating-point work, so the parity probe prices the loss and gradient deltas.
"""

import logging
import time
import weakref
from collections import OrderedDict

import torch

from halo.env import env_str
from halo.runtime.ranks import is_global_main_process

try:  # a build without Dynamo, or one that refuses this platform, leaves the seam inert rather than raising
    import torch._dynamo as _dynamo
except Exception:  # pragma: no cover - every supported torch ships Dynamo
    _dynamo = None

logger = logging.getLogger(__name__)

POLICY_KNOB = "HALO_GRPO_COMPILE_POLICY"
# ``off`` is the shipped setting and the rollback; ``dynamic`` and ``autotune`` are the measured candidates.
OFF, DYNAMIC, AUTOTUNE = "off", "dynamic", "autotune"
POLICIES = (OFF, DYNAMIC, AUTOTUNE)
# ``None`` means "do not compile"; the other two are ``torch.compile(mode=...)``'s own spellings. No ``reduce-overhead``
# entry: its CUDA graphs cannot hold a per-step varying token count.
MODE_OF = {OFF: None, DYNAMIC: "default", AUTOTUNE: "max-autotune-no-cudagraphs"}
# The two callables the offline train loss forward may compile: the padded path's model and the packed path's backbone.
MODEL, BACKBONE = "model", "backbone"
LABEL = "loss forward"


def _read_policy() -> str:
    """``POLICY_KNOB``, once at import: an unknown value warns and falls back to :data:`OFF`, the stock path."""
    raw = (env_str(POLICY_KNOB, OFF) or OFF).strip().lower()
    if raw not in POLICIES:
        logger.warning(f"Ignoring invalid {POLICY_KNOB}={raw!r} (expected one of {', '.join(POLICIES)}); using {OFF}.")
        return OFF
    return raw


POLICY = _read_policy()


def compile_available() -> bool:
    """Whether this process can trace at all: a torch with ``compile`` and a Dynamo that supports the platform."""
    if _dynamo is None or not callable(getattr(torch, "compile", None)):
        return False
    supported = getattr(_dynamo, "is_dynamo_supported", None)
    return bool(supported()) if callable(supported) else True


class CompiledForward:
    """One compiled wrapper and the wall time its first call spent tracing and building kernels.

    The time is taken around the first invocation because that is when Dynamo traces: :func:`torch.compile` itself only
    wraps the module. A run's first step carries this cost once, which is what lets an A/B attribute a slow step 1.
    """

    __slots__ = ("_callable", "_kind", "_seconds")

    def __init__(self, callable_, kind: str):
        self._callable, self._kind, self._seconds = callable_, kind, None

    def __call__(self, *args, **kwargs):
        first = self._seconds is None
        started = time.perf_counter() if first else 0.0
        output = self._callable(*args, **kwargs)
        if first:
            self._seconds = time.perf_counter() - started
            report_compiled(self._kind, self._seconds)
        return output

    @property
    def seconds(self) -> float | None:
        """The first call's wall time, or ``None`` before the graph was traced."""
        return self._seconds


# Per model object and per callable of it. The entry is keyed by the model's ``id`` and holds the model *weakly*, so a
# destroyed model's entry is pruned rather than keeping a graph alive; the entry is dropped whole at ``_MAX_ENTRIES``
# so a probe building many small models cannot grow it without bound (a run trains one model, so it never evicts).
_MAX_ENTRIES = 8
_COMPILED: OrderedDict = OrderedDict()


def _entry(module, kind: str) -> CompiledForward | None:
    """The live entry for ``module``, dropping entries whose model has gone (``id`` reuse cannot answer a wrong one)."""
    key = (id(module), kind)
    entry = _COMPILED.get(key)
    if entry is None:
        return None
    reference, compiled = entry
    if reference() is not module:
        del _COMPILED[key]
        return None
    _COMPILED.move_to_end(key)
    return compiled


def _remember(module, kind: str, compiled: CompiledForward) -> None:
    _COMPILED[(id(module), kind)] = (weakref.ref(module), compiled)
    _COMPILED.move_to_end((id(module), kind))
    while len(_COMPILED) > _MAX_ENTRIES:
        _COMPILED.popitem(last=False)


def compiled_forward(module, kind: str):
    """The callable the loss forward should call: ``module`` itself off or inert, else its compiled wrapper.

    Inert means today's behavior exactly: the policy is ``off``, the platform cannot trace, the object is not a module
    (a probe stub), it is outside a train-mode forward (eval, reference scoring), or autograd is off. Nothing here may
    raise on those, since the seam is asked on every loss forward of every trainer that reaches it.
    """
    if MODE_OF[POLICY] is None or not compile_available():
        return module
    if not isinstance(module, torch.nn.Module) or not module.training or not torch.is_grad_enabled():
        return module
    compiled = _entry(module, kind)
    if compiled is None:
        compiled = CompiledForward(torch.compile(module, dynamic=True, mode=MODE_OF[POLICY]), kind)
        _remember(module, kind, compiled)
    return compiled


_reported: set[str] = set()


def report_compiled(kind: str, seconds: float) -> None:
    """Log the engagement once per process and callable on the global main rank, with the first trace's wall time.

    A steady run prints one line; the set is keyed by callable because the padded and the packed loss forward are two
    graphs, and a run that packs only some batches compiles both.
    """
    if not is_global_main_process() or kind in _reported:
        return
    _reported.add(kind)
    logger.info(f"Compile policy: {POLICY} on {LABEL} ({kind} compiled in {seconds:.1f}s)")
