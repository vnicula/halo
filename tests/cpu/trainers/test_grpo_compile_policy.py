"""The offline GRPO train loss forward's ``torch.compile`` policy: the knob, the off-by-construction identity, the
engagement and its once-per-process log, the inert seams, the per-model cache, and the composition with the
checkpointing placement whose flags the traced graph reads.

``torch.compile`` runs on CPU, but a tiny module is compiled here rather than the trainer's Qwen3: these tests pin the
seam, and the parity probe prices the numerics.
"""

import importlib
import logging
import types

import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm, LigerRMSNormFunction
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin
from halo.trainers.grpo.offline import compile_policy
from halo.trainers.grpo.offline.checkpoint_policy import checkpoint_layers
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.models import TINY_QWEN3_CONFIG


class Tiny(torch.nn.Module):
    """A module small enough that CPU inductor takes a second, whose ``forward`` takes the loss forward's own keywords."""

    def __init__(self, width: int = 8, vocab: int = 1024):
        super().__init__()
        self.projection = torch.nn.Linear(width, width)
        self.embedding = torch.nn.Embedding(vocab, width)
        self.head = torch.nn.Linear(width, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=None):
        hidden = self.projection(self.embedding(input_ids)).tanh()
        return types.SimpleNamespace(logits=self.head(hidden))


@pytest.fixture
def model():
    return Tiny().train()


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    """Every test starts off the shipped default, with an empty compiled cache and an unlogged process."""
    monkeypatch.setattr(compile_policy, "POLICY", compile_policy.OFF)
    monkeypatch.setattr(compile_policy, "_COMPILED", type(compile_policy._COMPILED)())
    monkeypatch.setattr(compile_policy, "_reported", set())
    yield


def test_the_default_policy_is_off():
    """``off`` is the shipped setting: the stock loss forward runs byte-identical, nothing is traced."""
    assert compile_policy.POLICIES == ("off", "dynamic", "autotune")
    assert compile_policy.MODE_OF["off"] is None
    assert compile_policy.MODE_OF["dynamic"] == "default"
    assert compile_policy.MODE_OF["autotune"] == "max-autotune-no-cudagraphs"


def test_the_default_policy_is_off_at_import(monkeypatch):
    monkeypatch.delenv(compile_policy.POLICY_KNOB, raising=False)
    assert importlib.reload(compile_policy).POLICY == "off"
    monkeypatch.setenv(compile_policy.POLICY_KNOB, "dynamic")
    assert importlib.reload(compile_policy).POLICY == "dynamic"
    monkeypatch.delenv(compile_policy.POLICY_KNOB)
    assert importlib.reload(compile_policy).POLICY == "off"


@pytest.mark.parametrize(("raw", "expected"), [("dynamic", "dynamic"), (" AUTOTUNE ", "autotune"), ("off", "off")])
def test_the_policy_knob_spellings(monkeypatch, raw, expected):
    monkeypatch.setenv(compile_policy.POLICY_KNOB, raw)
    assert compile_policy._read_policy() == expected


def test_an_unknown_policy_falls_back_to_off_and_warns(monkeypatch, caplog):
    monkeypatch.setenv(compile_policy.POLICY_KNOB, "reduce-overhead")
    with caplog.at_level(logging.WARNING, logger=compile_policy.__name__):
        assert compile_policy._read_policy() == "off"
    assert compile_policy.POLICY_KNOB in caplog.records[0].getMessage()


def test_off_answers_the_module_itself(model):
    """The regression this pins: an engaged-by-default seam would change every step's numerics silently."""
    assert compile_policy.compiled_forward(model, compile_policy.MODEL) is model
    assert not compile_policy._COMPILED


def test_dynamic_engages_a_compiled_wrapper(model, monkeypatch):
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    forward = compile_policy.compiled_forward(model, compile_policy.MODEL)
    # Looked up on the module, not imported: a test above reloads the policy module, which rebinds its class objects.
    assert isinstance(forward, compile_policy.CompiledForward)
    assert isinstance(forward._callable, torch.nn.Module)
    assert getattr(forward._callable, "_orig_mod", None) is model
    # The wrapper answers the module's own output, and the first call records the trace's wall time. Not
    # bit-equal: Inductor fusion may move last bits (the parity probe measures ~1e-7 relative on loss and
    # gradients), so compare with a tolerance — an equal bit pattern is luck, not a contract.
    ids = torch.randint(1, 256, (2, 5))
    assert forward.seconds is None
    torch.testing.assert_close(forward(input_ids=ids).logits, model(input_ids=ids).logits, rtol=1e-5, atol=1e-6)
    assert forward.seconds is not None and forward.seconds >= 0.0


def test_autotune_is_the_benchmarking_mode(model, monkeypatch):
    monkeypatch.setattr(compile_policy, "POLICY", "autotune")
    forward = compile_policy.compiled_forward(model, compile_policy.MODEL)
    assert isinstance(forward, compile_policy.CompiledForward)
    assert compile_policy.MODE_OF["autotune"] == "max-autotune-no-cudagraphs"


def test_the_cache_is_per_model_and_per_callable(model, monkeypatch):
    """Two models must not share a graph, and the two loss forward callables of one model are two graphs."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    other = Tiny().train()
    first = compile_policy.compiled_forward(model, compile_policy.MODEL)
    assert compile_policy.compiled_forward(model, compile_policy.MODEL) is first
    assert compile_policy.compiled_forward(other, compile_policy.MODEL) is not first
    backbone = compile_policy.compiled_forward(model, compile_policy.BACKBONE)
    assert backbone is not first


def test_the_cache_is_bounded(monkeypatch):
    """A probe builds many small models: the cache must not grow a graph per model without bound."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    models = [Tiny().train() for _ in range(compile_policy._MAX_ENTRIES + 3)]
    for candidate in models:
        compile_policy.compiled_forward(candidate, compile_policy.MODEL)
    assert len(compile_policy._COMPILED) <= compile_policy._MAX_ENTRIES


def test_a_gone_model_answers_nothing(model, monkeypatch):
    """The model is held weakly: an entry whose model is not this object must never answer for it."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    assert compile_policy.compiled_forward(model, compile_policy.MODEL) is not None
    assert compile_policy._entry(Tiny().train(), compile_policy.MODEL) is None


def test_a_probe_stub_goes_inert(monkeypatch):
    """Never raise: a stub trainer hands the seam namespaces, bare objects and bare modules."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    stub = types.SimpleNamespace()
    assert compile_policy.compiled_forward(stub, compile_policy.MODEL) is stub
    assert compile_policy.compiled_forward(None, compile_policy.MODEL) is None
    assert not compile_policy._COMPILED


def test_eval_and_no_grad_go_inert(model, monkeypatch):
    """Eval and reference scoring keep the flags the model was built with; nothing may trace them."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    model.eval()
    assert compile_policy.compiled_forward(model, compile_policy.MODEL) is model
    model.train()
    with torch.no_grad():
        assert compile_policy.compiled_forward(model, compile_policy.MODEL) is model
    assert not compile_policy._COMPILED


def test_an_untraceable_platform_goes_inert(model, monkeypatch):
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    monkeypatch.setattr(compile_policy, "compile_available", lambda: False)
    assert compile_policy.compiled_forward(model, compile_policy.MODEL) is model


def test_the_engagement_is_logged_once_per_process_and_callable(monkeypatch, caplog):
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    monkeypatch.setattr(compile_policy, "is_global_main_process", lambda: True)
    with caplog.at_level(logging.INFO, logger=compile_policy.__name__):
        compile_policy.report_compiled(compile_policy.MODEL, 12.34)
        compile_policy.report_compiled(compile_policy.MODEL, 12.34)
        compile_policy.report_compiled(compile_policy.BACKBONE, 3.0)
    lines = [record.getMessage() for record in caplog.records]
    assert lines == [
        "Compile policy: dynamic on loss forward (model compiled in 12.3s)",
        "Compile policy: dynamic on loss forward (backbone compiled in 3.0s)",
    ]


def test_off_the_main_rank_it_says_nothing(monkeypatch, caplog):
    monkeypatch.setattr(compile_policy, "is_global_main_process", lambda: False)
    with caplog.at_level(logging.INFO, logger=compile_policy.__name__):
        compile_policy.report_compiled(compile_policy.MODEL, 1.0)
    assert not caplog.records


def test_the_trainer_seam_asks_the_compiled_forward(model, monkeypatch):
    """The stock padded loss forward must go *through* the seam: an unwired call would leave the policy a no-op."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    host = types.SimpleNamespace(
        _scores_full_logits=True,
        _packed_loss_logps=lambda *args: None,
    )
    ids = torch.randint(1, 1024, (1, 6))
    mask = torch.ones_like(ids)
    logps = OfflineGRPOTrainer._get_per_token_logps(host, model, ids, mask, 2)
    assert logps.shape == (1, 2)
    assert (id(model), compile_policy.MODEL) in compile_policy._COMPILED


def test_the_seam_is_inert_when_the_policy_is_off_through_the_trainer(model):
    host = types.SimpleNamespace(_scores_full_logits=True, _packed_loss_logps=lambda *args: None)
    ids = torch.randint(1, 1024, (1, 6))
    logps = OfflineGRPOTrainer._get_per_token_logps(host, model, ids, torch.ones_like(ids), 2)
    assert logps.shape == (1, 2)
    assert not compile_policy._COMPILED


def test_the_placement_flags_are_set_when_the_compiled_graph_is_traced(monkeypatch):
    """Composition with G2: the seam is asked inside ``placed_checkpointing``, so the graph is traced with its flags.

    A ``none`` placement turns every layer's checkpointing off; a compiled graph traced outside that block would bake
    the flags the model was built with, and the placement's memory win would be undone on the device.
    """
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, pad_token_id=0, eos_token_id=1))
    model.activation_checkpointing_enable()
    seen = {}
    spy = compile_policy.compiled_forward

    def recording(module, kind):
        seen["flags"] = [layer.gradient_checkpointing for layer in checkpoint_layers(module) or []]
        return spy(module, kind)

    monkeypatch.setattr(compile_policy, "compiled_forward", recording)
    monkeypatch.setattr("halo.trainers.grpo.offline.trainer.compiled_forward", recording)
    trainer = _host(model)
    inputs = _inputs()
    model.train()
    loss = trainer._compute_loss_inner(model, inputs)
    assert loss.requires_grad
    assert seen["flags"] and not any(seen["flags"])


def _inputs():
    gen = torch.Generator().manual_seed(5)
    ids = torch.randint(1, 1024, (1, 5), generator=gen)
    completion = torch.randint(1, 1024, (1, 3), generator=gen)
    return {
        "prompt_input_ids": ids,
        "prompt_attention_mask": torch.ones_like(ids),
        "completion_input_ids": completion,
        "completion_attention_mask": torch.ones_like(completion),
        "advantage": torch.tensor([0.5]),
        "group_size": torch.ones(1, dtype=torch.long),
    }


def _host(model):
    trainer = object.__new__(OfflineGRPOTrainer)
    trainer.model, trainer.ref_model = model, None
    trainer.args = types.SimpleNamespace(
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        policy_gradient_formulation="reinforce",
        kl_beta=0.0,
    )
    trainer.accelerator = types.SimpleNamespace(
        unwrap_model=lambda unwrapped: unwrapped,
        num_processes=1,
        sync_gradients=True,
        is_main_process=True,
        device=torch.device("cpu"),
    )
    trainer.temperature, trainer.beta = 1.0, 0.0
    trainer.min_log_prob = None
    trainer.loss_type = "dapo"
    trainer.max_completion_length = 8
    trainer._use_chunked_grpo_logprobs = False
    trainer._packs_microbatches = False
    trainer._pp_runner = None
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return trainer


def test_the_packed_backbone_call_goes_through_the_seam(monkeypatch):
    """The G1 packed path's backbone is the other seam: a compiled callable must be what it calls."""
    monkeypatch.setattr(compile_policy, "POLICY", "dynamic")
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, pad_token_id=0, eos_token_id=1)).train()
    rows = types.SimpleNamespace(
        input_ids=torch.randint(1, 64, (1, 5)),
        position_ids=torch.arange(5).unsqueeze(0),
        kwargs={},
        hidden_index=torch.arange(5),
    )
    called = {}

    def recording(module, kind):
        called[kind] = type(module).__name__
        return module

    monkeypatch.setattr("halo.trainers.grpo.logprob_scoring.compiled_forward", recording)
    hidden = LogprobScoringMixin._packed_hidden_state(types.SimpleNamespace(), model, rows)
    assert called == {compile_policy.BACKBONE: "Qwen3Model"}
    assert hidden.shape == (5, TINY_QWEN3_CONFIG["hidden_size"])


def test_liger_modules_go_eager_behind_a_graph_break(monkeypatch):
    """Liger's multi-output autograd Function asserts under this torch's Dynamo (traced, its ``apply`` hits
    ``overwrite_tensor_vt_proxy``; liger 0.8.4 has no custom-op registration, so ``allow_in_graph`` dies in fake
    tensors instead). The fix patches each instance's forward with ``torch.compiler.disable``: the graph breaks there,
    the already-fused kernel runs as it does uncompiled, and the trace completes. The Triton kernel itself cannot
    execute on CPU, so the test stubs its forward — an execution detail the traced graph never reaches, since the
    wrapper breaks before it — and a null backend keeps the compiled regions from running: what is pinned is the
    trace, which raises the dynamo assertion without the patch (the bite-proof run shows it by no-op'ing the scan)."""
    monkeypatch.setattr(LigerRMSNormFunction, "forward", staticmethod(lambda ctx, *args, **kwargs: args[0]))
    torch._dynamo.reset()

    class LigerTiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = LigerRMSNorm(8)
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(self.norm(x))

    tiny = LigerTiny().train()
    class_forward = LigerRMSNorm.forward
    assert compile_policy.eager_under_compile(tiny) == 1
    assert getattr(tiny.norm, "_eager_under_compile", False) and tiny.norm.forward is not class_forward
    assert LigerRMSNorm.forward is class_forward, "the third-party class must stay untouched"
    assert compile_policy.eager_under_compile(tiny) == 1, "the patch is idempotent"
    assert not any(getattr(m, "_eager_under_compile", False) for m in tiny.proj.modules())

    x = torch.randn(2, 4, 8)
    compiled = torch.compile(tiny, dynamic=True)
    torch.testing.assert_close(compiled(x), tiny(x), rtol=1e-5, atol=1e-6)


def test_the_engagement_log_names_the_eager_modules(monkeypatch, caplog):
    """A run whose model carries liger modules says so in the engagement line; without them the line is unchanged."""
    monkeypatch.setattr(compile_policy, "_reported", set())
    monkeypatch.setattr(compile_policy, "is_global_main_process", lambda: True)
    with caplog.at_level(logging.INFO, logger=compile_policy.__name__):
        compile_policy.report_compiled(compile_policy.MODEL, 3.2, eager=72)
        compile_policy.report_compiled(compile_policy.BACKBONE, 5.0, eager=0)
    lines = [record.getMessage() for record in caplog.records]
    assert lines[0].endswith("(model compiled in 3.2s; 72 liger modules eager)")
    assert lines[1].endswith("(backbone compiled in 5.0s)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
