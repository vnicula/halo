#!/usr/bin/env python
"""Liger's fused causal-LM loss restricted to the supervised rows is the same loss as the whole plane: the ignored rows
contribute exactly zero to the sum and to the gradient, so only GEMM ``M`` and the fp32 summation order change."""

import torch
import torch.nn as nn

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import LABEL_IGNORE_INDEX, _fused_causal_lm_loss
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

SEED = 42
# 8192 tokens over a 1024-entry vocabulary: the kernel really splits the plane into chunks at this size.
BATCH, SEQ = 2, 4096
# Two prompt thirds and a trailing pad, plus a mid-sequence masked block (a packed row joining two spans).
PROMPT_TOKENS = SEQ // 3
MID_BLOCK = slice(SEQ // 2, SEQ // 2 + 64)
TRAILING_TOKENS = 128

LOSS_REL_TOL = 1e-4
GRAD_REL_TOL = 2e-2
FULL_SUPERVISION_ATOL = 1e-6


class _HeadOnly(nn.Module):
    """A model reduced to the one attribute the fused loss reads: a bias-free output head."""

    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.training = True


def _score(model, hidden, labels, num_items_in_batch, *, cut_rows: bool):
    """One fused-loss call; ``cut_rows`` off disables the automatic selection so the reference scores the whole plane."""
    model.zero_grad(set_to_none=True)
    hidden = hidden.detach().clone().requires_grad_(True)
    kwargs = {"num_items_in_batch": num_items_in_batch, "return_token_accuracy": True}
    original = cross_entropy._supervised_row_subset
    if not cut_rows:
        cross_entropy._supervised_row_subset = lambda *args: None
    try:
        loss, accuracy = _fused_causal_lm_loss(model, IDENTITY_HEAD_TRANSFORM, hidden, labels, None, kwargs)
    finally:
        cross_entropy._supervised_row_subset = original
    loss.backward()
    return loss.detach(), accuracy, model.lm_head.weight.grad.clone(), hidden.grad


def _check_masked_rows(device) -> None:
    hidden_size, vocab_size = TINY_QWEN3_CONFIG["hidden_size"], TINY_QWEN3_CONFIG["vocab_size"]
    generator = torch.Generator(device=device).manual_seed(SEED)
    hidden = torch.randn(BATCH, SEQ, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)
    labels = torch.randint(1, vocab_size, (BATCH, SEQ), generator=generator, device=device)
    labels[:, :PROMPT_TOKENS] = LABEL_IGNORE_INDEX
    labels[:, MID_BLOCK] = LABEL_IGNORE_INDEX
    labels[:, -TRAILING_TOKENS:] = LABEL_IGNORE_INDEX
    num_items_in_batch = (labels[..., 1:] != LABEL_IGNORE_INDEX).sum()

    torch.manual_seed(SEED)
    reference = _HeadOnly(hidden_size, vocab_size).to(device=device, dtype=torch.bfloat16)
    candidate = _HeadOnly(hidden_size, vocab_size).to(device=device, dtype=torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())

    ref_loss, ref_accuracy, ref_weight_grad, ref_hidden_grad = _score(
        reference, hidden, labels, num_items_in_batch, cut_rows=False
    )
    loss, accuracy, weight_grad, hidden_grad = _score(candidate, hidden, labels, num_items_in_batch, cut_rows=True)

    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], LABEL_IGNORE_INDEX)), dim=1)
    keep = shifted.reshape(-1) != LABEL_IGNORE_INDEX
    dropped = ~keep
    assert 0 < int(keep.sum()) < BATCH * SEQ, "the fixture no longer masks anything or masks everything"

    residuals = {
        "loss": abs(loss.float().item() - ref_loss.float().item()) / abs(ref_loss.float().item()),
        "dweight": max_abs_rel_err(weight_grad, ref_weight_grad),
        "dhidden": max_abs_rel_err(hidden_grad[keep], ref_hidden_grad[keep]),
    }
    log(
        f"  fused loss over {int(keep.sum())}/{BATCH * SEQ} rows: "
        + " ".join(f"{k}={v:.1e}" for k, v in residuals.items())
    )
    log(f"  token_accuracy {float(accuracy)} vs {float(ref_accuracy)}")

    assert torch.equal(torch.as_tensor(accuracy), torch.as_tensor(ref_accuracy)), (
        f"token accuracy {float(accuracy)} vs {float(ref_accuracy)}: the denominator moved"
    )
    assert residuals["loss"] <= LOSS_REL_TOL, f"loss moved by {residuals['loss']:.2e}"
    assert residuals["dweight"] <= GRAD_REL_TOL, f"lm_head.weight gradient moved by {residuals['dweight']:.2e}"
    assert residuals["dhidden"] <= GRAD_REL_TOL, f"hidden gradient moved by {residuals['dhidden']:.2e}"
    assert int(torch.count_nonzero(hidden_grad[dropped])) == 0, (
        f"{int(torch.count_nonzero(hidden_grad[dropped]))} dropped rows carry a hidden gradient"
    )


def _check_full_supervision(device) -> None:
    """Every target the shift leaves scored is kept — only the shift's own padded last position drops — so the two
    calls must land on the same scalar."""
    hidden_size, vocab_size = TINY_QWEN3_CONFIG["hidden_size"], TINY_QWEN3_CONFIG["vocab_size"]
    generator = torch.Generator(device=device).manual_seed(SEED)
    hidden = torch.randn(BATCH, 256, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)
    labels = torch.randint(1, vocab_size, (BATCH, 256), generator=generator, device=device)
    num_items_in_batch = labels.numel()

    torch.manual_seed(SEED)
    reference = _HeadOnly(hidden_size, vocab_size).to(device=device, dtype=torch.bfloat16)
    candidate = _HeadOnly(hidden_size, vocab_size).to(device=device, dtype=torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())

    ref_loss, _, _, _ = _score(reference, hidden, labels, num_items_in_batch, cut_rows=False)
    loss, _, _, _ = _score(candidate, hidden, labels, num_items_in_batch, cut_rows=True)

    delta = abs(loss.float().item() - ref_loss.float().item())
    log(f"  full supervision: loss {ref_loss.float().item():.6f} vs {loss.float().item():.6f} (Δ{delta:.2e})")
    assert delta <= FULL_SUPERVISION_ATOL, f"a fully supervised batch moved by {delta:.2e}"


@gpu_test_main(min_world_size=1, prefix="test_liger_fused_loss_supervised_rows")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    record_check(checks, "masked_rows_match_the_whole_plane", lambda: _check_masked_rows(ctx.device))
    record_check(checks, "full_supervision_is_unchanged", lambda: _check_full_supervision(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
