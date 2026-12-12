"""Selective head log-probs over a chunked bf16 logits plane: the target gather and the log-sum-exp in one sweep per
row, and a backward that overwrites that chunk with the row's logit gradient in place, so the head's forward GEMM runs
once and its ``[rows, vocab]`` plane is read once on each side."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

# The knob a later cloud measure flips: off, the packed GRPO loss forward keeps the chunked sweep it runs today.
_ENABLED = env_flag("HALO_GRPO_FUSED_HEAD_LOGPS", False)

# A chunk's bf16 logits stay under this: 640 MiB is 2048 rows at V=151,936, which puts the packed x8 batch's
# completion tokens in two chunks (ceil(M / chunk_rows) <= 4 up to M = 8,192).
_CHUNK_BYTES = 640 * 1024 * 1024
_MAX_CHUNK_ROWS = 2048
_MIN_CHUNK_ROWS = 128

# The dtypes whose CUDA GEMM runs on the tensor cores and whose logits the Triton kernels can read tile-by-tile.
_FUSABLE_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "inv_temp"])
def _fused_logp_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    logp_ptr,
    n_rows,
    vocab_size,
    stride_r,
    inv_temp,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One program per row: one sweep over the vocab carrying a running fp32 ``(max, sum exp)`` and taking the target's
    logit out of the tile that holds it, so the row's logits are read once and no second pass exists to fold the two."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r

    m_i = -float("inf")
    d_i = 0.0
    target_z = 0.0

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_TEMP:
            z = z * inv_temp
        z_masked = tl.where(mask, z, -float("inf"))
        new_m = tl.maximum(m_i, tl.max(z_masked, axis=0))
        d_i = d_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m_i = new_m

        if (target >= v0) and (target < v0 + BLOCK_V):
            is_tgt = mask & (cols.to(tl.int64) == target)
            target_z = tl.sum(tl.where(is_tgt, z, 0.0), axis=0)

    lse = m_i + tl.log(d_i)
    tl.store(lse_ptr + row, lse)
    tl.store(logp_ptr + row, target_z - lse)


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "inv_temp"])
def _inplace_grad_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    gain_ptr,
    n_rows,
    vocab_size,
    stride_r,
    inv_temp,
    HAS_TEMP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Overwrites each row's logits in place with its logit gradient as the chunk's own dtype, ``gain · (1{v = t} - p_v)``
    for ``p = exp(z·inv_temp - log Z)``, so the backward's GEMMs read what the forward wrote: no logits plane is
    recomputed. A row whose upstream gradient is exactly zero stores zeros, which keeps a padding row out of ``dw``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row).to(tl.int64)
    gain = tl.load(gain_ptr + row)
    lse = tl.load(lse_ptr + row)
    row_ptr = logits_ptr + row * stride_r

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab_size
        if gain == 0.0:
            tl.store(row_ptr + cols, tl.zeros((BLOCK_V,), dtype=tl.float32), mask=mask)
        else:
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_TEMP:
                z = z * inv_temp
            p = tl.exp(z - lse)
            one_hot = tl.where(cols.to(tl.int64) == target, 1.0, 0.0)
            tl.store(row_ptr + cols, gain * (one_hot - p), mask=mask)


def chunk_rows_for(m_tokens: int, vocab_size: int) -> int:
    """Rows per chunk: the largest that fits ``_CHUNK_BYTES`` of bf16 logits (2048 at V=151,936), and a batch narrower
    than one chunk runs whole."""
    cap = max(_MIN_CHUNK_ROWS, min(_MAX_CHUNK_ROWS, _CHUNK_BYTES // (2 * max(vocab_size, 1))))
    return max(1, min(cap, m_tokens))


class _FusedHeadLogprobs(torch.autograd.Function):
    """Forward keeps each chunk's bf16 logits alive until the backward has overwritten it, then drops it; the
    weight's gradient accumulates in one fp32 buffer, which the first chunk writes and later chunks add into."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, temperature, chunk_rows):
        m_tokens = hidden.shape[0]
        vocab_size = weight.shape[0]
        inv_temp = 1.0 / temperature
        has_temp = temperature != 1.0

        lse = torch.empty((m_tokens,), device=hidden.device, dtype=torch.float32)
        logps = torch.empty((m_tokens,), device=hidden.device, dtype=torch.float32)
        chunks = []
        for start in range(0, m_tokens, chunk_rows):
            end = min(start + chunk_rows, m_tokens)
            logits_c = F.linear(hidden[start:end], weight, bias)
            _fused_logp_kernel[(end - start,)](
                logits_c,
                targets[start:end].contiguous(),
                lse[start:end],
                logps[start:end],
                end - start,
                vocab_size,
                logits_c.stride(0),
                inv_temp,
                HAS_TEMP=has_temp,
                BLOCK_V=8192,
                num_warps=8,
            )
            chunks.append(logits_c)

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(hidden, weight, targets, lse, bias if bias is not None else hidden.new_empty((0,)))
            ctx.chunks = chunks
            ctx.inv_temp = inv_temp
            ctx.has_temp = has_temp
            ctx.chunk_rows = chunk_rows
        else:
            del chunks
        return logps

    @staticmethod
    def backward(ctx, grad_logps):
        hidden, weight, targets, lse, bias = ctx.saved_tensors
        need_dh, need_dw, _ = ctx.needs_input_grad[:3]
        need_db = bias.numel() > 0 and ctx.needs_input_grad[2]

        m_tokens, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        g_f = grad_logps.contiguous().to(torch.float32)
        gain = g_f * ctx.inv_temp

        dh = torch.empty((m_tokens, hidden_size), device=hidden.device, dtype=hidden.dtype) if need_dh else None
        dw = None
        db = torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32) if need_db else None

        for index, start in enumerate(range(0, m_tokens, ctx.chunk_rows)):
            end = min(start + ctx.chunk_rows, m_tokens)
            logits_c = ctx.chunks[index]
            _inplace_grad_kernel[(end - start,)](
                logits_c,
                targets[start:end].contiguous(),
                lse[start:end].contiguous(),
                gain[start:end].contiguous(),
                end - start,
                vocab_size,
                logits_c.stride(0),
                ctx.inv_temp,
                HAS_TEMP=ctx.has_temp,
                BLOCK_V=8192,
                num_warps=8,
            )
            # logits_c now holds the row's logit gradient: the chunk's own dh and dw read it once each.
            h_c = hidden[start:end]
            if need_dh:
                dh[start:end] = torch.mm(logits_c, weight, out_dtype=torch.float32).to(hidden.dtype)
            if need_dw:
                if dw is None:
                    dw = torch.mm(logits_c.t(), h_c, out_dtype=torch.float32)
                else:
                    torch.addmm(dw, logits_c.t(), h_c, out_dtype=torch.float32, out=dw)
            if need_db:
                db.add_(logits_c.sum(dim=0, dtype=torch.float32))
            ctx.chunks[index] = None

        return (
            dh,
            None if dw is None else dw.to(weight.dtype),
            None if db is None else db.to(bias.dtype),
            None,
            None,
            None,
        )


def _is_fusable(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, targets: torch.Tensor) -> bool:
    """Everything the kernels' grids, strides and stores assume, and nothing that would silently change the function:
    CUDA half-precision rows against a contiguous ``[V, H]`` weight of the same dtype, one target id per row."""
    if not (hidden.is_cuda and weight.is_cuda):
        return False
    if hidden.dim() != 2 or weight.dim() != 2 or targets.dim() != 1:
        return False
    if hidden.dtype not in _FUSABLE_DTYPES or weight.dtype != hidden.dtype:
        return False
    if not (hidden.is_contiguous() and weight.is_contiguous() and targets.is_contiguous()):
        return False
    if hidden.shape[1] != weight.shape[1] or targets.shape[0] != hidden.shape[0]:
        return False
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != weight.shape[0] or bias.dtype != hidden.dtype):
        return False
    return hidden.shape[0] > 0


def fused_head_logps_enabled() -> bool:
    return _ENABLED


def fused_head_logprobs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    temperature: float,
) -> torch.Tensor | None:
    """``[M]`` fp32 log-probs of one target id per row of ``hidden`` (``[M, H]``) in ``hidden @ weight.T + bias``, or
    ``None`` where the kernel does not apply (not CUDA, a dtype or a target grid outside its contract), leaving the
    caller's own path in place.

    The log-sum-exp runs over temperature-scaled logits in fp32, one sweep per row with the target's logit taken from
    the same sweep; the backward overwrites each chunk's bf16 logits with ``g·inv_temp·(1{v=t} − p)`` and takes ``dh``
    and ``dw`` off that buffer, so the head's forward GEMM is never re-run. ``dw`` accumulates in fp32 (one buffer the
    first chunk writes and later chunks add into), never in the weight's half precision.
    """
    if not _is_fusable(hidden, weight, bias, targets):
        return None
    return _FusedHeadLogprobs.apply(
        hidden,
        weight,
        bias,
        targets,
        float(temperature),
        chunk_rows_for(hidden.shape[0], weight.shape[0]),
    )
