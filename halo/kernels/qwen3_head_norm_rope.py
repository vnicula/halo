"""Fused Qwen3 q/k head-norm and RoPE in one launch per head tile, written straight into the attention's BHSD
layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_FUSABLE_DTYPES = (torch.bfloat16, torch.float16)
_MAX_HEAD_DIM = 256


@triton.jit
def _norm_rope_tile(x1, x2, w1, w2, c1, c2, s1, s2, eps, head_dim):
    """RMS-norm over both halves of a head in fp32 (weight included, never rounded), then rotate."""
    mean_sq = (tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) / head_dim
    rstd = tl.rsqrt(mean_sq + eps)
    n1 = (x1 * rstd[:, None]) * w1
    n2 = (x2 * rstd[:, None]) * w2
    return n1 * c1 - n2 * s1, n2 * c2 + n1 * s2, rstd


@triton.jit
def _norm_rope_backward_tile(x1, x2, w1, w2, g1, g2, c1, c2, s1, s2, rstd, head_dim):
    """The rotation's transpose, then RMSNorm's backward through the weight: ``rstd * (m − xh · mean(m · xh))``. Also
    the rotated cotangent (the norm's own gradient, before the weight) and ``xh``, which its weight's gradient sums."""
    xh1 = x1 * rstd[:, None]
    xh2 = x2 * rstd[:, None]
    rot1 = g1 * c1 + g2 * s2
    rot2 = g2 * c2 - g1 * s1
    m1 = rot1 * w1
    m2 = rot2 * w2
    dot = (tl.sum(m1 * xh1, 1) + tl.sum(m2 * xh2, 1)) / head_dim
    dx1 = rstd[:, None] * (m1 - xh1 * dot[:, None])
    dx2 = rstd[:, None] * (m2 - xh2 * dot[:, None])
    return dx1, dx2, rot1, rot2, xh1, xh2


# ``seq_len``, the head counts and every stride change per row shape; specialized, each class of them would compile its
# own binary. ``None`` output pointers are constant, so a compile drops their stores.
@triton.jit(
    do_not_specialize=[
        "seq_len",
        "q_sb",
        "q_ss",
        "q_sh",
        "k_sb",
        "k_ss",
        "k_sh",
        "oq_b",
        "oq_h",
        "oq_s",
        "ok_b",
        "ok_h",
        "ok_s",
        "cos_b",
        "cos_s",
        "sin_b",
        "sin_s",
    ]
)
def _qk_norm_rope_forward_kernel(
    q_ptr,
    qw_ptr,
    k_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    seq_len,
    head_dim: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_k_heads: tl.constexpr,
    q_eps,
    k_eps,
    q_sb,
    q_ss,
    q_sh,
    k_sb,
    k_ss,
    k_sh,
    oq_b,
    oq_h,
    oq_s,
    ok_b,
    ok_h,
    ok_s,
    cos_b,
    cos_s,
    sin_b,
    sin_s,
    SAVE_RSTD: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    # One program is one head's [BLOCK_S, BLOCK_HD] tile of one batch row: the second axis carries every q head then
    # every k head, so a layer's q and k normalize in one launch.
    s_offs = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    slot = tl.program_id(1)
    n_heads = n_q_heads + n_k_heads
    batch = (slot // n_heads).to(tl.int64)
    head = slot % n_heads
    s_mask = s_offs < seq_len
    d_offs = tl.arange(0, BLOCK_HD)
    half = head_dim // 2
    d_mask = d_offs < half
    mask = s_mask[:, None] & d_mask[None, :]
    cos_off = batch * cos_b + s_offs[:, None].to(tl.int64) * cos_s
    sin_off = batch * sin_b + s_offs[:, None].to(tl.int64) * sin_s
    c1 = tl.load(cos_ptr + cos_off + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_off + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_off + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_off + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if head < n_q_heads:
        row = batch * q_sb + s_offs[:, None].to(tl.int64) * q_ss + head * q_sh
        x1 = tl.load(q_ptr + row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + row + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(qw_ptr + half + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        o1, o2, rstd = _norm_rope_tile(x1, x2, w1, w2, c1, c2, s1, s2, q_eps, head_dim)
        out = batch * oq_b + head * oq_h + s_offs[:, None].to(tl.int64) * oq_s
        tl.store(out_q_ptr + out + d_offs[None, :], o1, mask=mask)
        tl.store(out_q_ptr + out + half + d_offs[None, :], o2, mask=mask)
        if SAVE_RSTD:
            tl.store(rstd_q_ptr + batch * n_q_heads * seq_len + head * seq_len + s_offs, rstd, mask=s_mask)
    else:
        k_head = head - n_q_heads
        row = batch * k_sb + s_offs[:, None].to(tl.int64) * k_ss + k_head * k_sh
        x1 = tl.load(k_ptr + row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + row + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(kw_ptr + half + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        o1, o2, rstd = _norm_rope_tile(x1, x2, w1, w2, c1, c2, s1, s2, k_eps, head_dim)
        out = batch * ok_b + k_head * ok_h + s_offs[:, None].to(tl.int64) * ok_s
        tl.store(out_k_ptr + out + d_offs[None, :], o1, mask=mask)
        tl.store(out_k_ptr + out + half + d_offs[None, :], o2, mask=mask)
        if SAVE_RSTD:
            tl.store(rstd_k_ptr + batch * n_k_heads * seq_len + k_head * seq_len + s_offs, rstd, mask=s_mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_tiles",
        "q_sb",
        "q_ss",
        "q_sh",
        "k_sb",
        "k_ss",
        "k_sh",
        "dyq_b",
        "dyq_h",
        "dyq_s",
        "dyk_b",
        "dyk_h",
        "dyk_s",
        "cos_b",
        "cos_s",
        "sin_b",
        "sin_s",
    ]
)
def _qk_norm_rope_backward_kernel(
    q_ptr,
    qw_ptr,
    k_ptr,
    kw_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dy_q_ptr,
    dy_k_ptr,
    cos_ptr,
    sin_ptr,
    dx_q_ptr,
    dx_k_ptr,
    dw_q_ptr,
    dw_k_ptr,
    seq_len,
    head_dim: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_k_heads: tl.constexpr,
    n_tiles,
    q_sb,
    q_ss,
    q_sh,
    k_sb,
    k_ss,
    k_sh,
    dyq_b,
    dyq_h,
    dyq_s,
    dyk_b,
    dyk_h,
    dyk_s,
    cos_b,
    cos_s,
    sin_b,
    sin_s,
    COMPUTE_DXQ: tl.constexpr,
    COMPUTE_DWQ: tl.constexpr,
    COMPUTE_DXK: tl.constexpr,
    COMPUTE_DWK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    s_offs = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    tile = tl.program_id(0)
    slot = tl.program_id(1)
    n_heads = n_q_heads + n_k_heads
    batch = (slot // n_heads).to(tl.int64)
    head = slot % n_heads
    s_mask = s_offs < seq_len
    d_offs = tl.arange(0, BLOCK_HD)
    half = head_dim // 2
    d_mask = d_offs < half
    mask = s_mask[:, None] & d_mask[None, :]
    cos_off = batch * cos_b + s_offs[:, None].to(tl.int64) * cos_s
    sin_off = batch * sin_b + s_offs[:, None].to(tl.int64) * sin_s
    c1 = tl.load(cos_ptr + cos_off + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cos_off + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + sin_off + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + sin_off + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if head < n_q_heads:
        row = batch * q_sb + s_offs[:, None].to(tl.int64) * q_ss + head * q_sh
        dyrow = batch * dyq_b + head * dyq_h + s_offs[:, None].to(tl.int64) * dyq_s
        x1 = tl.load(q_ptr + row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(q_ptr + row + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(qw_ptr + half + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g1 = tl.load(dy_q_ptr + dyrow + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(dy_q_ptr + dyrow + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_q_ptr + batch * n_q_heads * seq_len + head * seq_len + s_offs, mask=s_mask, other=1.0)
        dx1, dx2, rot1, rot2, xh1, xh2 = _norm_rope_backward_tile(
            x1, x2, w1, w2, g1, g2, c1, c2, s1, s2, rstd, head_dim
        )
        if COMPUTE_DXQ:
            tl.store(dx_q_ptr + row + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_q_ptr + row + half + d_offs[None, :], dx2, mask=mask)
        if COMPUTE_DWQ:
            dwrow = (batch * n_q_heads + head) * n_tiles + tile
            tl.store(dw_q_ptr + dwrow * head_dim + d_offs, tl.sum(rot1 * xh1, 0), mask=d_mask)
            tl.store(dw_q_ptr + dwrow * head_dim + half + d_offs, tl.sum(rot2 * xh2, 0), mask=d_mask)
    else:
        k_head = head - n_q_heads
        row = batch * k_sb + s_offs[:, None].to(tl.int64) * k_ss + k_head * k_sh
        dyrow = batch * dyk_b + k_head * dyk_h + s_offs[:, None].to(tl.int64) * dyk_s
        x1 = tl.load(k_ptr + row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_ptr + row + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(kw_ptr + half + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g1 = tl.load(dy_k_ptr + dyrow + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(dy_k_ptr + dyrow + half + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_k_ptr + batch * n_k_heads * seq_len + k_head * seq_len + s_offs, mask=s_mask, other=1.0)
        dx1, dx2, rot1, rot2, xh1, xh2 = _norm_rope_backward_tile(
            x1, x2, w1, w2, g1, g2, c1, c2, s1, s2, rstd, head_dim
        )
        if COMPUTE_DXK:
            tl.store(dx_k_ptr + row + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_k_ptr + row + half + d_offs[None, :], dx2, mask=mask)
        if COMPUTE_DWK:
            dwrow = (batch * n_k_heads + k_head) * n_tiles + tile
            tl.store(dw_k_ptr + dwrow * head_dim + d_offs, tl.sum(rot1 * xh1, 0), mask=d_mask)
            tl.store(dw_k_ptr + dwrow * head_dim + half + d_offs, tl.sum(rot2 * xh2, 0), mask=d_mask)


def _forward_launch(q, qw, k, kw, cos, sin, q_eps, k_eps, save_rstd: bool):
    batch, seq_len, n_q_heads, head_dim = q.shape
    n_k_heads = k.shape[2]
    out_q = torch.empty((batch, n_q_heads, seq_len, head_dim), dtype=q.dtype, device=q.device)
    out_k = torch.empty((batch, n_k_heads, seq_len, head_dim), dtype=k.dtype, device=k.device)
    rstd_q = torch.empty((batch, n_q_heads, seq_len), dtype=torch.float32, device=q.device) if save_rstd else None
    rstd_k = torch.empty((batch, n_k_heads, seq_len), dtype=torch.float32, device=k.device) if save_rstd else None
    block_s = 16 if seq_len < 512 else 32
    _qk_norm_rope_forward_kernel[(triton.cdiv(seq_len, block_s), batch * (n_q_heads + n_k_heads))](
        q,
        qw,
        k,
        kw,
        cos,
        sin,
        out_q,
        out_k,
        rstd_q,
        rstd_k,
        seq_len,
        head_dim,
        n_q_heads,
        n_k_heads,
        q_eps,
        k_eps,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        out_q.stride(0),
        out_q.stride(1),
        out_q.stride(2),
        out_k.stride(0),
        out_k.stride(1),
        out_k.stride(2),
        0 if cos.shape[0] == 1 else cos.stride(0),
        cos.stride(1),
        0 if sin.shape[0] == 1 else sin.stride(0),
        sin.stride(1),
        SAVE_RSTD=save_rstd,
        BLOCK_S=block_s,
        BLOCK_HD=triton.next_power_of_2(head_dim // 2),
        # Measured (compete/tools/sweep_qk_norm_rope_warps.py, 2026-12-12): 8 warps win the wide-tile
        # forward (S=3277) by ~8%; below ~2048 tokens 4 is as good or better.
        num_warps=8 if seq_len >= 2048 else 4,
    )
    return out_q, out_k, rstd_q, rstd_k


def _backward_launch(q, qw, k, kw, rstd_q, rstd_k, dy_q, dy_k, cos, sin, flags):
    compute_dxq, compute_dwq, compute_dxk, compute_dwk = flags
    batch, seq_len, n_q_heads, head_dim = q.shape
    n_k_heads = k.shape[2]
    block_s = 32 if seq_len < 1024 else 64
    n_tiles = triton.cdiv(seq_len, block_s)
    dx_q = torch.empty_like(q) if compute_dxq else None
    dx_k = torch.empty_like(k) if compute_dxk else None
    dw_q = (
        torch.empty((batch * n_q_heads * n_tiles, head_dim), dtype=torch.float32, device=q.device)
        if compute_dwq
        else None
    )
    dw_k = (
        torch.empty((batch * n_k_heads * n_tiles, head_dim), dtype=torch.float32, device=k.device)
        if compute_dwk
        else None
    )
    _qk_norm_rope_backward_kernel[(n_tiles, batch * (n_q_heads + n_k_heads))](
        q,
        qw,
        k,
        kw,
        rstd_q,
        rstd_k,
        dy_q,
        dy_k,
        cos,
        sin,
        dx_q,
        dx_k,
        dw_q,
        dw_k,
        seq_len,
        head_dim,
        n_q_heads,
        n_k_heads,
        n_tiles,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        dy_q.stride(0),
        dy_q.stride(1),
        dy_q.stride(2),
        dy_k.stride(0),
        dy_k.stride(1),
        dy_k.stride(2),
        0 if cos.shape[0] == 1 else cos.stride(0),
        cos.stride(1),
        0 if sin.shape[0] == 1 else sin.stride(0),
        sin.stride(1),
        COMPUTE_DXQ=compute_dxq,
        COMPUTE_DWQ=compute_dwq,
        COMPUTE_DXK=compute_dxk,
        COMPUTE_DWK=compute_dwk,
        BLOCK_S=block_s,
        BLOCK_HD=triton.next_power_of_2(head_dim // 2),
        # Measured (compete/tools/sweep_qk_norm_rope_warps.py, 2026-12-12): the 64-token-tile backward
        # wants 8 warps — S=3277 bwd 0.397→0.140 ms, S=1084 0.220→0.135; at the small widths 4 wins.
        num_warps=8 if seq_len >= 1024 else 4,
    )
    return dx_q, dx_k, dw_q, dw_k


class _Qwen3QKNormRope(torch.autograd.Function):
    """``qwen3_qk_head_norm_rope`` over the kernels; the backward reloads q and k from the saved BSHD tensors."""

    @staticmethod
    def forward(ctx, q, qw, k, kw, cos, sin, q_eps, k_eps):
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if cos.stride(-1) != 1:
            cos = cos.contiguous()
        if sin.stride(-1) != 1:
            sin = sin.contiguous()
        needs_backward = any(ctx.needs_input_grad[:4])
        out_q, out_k, rstd_q, rstd_k = _forward_launch(q, qw, k, kw, cos, sin, q_eps, k_eps, needs_backward)
        if needs_backward:
            ctx.save_for_backward(q, qw, k, kw, rstd_q, rstd_k, cos, sin)
        return out_q, out_k

    @staticmethod
    def backward(ctx, dy_q, dy_k):
        q, qw, k, kw, rstd_q, rstd_k, cos, sin = ctx.saved_tensors
        if dy_q.stride(-1) != 1:
            dy_q = dy_q.contiguous()
        if dy_k.stride(-1) != 1:
            dy_k = dy_k.contiguous()
        flags = tuple(bool(flag) for flag in ctx.needs_input_grad[:4])
        dx_q, dx_k, dw_q, dw_k = _backward_launch(q, qw, k, kw, rstd_q, rstd_k, dy_q, dy_k, cos, sin, flags)
        return (
            dx_q,
            None if dw_q is None else dw_q.sum(0).to(qw.dtype),
            dx_k,
            None if dw_k is None else dw_k.sum(0).to(kw.dtype),
            None,
            None,
            None,
            None,
        )


def _reference_block(x, weight, eps, cos, sin):
    """The same math in torch, fp32 throughout with one round at the store; BHSD output. The rotation pairs element
    ``d`` with ``d + D/2``, so an odd head width has no rotation to reproduce — the guard keeps those off the kernel,
    and here they raise rather than pair unequal halves."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    if head_dim % 2:
        raise ValueError(f"qwen3's half-head rotation needs an even head_dim, got {head_dim}")
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    mean_sq = (x1.pow(2).sum(-1) + x2.pow(2).sum(-1)) / head_dim
    rstd = torch.rsqrt(mean_sq + eps)
    n1 = (x1 * rstd.unsqueeze(-1)) * weight[:half].float()
    n2 = (x2 * rstd.unsqueeze(-1)) * weight[half:].float()
    c1 = cos.float()[..., :half].unsqueeze(-2)
    c2 = cos.float()[..., half:].unsqueeze(-2)
    s1 = sin.float()[..., :half].unsqueeze(-2)
    s2 = sin.float()[..., half:].unsqueeze(-2)
    out = torch.cat((n1 * c1 - n2 * s1, n2 * c2 + n1 * s2), dim=-1)
    return out.to(x.dtype).transpose(1, 2)


def _is_fusable(q, qw, k, kw, cos, sin) -> bool:
    """Everything the kernel's grid and stores assume, and nothing that would silently change the function."""
    if not all(tensor.is_cuda for tensor in (q, qw, k, kw, cos, sin)):
        return False
    if q.dim() != 4 or k.dim() != 4:
        return False
    batch, seq_len, _, head_dim = q.shape
    if q.shape[:2] != k.shape[:2] or k.shape[-1] != head_dim:
        return False
    if head_dim % 2 or not 0 < head_dim <= _MAX_HEAD_DIM:
        return False
    if q.dtype != k.dtype or q.dtype not in _FUSABLE_DTYPES:
        return False
    if cos.dim() != 3 or cos.shape != sin.shape:
        return False
    if cos.shape[-1] != head_dim or cos.shape[1] != seq_len or cos.shape[0] not in (1, batch):
        return False
    if q.numel() == 0 or k.numel() == 0:
        return False
    return qw.shape == (head_dim,) and kw.shape == (head_dim,)


def qwen3_qk_head_norm_rope(q_bshd, q_weight, k_bshd, k_weight, cos, sin, q_eps, k_eps):
    """Qwen3's per-head RMSNorm on q and k, then RoPE, in one kernel, from BSHD projections to BHSD attention states.

    ``q_bshd``/``k_bshd`` are ``[B, S, H, D]`` contiguous-last-dim, the weights ``[D]``, ``cos``/``sin`` ``[1, S, D]``
    or ``[B, S, D]``. Every element is carried in fp32 from the load to the store, where it is rounded to the input
    dtype once: no ``.to(bf16).to(fp32)`` round-trip is expressible in plain Triton — its compiler contracts the pair
    into a native bf16 FMA — and this stack does not want that emulation. The backward recomputes the rope and the norm
    from the saved BSHD inputs and the saved fp32 ``rstd``, and reduces the weight's per-tile fp32 partials.

    Anything outside the kernel's contract (not CUDA, another dtype, an odd or wide head) takes the torch fallback,
    which computes the same fp32-throughout math and returns the same BHSD layout.
    """
    if not _is_fusable(q_bshd, q_weight, k_bshd, k_weight, cos, sin):
        return (
            _reference_block(q_bshd, q_weight, q_eps, cos, sin),
            _reference_block(k_bshd, k_weight, k_eps, cos, sin),
        )
    return _Qwen3QKNormRope.apply(q_bshd, q_weight, k_bshd, k_weight, cos, sin, float(q_eps), float(k_eps))
