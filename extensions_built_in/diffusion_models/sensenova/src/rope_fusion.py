"""Fused Triton RoPE for the SenseNova generation step (one launch per q/k).

Replaces the eager ``_apply_rope`` chain (x * cos + x.index_select(-1, perm)
* sin): two bf16 muls, an add and a gather materialize three full-size
temporaries per tensor per pass, over (B, 32|8, L, 128) x 42 layers x
forward+backward. The fused kernel mirrors the eager op sequence
(bf16-round each mul, bf16-round the add, no FMA contraction) so it is
bitwise identical.

Layout (this model): positions are 3-axis -- head_dim 128 = t half (64) +
h quarter (32) + w quarter (32), rotate-half inside each part, so the
partner of column c is c^32 on [0,64) and c^16 on [64,128). cos/sin arrive
as make_rope outputs (B, 1, L, 128) in the model dtype with the h/w signs
already folded into sin; the kernel broadcasts them over heads by indexing
(b, l) only.

Backward is the exact adjoint of the constant-cos/sin graph:
dx[i] = dy[i]*cos[i] + dy[p(i)]*sin[p(i)], p = the partner perm (an
involution per segment). No cos/sin grads: they come from position ids.

SENSENOVA_ROPE_FUSE=1 opts into the fused path (default off: measured
neutral-to-slightly-negative at bs1 on this card -- the Triton launch cost
offsets the per-call GPU win; revisit at larger batch). A launch failure
prints once with the real shapes and falls back to eager -- never silent.
"""

import os

import torch

from toolkit.util.kernel_report import (
    report_missing,
    reraise_if_stop_recompute,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception as _e:  # noqa: BLE001  # pragma: no cover
    _HAS_TRITON = False
    print(
        f"[sensenova.rope_fusion] triton import FAILED ({_e}); "
        "sensenova rope runs the eager path"
    )

_FUSE_OK = (
    _HAS_TRITON
    and torch.cuda.is_available()
    and os.environ.get("SENSENOVA_ROPE_FUSE", "0") == "1"
)
_engaged = False

D = 128  # head_dim; the partner arithmetic is specific to this layout
T_HALF = 64  # t occupies [0,64), the h/w quarters occupy [64,128)

if _HAS_TRITON:

    @triton.jit
    def _rope_kernel(
        x_ptr, y_ptr, c_ptr, s_ptr,
        s_b, s_h, s_l,          # x strides (row dims); last dim must be 1
        n_rows,                 # B*H*L
        L,                      # sequence length
        HL,                     # H*L (rows per batch item)
        ROWS: tl.constexpr,     # rows per program
        D_: tl.constexpr,       # row width (head_dim)
        TH: tl.constexpr,       # t/hw segment boundary
        MODE: tl.constexpr,     # 0 forward, 1 backward
    ):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        rm = rows < n_rows
        l = rows % L
        h = (rows // L) % (HL // L)
        b = rows // HL
        cols = tl.arange(0, D_)
        # rotate-half partner: t pairs across 32 (half of its 64-wide span),
        # h/w pair across 16 (half of their 32-wide spans)
        part = tl.where(cols < TH, cols ^ (TH // 2), cols ^ ((D_ - TH) // 4))
        soff = b[:, None] * s_b + h[:, None] * s_h + l[:, None] * s_l
        x = tl.load(x_ptr + soff + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        xp = tl.load(x_ptr + soff + part[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        toff = (b[:, None] * L + l[:, None]) * D_
        c = tl.load(c_ptr + toff + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        if MODE == 0:
            s = tl.load(s_ptr + toff + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        else:
            # dx[i] = dy[i]*cos[i] + dy[p(i)]*sin[p(i)]
            s = tl.load(s_ptr + toff + part[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        # round each product to the storage dtype before the add, matching
        # the separate bf16 kernels of the eager chain (no FMA contraction)
        m1 = (x * c).to(y_ptr.dtype.element_ty).to(tl.float32)
        m2 = (xp * s).to(y_ptr.dtype.element_ty).to(tl.float32)
        tl.store(y_ptr + rows[:, None] * D_ + cols[None, :],
                 (m1 + m2).to(y_ptr.dtype.element_ty), mask=rm[:, None])

    def _launch(x4, cos, sin, mode):
        b, h, l, d = x4.shape
        if x4.stride(3) != 1:
            x4 = x4.contiguous()
        cs = cos.contiguous()
        ss = sin.contiguous()
        y = torch.empty((b, h, l, d), device=x4.device, dtype=x4.dtype)
        n_rows = b * h * l
        _rope_kernel[(triton.cdiv(n_rows, 8),)](
            x4, y, cs, ss,
            x4.stride(0), x4.stride(1), x4.stride(2),
            n_rows, l, h * l,
            ROWS=8, D_=d, TH=T_HALF, MODE=mode,
            num_warps=4, enable_fp_fusion=False,
        )
        return y

    class _RopeApply(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cos, sin):
            assert not cos.requires_grad and not sin.requires_grad
            ctx.save_for_backward(cos, sin)
            return _launch(x, cos, sin, 0)

        @staticmethod
        def backward(ctx, dy):
            cos, sin = ctx.saved_tensors
            return _launch(dy, cos, sin, 1), None, None


def _banner_once(x):
    global _engaged
    if _engaged or not torch.cuda.is_available():
        return
    _engaged = True
    print(
        f"[sensenova.rope_fusion] fused rope ACTIVE: first launch "
        f"x={tuple(x.shape)} {x.dtype} "
        f"(eager control: SENSENOVA_ROPE_FUSE=0)"
    )


def fused_apply_rope(x, rope):
    """Fused replacement for ``_apply_rope``; None (caller runs eager) when
    the fused path cannot take this call. x: (B,H,L,128) bf16/fp16 CUDA;
    rope: the make_rope triple (cos, sin, perm), cos/sin (B,1,L,128)."""
    if not _FUSE_OK:
        return None
    cos, sin, _perm = rope
    if (
        x.dim() != 4
        or x.shape[-1] != D
        or x.dtype not in (torch.bfloat16, torch.float16)
        or not x.is_cuda
        or cos.shape != sin.shape
        or cos.dim() != 4
        or cos.shape[0] != x.shape[0]
        or cos.shape[1] != 1
        or cos.shape[-2:] != x.shape[-2:]
    ):
        return None
    try:
        _banner_once(x)
        return _RopeApply.apply(x, cos, sin)
    except Exception as e:  # noqa: BLE001  # any launch failure falls back, loudly
        reraise_if_stop_recompute(e)
        report_missing(
            "rope_fusion",
            f"launch failed for x{tuple(x.shape)} cos{tuple(cos.shape)} "
            f"{x.dtype}: {type(e).__name__}: {e}",
            tag="sensenova.rope_fusion",
        )
        return None
