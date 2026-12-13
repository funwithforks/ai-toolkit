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

SENSENOVA_ROPE_FUSE=0 restores the eager path (kill switch for A/B). A
launch failure prints once with the real shapes and falls back to eager --
never silent.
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
    and os.environ.get("SENSENOVA_ROPE_FUSE", "1") != "0"
)
_engaged = False

D = 128  # head_dim; the partner arithmetic is specific to this layout
T_HALF = 64  # t occupies [0,64), the h/w quarters occupy [64,128)

if _HAS_TRITON:

    @triton.jit
    def _rope_kernel(
        x_ptr, y_ptr, c_ptr, s_ptr,
        n_rows,               # B*H*L
        L,                    # sequence length
        HL,                   # H*L (rows per batch item)
        D_: tl.constexpr,     # row width (head_dim)
        TH: tl.constexpr,     # t/hw segment boundary
        MODE: tl.constexpr,   # 0 forward, 1 backward
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, D_)
        # rotate-half partner: t pairs across 32 (half of its 64-wide span),
        # h/w pair across 16 (half of their 32-wide spans)
        part = tl.where(cols < TH, cols ^ (TH // 2), cols ^ ((D_ - TH) // 4))
        l = pid % L
        b = pid // HL
        base = pid * D_
        tbase = (b * L + l) * D_
        x = tl.load(x_ptr + base + cols).to(tl.float32)
        xp = tl.load(x_ptr + base + part).to(tl.float32)
        c = tl.load(c_ptr + tbase + cols).to(tl.float32)
        if MODE == 0:
            s = tl.load(s_ptr + tbase + cols).to(tl.float32)
        else:
            # dx[i] = dy[i]*cos[i] + dy[p(i)]*sin[p(i)]
            s = tl.load(s_ptr + tbase + part).to(tl.float32)
        # round each product to the storage dtype before the add, matching
        # the separate bf16 kernels of the eager chain (no FMA contraction)
        m1 = (x * c).to(y_ptr.dtype.element_ty).to(tl.float32)
        m2 = (xp * s).to(y_ptr.dtype.element_ty).to(tl.float32)
        tl.store(y_ptr + base + cols, (m1 + m2).to(y_ptr.dtype.element_ty))

    def _launch(x4, cos, sin, mode):
        b, h, l, d = x4.shape
        x = x4.contiguous().view(-1)
        cs = cos.contiguous().view(-1)
        ss = sin.contiguous().view(-1)
        y = torch.empty_like(x)
        _rope_kernel[(b * h * l,)](
            x, y, cs, ss, b * h * l, l, h * l,
            D_=d, TH=T_HALF, MODE=mode, num_warps=4, enable_fp_fusion=False,
        )
        return y.view(x4.shape)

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
