"""Autograd wrapper around torch's flash-attention varlen kernels (ideogram4).

The packed sequence's block-diagonal segment structure is expressed as
contiguous cu_seqlens ranges instead of an (B, 1, L, L) attn_mask: a
non-null mask disqualifies the flash kernels and forces the masked
mem-efficient path, whose backward is several times the cost at this
model's shapes. The kernels are the aten pytorch_flash class, validated
at this model's 18x256 head shape on this fleet.

q/k/v: (total_tokens, H, D) packed; cu: (n_groups + 1,) int32 offsets;
max_len: python int.
"""

import os

import torch

_VARLEN_OK = os.environ.get("IDEO_VARLEN_ATTN", "1") != "0"
_notice = False


class _FlashVarlen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu, max_len, scale):
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            cu,
            cu,
            max_len,
            max_len,
            0.0,
            False,
            False,
            scale=scale,
        )
        ctx.save_for_backward(q, k, v, out, lse, rng_state, unused)
        ctx.cu = cu
        ctx.max_len = max_len
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            ctx.cu,
            ctx.cu,
            ctx.max_len,
            ctx.max_len,
            0.0,
            False,
            rng_state,
            unused,
            scale=ctx.scale,
        )
        return dq, dk, dv, None, None, None


def varlen_ok() -> bool:
    return _VARLEN_OK


def flash_varlen_sdpa(q, k, v, cu, max_len, scale):
    """(nnz,H,D) packed inputs -> (nnz,H,D) out; exact block-diagonal semantics."""
    global _notice
    out = _FlashVarlen.apply(q, k, v, cu, max_len, scale)
    if not _notice:
        _notice = True
        print(
            "[ideogram-varlen] packed flash attention active (segment groups "
            "on the flash kernels; IDEO_VARLEN_ATTN=0 restores the masked "
            "mem-efficient path)"
        )
    return out
