"""DWD (Decoding Without a Decoder) pixel head for MiniMax-H3 fl2va.

Used by the pi-H3 turbo adapter: at the end of a sampling round the packed
final-layer features are normed by a dedicated output modulation, selected to
the generated video rows, and decoded straight to pixel frames here — the
video VAE never loads.

Structure follows the upstream pi-H3 implementation (c) 2026 Hansheng
Chen. Adapted to this fork: plain torch ops (the tuned kernels attach
later), flash varlen on CUDA and masked SDPA elsewhere, and this module owns
only the decode side (no training heads, no backend registry).

All head weights arrive per sampling round from the adapter file and are
freed at the round boundary; nothing in this module is resident during
training.
"""

import math
import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vae import FeedForward, RMSNormFP32

# Sol-H3-VAE decoder constants (the head is the last layers of that decoder;
# they must match the pretrained geometry the adapter was trained against)
NUM_HEADS = 32
HEAD_DIM = 64
DIM = NUM_HEADS * HEAD_DIM
FFN_MULT = 4
NORM_EPS = 1e-5
NUM_REGISTER_TOKENS = 4
ROPE_THETA = 100.0
ROPE_DIM = int(HEAD_DIM * 0.75)
WINDOW = 16  # spatial window in Sol tokens; odd layers shift it by half
BLOCK = 5  # latent frames per native block (17 video frames)
T_SHIFT = 2  # temporal window shift of odd layers
TIME_NORM = 5
PATCH, PATCH_T, OUT_CH = 16, 4, 3
FRAMES_TO_TRIM = 3  # frames dropped from the first latent of every block
FF_ROWS_CHUNK = 8192  # token rows per FF chunk
DWD_NORM_CHUNK_ROWS = 2048  # rows per norm chunk


def _rope(T, H, W, s, st, device):
    """cos/sin (1, T*H*W, 1, ROPE_DIM // 2) for tokens in (T, H, W) order
    with window-local time and space ids for shifts (st, s)."""
    lt = ((torch.arange(T, device=device) + st) % BLOCK).float()
    ly = ((torch.arange(H, device=device) + s) % WINDOW).float()
    lx = ((torch.arange(W, device=device) + s) % WINDOW).float()
    t = (lt + 0.5) / TIME_NORM * 2 - 1
    hy = (ly + 0.5) / WINDOW * 2 - 1
    wx = (lx + 0.5) / WINDOW * 2 - 1
    grid = torch.stack(torch.meshgrid(t, hy, wx, indexing="ij"), -1).reshape(1, -1, 3)
    inv_freq = 1.0 / ROPE_THETA ** torch.arange(
        0, 1, 6 / ROPE_DIM, dtype=torch.float32, device=device
    )
    angles = 2.0 * math.pi * grid[:, :, :, None] * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3).unsqueeze(2)
    return angles.cos(), angles.sin()


def _rotate_(x, emb):
    """Rotary applied in place to (..., heads, head_dim) x; the first ROPE_DIM
    channels rotate (24-angle halves), the rest pass through. Rounds like the
    out-of-place x*cos + rotate_half(x)*sin in x's dtype, and only ever touches
    rows the caller owns (the fresh norm_q/norm_k outputs)."""
    cos, sin = (t.to(x.dtype) for t in emb)
    half = cos.size(-1)
    first, second = x[..., :half], x[..., half : 2 * half]
    first_sin, second_sin = first * sin, second * sin
    first.mul_(cos).sub_(second_sin)
    second.mul_(cos).add_(first_sin)


def _pack(rows, valid, total):
    """The ``total`` valid entries of (b, n, L) index rows in (b, n, slot)
    order, plus the cu_seqlens of those sequences."""
    flat_valid = valid.expand(rows.shape).flatten(0, 1)
    order = flat_valid.logical_not().flatten().to(torch.int8).argsort(stable=True)[:total]
    packed = rows.flatten()[order]
    cu = F.pad(flat_valid.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
    return packed, cu


def use_padded_attention(device, dtype):
    """Masked SDPA (padded windows) where flash varlen cannot run: CPU,
    pre-SM80, or non-16-bit storage; H3_VARLEN_ATTN=0 restores padded on
    demand (same escape the model's packed attention honors)."""
    if os.environ.get("H3_VARLEN_ATTN", "1") == "0":
        return True
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return True
    return (
        torch.cuda.get_device_capability(device) < (8, 0)
        or not torch.backends.cuda.is_flash_attention_available()
    )


def _rmsnorm_chunked(x, norm, fp32=True, chunk_rows=DWD_NORM_CHUNK_ROWS):
    out = torch.empty_like(x)
    weight = None if norm.weight is None else norm.weight
    if fp32:
        weight = None if weight is None else weight.float()
    elif weight is not None and weight.dtype != x.dtype:
        weight = weight.to(x.dtype)
    for lo in range(0, x.shape[0], chunk_rows):
        hi = min(lo + chunk_rows, x.shape[0])
        if fp32:
            out[lo:hi] = F.rms_norm(
                x[lo:hi].float(), norm.normalized_shape, weight, norm.eps
            ).to(x.dtype)
        else:
            out[lo:hi] = F.rms_norm(
                x[lo:hi], norm.normalized_shape, weight, norm.eps
            )
    return out


def _rmsnorm_inplace_(slot, norm, fp32=True, chunk_rows=DWD_NORM_CHUNK_ROWS):
    weight = None if norm.weight is None else norm.weight
    if fp32:
        weight = None if weight is None else weight.float()
    elif weight is not None and weight.dtype != slot.dtype:
        weight = weight.to(slot.dtype)
    for lo in range(0, slot.shape[0], chunk_rows):
        hi = min(lo + chunk_rows, slot.shape[0])
        x = slot[lo:hi]
        if fp32:
            y = F.rms_norm(
                x.float(), norm.normalized_shape, weight, norm.eps
            ).to(x.dtype)
        else:
            y = F.rms_norm(x, norm.normalized_shape, weight, norm.eps)
        x.copy_(y)


class SolAttention(nn.Module):
    """Fused qkv attention for the window/global token mix."""

    def __init__(self, norm_fp32=True):
        super().__init__()
        self.norm_fp32 = bool(norm_fp32)
        self.to_qkv = nn.Linear(DIM, 3 * DIM)
        self.to_out = nn.Linear(DIM, DIM)
        self.norm_q = RMSNormFP32(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)
        self.norm_k = RMSNormFP32(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)

    def qkv(self, h):
        qkv = self.to_qkv(h).view(*h.shape[:-1], NUM_HEADS, 3, HEAD_DIM)
        q = self.norm_q(qkv[..., 0, :])
        k = self.norm_k(qkv[..., 1, :])
        return q, k, qkv[..., 2, :]

    def qkv_norm(self, rows, norm):
        out = torch.empty(
            (rows.shape[0], 3 * DIM), device=rows.device, dtype=rows.dtype
        )
        for lo in range(0, rows.shape[0], DWD_NORM_CHUNK_ROWS):
            hi = min(lo + DWD_NORM_CHUNK_ROWS, rows.shape[0])
            h = _rmsnorm_chunked(
                rows[lo:hi], norm, fp32=self.norm_fp32
            )
            out[lo:hi] = self.to_qkv(h)
        qkv = out.view(*rows.shape[:-1], NUM_HEADS, 3, HEAD_DIM)
        _rmsnorm_inplace_(qkv[..., 0, :], self.norm_q, fp32=self.norm_fp32)
        _rmsnorm_inplace_(qkv[..., 1, :], self.norm_k, fp32=self.norm_fp32)
        return qkv[..., 0, :], qkv[..., 1, :], qkv[..., 2, :]

    def attend_padded(self, q, k, v, key_mask):
        """q (b, Lq, heads, dim), k/v (b, K, heads, dim), key_mask (b, K)
        -> (b*Lq, heads, dim)."""
        b = q.shape[0]
        out = F.scaled_dot_product_attention(
            q.permute(0, 2, 1, 3).float(),
            k.permute(0, 2, 1, 3).float(),
            v.permute(0, 2, 1, 3).float(),
            attn_mask=key_mask[:, None, None, :].to(torch.bool),
        ).permute(0, 2, 1, 3).reshape(b * q.shape[1], NUM_HEADS, HEAD_DIM).to(q.dtype)
        return out

    def attend_packed(self, q, k, v, cu_q, cu_k, max_q, max_k):
        """Packed valid rows (total, heads, dim) with sequence boundaries.
        The query and key sequences have different lengths here, so the
        shared-cu self-attention wrapper does not fit; the head decodes
        under no_grad, so an autograd-enabled path would be dead weight."""
        return torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k, 0.0, False, False
        )[0]


class SolBlock(nn.Module):
    """One Sol decoder layer on tokens x (B, T, H, W, D) and per-block global
    tokens g (B, nb, S, D): window attention (each window also sees the
    global tokens of the native blocks it overlaps), global attention over
    the whole native block, gated residuals."""

    def __init__(self, norm_fp32=True):
        super().__init__()
        self.norm_fp32 = bool(norm_fp32)
        self.norm1 = RMSNormFP32(DIM, eps=NORM_EPS)
        self.norm2 = RMSNormFP32(DIM, eps=NORM_EPS)
        self.scale1 = nn.Parameter(torch.zeros(DIM))
        self.scale2 = nn.Parameter(torch.zeros(DIM))
        self.attn = SolAttention(norm_fp32=norm_fp32)
        self.ff = FeedForward(DIM, mult=FFN_MULT)

    def _attn_one(self, q, k, v, idx):
        if idx["mode"] == "padded":
            return self.attn.attend_padded(
                q[idx["q_rows"]], k[idx["k_rows"]], v[idx["k_rows"]], idx["k_mask"]
            )
        return self.attn.attend_packed(
            q[idx["q_rows"]], k[idx["k_rows"]], v[idx["k_rows"]],
            idx["cu_q"], idx["cu_k"], idx["max_q"], idx["max_k"],
        )

    def forward(self, x, g, shifted, global_idx, window_idx):
        # the attention temporaries die with _attention, before the FFN
        # allocates its hidden streams (the upstream block's ordering)
        x, g = self._attention(x, g, shifted, global_idx, window_idx)
        x = self._ff_residual(x)
        g = self._ff_residual(g)
        return x, g

    def _attention(self, x, g, shifted, global_idx, window_idx):
        B, T, H, W, _ = x.shape
        nb, S = g.shape[1:3]
        s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
        rows = torch.cat([x.flatten(0, 3), g.flatten(0, 2)], dim=0)
        q, k, v = self.attn.qkv_norm(rows, self.norm1)
        del rows
        N = B * T * H * W
        rope = _rope(T, H, W, s, st, x.device)
        # rotate only the token rows, in canonical (t, h, w) order
        _rotate_(q[:N].view(B, T * H * W, NUM_HEADS, HEAD_DIM), rope)
        _rotate_(k[:N].view(B, T * H * W, NUM_HEADS, HEAD_DIM), rope)

        og = self._attn_one(q, k, v, global_idx)  # (B*nb*S, heads, dim)
        o = self._attn_one(q, k, v, window_idx)  # query rows, (b, win, slot) order
        del q, k, v  # v is a qkv view: dropping it is what frees the parent
        if window_idx.get("slot_sel") is not None:
            o = o[window_idx["slot_sel"]]  # padded mode: drop pad-slot outputs
        x_tok = x.new_zeros(N, NUM_HEADS, HEAD_DIM)
        x_tok.index_copy_(0, window_idx["slot_targets"], o)
        del o
        x = x + self.attn.to_out(x_tok.flatten(1)).view(B, T, H, W, DIM) * self.scale1
        del x_tok
        g = g + self.attn.to_out(og.flatten(1)).view(B, nb, S, DIM) * self.scale1
        del og
        return x, g

    def _ff_residual(self, x):
        """x + ff(norm2(x)) * scale2. The [rows, 4*DIM] gated stream is
        produced in row chunks so one block's no_grad decode working set is
        bounded (at 1024*1024*107 frames a full-width stream is ~6 GiB);
        silu runs in place on the gate slice, which requires the slice (not
        chunk) split the upstream block uses."""
        D = x.shape[-1]
        rows = x.reshape(-1, D)
        hidden = torch.empty_like(rows)
        for lo in range(0, rows.shape[0], FF_ROWS_CHUNK):
            hi = min(lo + FF_ROWS_CHUNK, rows.shape[0])
            if self.norm_fp32:
                h = self.norm2(rows[lo:hi].float()).to(rows.dtype)
            else:
                h = _rmsnorm_chunked(rows[lo:hi], self.norm2, fp32=False)
            gate_up = self.ff.w1(h)
            gate, up = gate_up[..., : D * FFN_MULT], gate_up[..., D * FFN_MULT :]
            F.silu(gate, inplace=True)
            hidden[lo:hi] = self.ff.w2(gate * up)
        return torch.addcmul(rows, hidden, self.scale2).view_as(x)


def build_block_args(B, T, H, W, nb, S, device, padded):
    """Indices shared by every layer, computed once per decode.

    The qkv table rows are [B*N token rows][B*nb*S global rows] with
    N = T*H*W. Returns ``(global_idx, window_flat, window_shift)`` dicts.
    A window's keys are its own tokens plus the globals of every native
    block its temporal span overlaps; a global token's keys are its whole
    native block plus its S globals. In padded mode the padded query slots
    run too and their outputs are dropped by ``slot_targets``; packed mode
    keeps only valid rows with flash varlen boundaries. ``slot_targets`` is
    the canonical token row of each retained query row, in both modes
    (global entries carry none: their outputs stay in (b, block, s) order)."""
    N = T * H * W
    GN = B * N
    batch = torch.arange(B, device=device)

    def make_entry(query_rows, key_rows, valid_q, valid_k, max_q, max_k, keep_queries):
        if padded:
            sel = valid_q.flatten().nonzero().squeeze(-1)
            return {
                "mode": "padded",
                "q_rows": query_rows.flatten(0, 1).clamp(min=0),  # (b*n, Lq) gather ids
                "k_rows": key_rows.flatten(0, 1).clamp(min=0),  # (b*n, K)
                "k_mask": valid_k.flatten(0, 1).contiguous(),
                "slot_sel": sel if keep_queries else None,
                "slot_targets": query_rows.flatten()[sel] if keep_queries else None,
            }
        total_q = int(valid_q.sum())
        total_k = int(valid_k.sum())
        q_packed, cu_q = _pack(query_rows, valid_q, total_q)
        k_packed, cu_k = _pack(key_rows, valid_k, total_k)
        return {
            "mode": "packed",
            "q_rows": q_packed,  # (total_q,) flat gather ids
            "k_rows": k_packed,
            "cu_q": cu_q,
            "cu_k": cu_k,
            "max_q": max_q,
            "max_k": max_k,
            "slot_targets": q_packed if keep_queries else None,
        }

    # --- global attention: (B*nb) sequences of S queries over block+globals
    block_tok = torch.arange(nb * BLOCK * H * W, device=device).view(nb, -1)  # (nb, BLOCKHW)
    globals_rows = torch.arange(nb * S, device=device).view(nb, S)
    tok_keys = (batch[:, None, None] * N + block_tok[None]).masked_fill(
        block_tok[None] >= N, 0
    )  # (B, nb, BLOCKHW)
    # per (b, block) sequence: keys = block tokens, then that block's globals
    g_key = torch.cat([tok_keys, GN + batch[:, None, None] * nb * S + globals_rows[None]], dim=-1)
    g_valid_k = torch.cat(
        [
            (block_tok[None] < N).expand(B, -1, -1),
            torch.ones(B, nb, S, dtype=torch.bool, device=device),
        ],
        dim=-1,
    )
    g_query = GN + batch[:, None, None] * nb * S + globals_rows[None].expand(B, -1, -1)
    global_idx = make_entry(
        g_query, g_key,
        torch.ones(B, nb, S, dtype=torch.bool, device=device),
        g_valid_k, S, BLOCK * H * W + S, keep_queries=False,
    )
    # padded attend returns (B*nb, S) flattened rows = (B*nb*S) order matches
    # the g tensor layout; packed keeps (b, block, s) order too.

    def window_rows(s, st):
        Tp = -(-((T + st)) // BLOCK) * BLOCK
        Hp = -(-((H + s)) // WINDOW) * WINDOW
        Wp = -(-((W + s)) // WINDOW) * WINDOW
        ids_pad = torch.full((Tp, Hp, Wp), -1, dtype=torch.long, device=device)
        ids_pad[st : st + T, s : s + H, s : s + W] = (
            torch.arange(N, device=device).view(T, H, W)
        )
        nt, nh, nw = Tp // BLOCK, Hp // WINDOW, Wp // WINDOW
        L = BLOCK * WINDOW * WINDOW
        win = ids_pad.view(nt, BLOCK, nh, WINDOW, nw, WINDOW).permute(0, 2, 4, 1, 3, 5)
        token_rows = win.reshape(nt * nh * nw, L)  # (nW, L), -1 = pad slot
        slot_valid = token_rows >= 0
        blocks = [
            (max(j * BLOCK - st, 0) // BLOCK, (min((j + 1) * BLOCK - st, T) - 1) // BLOCK)
            for j in range(nt)
        ]
        grows = torch.tensor(
            [[b * S + i for b in (b0, b1) for i in range(S)] for b0, b1 in blocks],
            dtype=torch.long, device=device,
        )  # (nt, 2S)
        gvalid = torch.tensor(
            [[True] * S + [b1 != b0] * S for b0, b1 in blocks],
            dtype=torch.bool, device=device,
        )
        grows = grows[:, None, None].expand(nt, nh, nw, 2 * S).reshape(nt * nh * nw, 2 * S)
        gvalid = gvalid[:, None, None].expand(nt, nh, nw, 2 * S).reshape(nt * nh * nw, 2 * S)
        q_rows = batch[:, None, None] * N + token_rows[None].expand(B, -1, -1)  # (B, nW, L)
        # keys per (b, window) sequence: the window's tokens, then globals
        key_rows = torch.cat(
            [
                token_rows[None].expand(B, -1, -1),
                GN + batch[:, None, None] * nb * S + grows[None].expand(B, -1, -1),
            ],
            dim=-1,
        )  # (B, nW, L + 2S)
        valid_k = torch.cat(
            [slot_valid[None].expand(B, -1, -1), gvalid[None].expand(B, -1, -1)], dim=-1
        )
        valid_q = slot_valid[None].expand(B, -1, -1)
        return make_entry(q_rows, key_rows, valid_q, valid_k, L, L + 2 * S, keep_queries=True)

    return global_idx, window_rows(0, 0), window_rows(WINDOW // 2, T_SHIFT)


class DWDNormOut(nn.Module):
    """Second output modulation for the pixel path: non-affine LayerNorm +
    (scale, shift) from the timestep embedding (silu'd), same table addressing
    as the native final layer. Its chunk order is scale-first, unlike the
    native final layer's shift-first: the adapter's weights were trained in
    that order, so a swap would silently produce wrong pixels. The linear
    computes in float32 for the same reason as the other adaln projections:
    pruned checkpoints store these weights fp16 and the products overflow its
    65504 ceiling. The linear initializes to zero (identity modulation) unless
    the adapter supplies weights."""

    def __init__(self, hidden: int, t_dim: int, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, eps=eps, elementwise_affine=False)
        self.linear = nn.Linear(t_dim, 2 * hidden)

    def forward(
        self,
        hidden_states,
        temb,
        timestep_indices,
        row_indices=None,
        out_dtype=torch.float32,
        chunk_rows=DWD_NORM_CHUNK_ROWS,
    ):
        emb = F.linear(
            F.silu(temb).float(),
            self.linear.weight.float(),
            self.linear.bias.float() if self.linear.bias is not None else None,
        )
        scale, shift = emb.chunk(2, dim=-1)
        b, s, d = hidden_states.shape
        n_rows = row_indices.numel() if row_indices is not None else s
        out = torch.empty(
            (b, n_rows, d), device=hidden_states.device, dtype=out_dtype
        )
        for lo in range(0, n_rows, chunk_rows):
            hi = min(lo + chunk_rows, n_rows)
            if row_indices is not None:
                rows = row_indices[lo:hi]
                xs = hidden_states.index_select(1, rows)
                idx = timestep_indices.index_select(1, rows)
            else:
                xs = hidden_states[:, lo:hi]
                idx = timestep_indices[:, lo:hi]
            y = self.norm(xs.float()) * (1.0 + scale[idx]) + shift[idx]
            out[:, lo:hi] = y.to(out_dtype)
        return out


class DWDHead(nn.Module):
    """Direct pixel prediction from final-layer features on a (t, h, w)
    transformer-token grid: linear feature expansion to the Sol-token grid
    (one Sol token per latent frame position), the Sol window layers, and the
    paired frame/first-frame pixel projections.

    ``pixel_patch_size`` / ``first_frame_pixel_patch_size`` are the per-token
    pixel volumes the adapter was trained with; the geometry asserts below
    keep a mismatched adapter from silently decoding."""

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 8,
        pixel_patch_size: Tuple[int, int, int] = (4, 32, 32),
        first_frame_pixel_patch_size: Tuple[int, int, int] = (1, 32, 32),
        first_frame_period: int = BLOCK,
        norm_fp32: bool = True,
    ):
        super().__init__()
        self.norm_fp32 = bool(norm_fp32)
        p_t, src_h, src_w = pixel_patch_size
        assert p_t == PATCH_T and src_h % PATCH == 0 and src_w % PATCH == 0, (
            f"pixel_patch_size must cover whole Sol tokens, got {pixel_patch_size}"
        )
        assert (
            tuple(first_frame_pixel_patch_size) == (PATCH_T - FRAMES_TO_TRIM, src_h, src_w)
            and first_frame_period == BLOCK
        ), "the pixel geometry must follow Sol frame trimming at every 5-frame block"
        self.expansion = (src_h // PATCH, src_w // PATCH)
        self.feature_expand = nn.Linear(in_channels, DIM * self.expansion[0] * self.expansion[1])
        self.register_tokens = nn.Parameter(torch.zeros(1, NUM_REGISTER_TOKENS, DIM))
        self.blocks = nn.ModuleList(
            [SolBlock(norm_fp32=norm_fp32) for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(DIM, eps=NORM_EPS)
        self.proj_out = nn.Linear(DIM, OUT_CH * PATCH_T * PATCH * PATCH)
        self.first_frame_proj_out = nn.Linear(
            DIM, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH
        )

    @torch.no_grad()
    def forward(self, features, token_grid_size):
        """(B, t*h*w, in_channels) features on the (t, h, w) token grid ->
        (B, F, 3, 16*h_sol, 16*w_sol) head-native pixels; apply PixelAffine
        for the [-1, 1] the sample savers expect."""
        B = features.size(0)
        t, h, w = token_grid_size
        e_h, e_w = self.expansion
        x = self.feature_expand(features.to(self.register_tokens.dtype))
        x = (
            x.view(B, t, h, w, e_h, e_w, DIM)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .reshape(B, t, h * e_h, w * e_w, DIM)
        )
        return self.decode(x)

    def decode(self, x):
        B, T, H, W, _ = x.shape
        nb = (T + BLOCK - 1) // BLOCK
        S = NUM_REGISTER_TOKENS + 1
        g = torch.cat(
            [self.register_tokens.expand(B, -1, -1), x.new_zeros(B, 1, DIM)], dim=1
        )
        g = g.unsqueeze(1).expand(B, nb, -1, -1).contiguous().to(x.dtype)
        padded = use_padded_attention(x.device, x.dtype)
        global_idx, window_flat, window_shift = build_block_args(
            B, T, H, W, nb, S, x.device, padded
        )
        for index, block in enumerate(self.blocks):
            shifted = index % 2 == 1
            x, g = block(
                x, g, shifted, global_idx, window_shift if shifted else window_flat
            )
        x = self.norm_out(x).to(self.proj_out.weight.dtype)
        num_chunks, tail = divmod(T, BLOCK)
        out = None
        if num_chunks:
            out = self._project_pixels(
                x[:, : num_chunks * BLOCK].unflatten(1, (num_chunks, BLOCK))
            ).flatten(1, 2)
        if tail:
            end = self._project_pixels(x[:, num_chunks * BLOCK :].unsqueeze(1)).flatten(1, 2)
            out = torch.cat((out, end), dim=1) if num_chunks else end
        return out

    def _project_pixels(self, x):
        """(B, n, t, H, W, D) -> (B, n, F, 3, 16H, 16W)."""
        B, n, t, H, W, _ = x.shape
        first = self.first_frame_proj_out(x[:, :, :1])
        first = first.view(B, n, H, W, OUT_CH, PATCH_T - FRAMES_TO_TRIM, PATCH, PATCH).permute(
            0, 1, 5, 4, 2, 6, 3, 7
        ).reshape(B, n, PATCH_T - FRAMES_TO_TRIM, OUT_CH, H * PATCH, W * PATCH)
        if t > 1:
            rest = self.proj_out(x[:, :, 1:])
            rest = rest.view(
                B, n, t - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH
            ).permute(0, 1, 2, 6, 5, 3, 7, 4, 8).reshape(
                B, n, (t - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH
            )
            first = torch.cat((first, rest), dim=2)
        return first


class PixelAffine:
    """Adapter-side pixel normalization: the head predicts in a calibrated
    RGB space, and decode maps it back and clamps to the [-1, 1] the sample
    savers expect. Constants come from the adapter; overrides are config."""

    DEFAULT_MEAN = (-0.03, -0.088, -0.188)
    DEFAULT_STD = (0.458, 0.448, 0.45)

    def __init__(self, mean=DEFAULT_MEAN, std=DEFAULT_STD):
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)
        self._on_device = {}

    def _device_pair(self, device):
        pair = self._on_device.get(device)
        if pair is None:
            pair = (
                self.mean.to(device).reshape(1, 1, -1, 1, 1),
                self.std.to(device).reshape(1, 1, -1, 1, 1),
            )
            self._on_device[device] = pair
        return pair

    def decode(self, pixels: torch.Tensor) -> torch.Tensor:
        mean, std = self._device_pair(pixels.device)
        return (pixels.float() * std + mean).clamp(-1, 1)

    def decode_uint8_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, F, C, H, W) head-native pixels -> (F, H, W, C) uint8 on CPU."""
        mean, std = self._device_pair(pixels.device)
        b, f, c, h, w = pixels.shape
        frames = torch.empty((f, h, w, c), dtype=torch.uint8)
        frame_elems = max(1, c * h * w)
        chunk_f = max(1, min(f, (8 * 1024 * 1024) // frame_elems))
        for lo in range(0, f, chunk_f):
            hi = min(lo + chunk_f, f)
            chunk = (pixels[:, lo:hi].float() * std + mean).clamp(-1, 1)
            chunk = ((chunk + 1.0) * 127.5).round().to(torch.uint8)
            frames[lo:hi] = chunk[0].permute(0, 2, 3, 1).cpu()
        return frames
