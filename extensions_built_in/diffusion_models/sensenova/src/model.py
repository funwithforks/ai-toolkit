"""SenseNova-U1.6-8B-MoT (NEO-unify) as two toolkit modules.

One checkpoint holds a Qwen3-8B with a full second copy of every layer
(``*_mot_gen``). Split exactly like ComfyUI's loader:

- ``SenseNovaPrefixEncoder``: the understanding weights. Runs the prompt and
  the reference images once (causal text, bidirectional inside each reference)
  and returns every layer's post-norm, post-RoPE keys / values.
- ``SenseNovaTransformer``: the generation weights. Pixel tokens (32x32 px,
  16 px conv + GELU + 2D RoPE + 2x2 conv) attend to that prefix plus each other
  (no mask), a pixel-shuffle conv head returns the clean image (x0).

Key layouts are ComfyUI's (``diffusion_model.*`` / ``text_encoders.*`` minus
those prefixes), so LoRA keys line up with ComfyUI.

Positions are 3-axis (t, h, w): head_dim 128 = t half (64, theta 5e6) + h
quarter + w quarter (32 each, theta 1e4), each half with its own q/k RMSNorm.
Text tokens sit at h = w = 0 (identity rotation there).
"""

import math
import os
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.models.v2._mixin import OstrisModelMixin
from toolkit.util.liger_fusions import LIGER_OK as _LIGER_OK
from toolkit.util.liger_fusions import liger_swiglu as _liger_swiglu

from .rope_fusion import fused_apply_rope

# fused swiglu opt-in; measured neutral-to-slightly-negative at bs1 on the
# 5090 (eager silu*mul dispatches overlap better than the single launch
# saves), so it ships off and SENSENOVA_SWIGLU=1 is the A/B switch
_SWIGLU_OK = _LIGER_OK and os.environ.get("SENSENOVA_SWIGLU", "0") == "1"

PAD_ID = 151643


@dataclass
class SenseNovaParams:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_layers: int = 42
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vision_dim: int = 1024
    patch_size: int = 16
    merge_size: int = 2
    vocab_size: int = 151936
    rope_theta: float = 5000000.0
    rope_theta_hw: float = 10000.0
    rope_theta_vision: float = 10000.0
    eps: float = 1e-6
    # noise std = sqrt(tokens / 64) * noise_scale, capped; also fed to the model / cap
    noise_base_tokens: int = 64
    noise_scale: float = 1.0
    noise_scale_max: float = 16.0
    t_eps: float = 0.02

    @property
    def token_px(self) -> int:
        return self.patch_size * self.merge_size


def params_from_state_dict(state_dict, layer_prefix: str, vision_key: str):
    """Shapes only (int8 linears keep their (out, in) shape)."""
    n_layers = 1 + max(
        int(k[len(layer_prefix) :].split(".")[0])
        for k in state_dict
        if k.startswith(layer_prefix)
    )
    p = f"{layer_prefix}0."
    head_dim = 2 * state_dict[f"{p}self_attn.q_norm.weight"].shape[0]
    q_out, hidden = state_dict[f"{p}self_attn.q_proj.weight"].shape
    vision = state_dict[vision_key]
    return SenseNovaParams(
        hidden_size=hidden,
        intermediate_size=state_dict[f"{p}mlp.gate_proj.weight"].shape[0],
        num_layers=n_layers,
        num_heads=q_out // head_dim,
        num_kv_heads=state_dict[f"{p}self_attn.k_proj.weight"].shape[0] // head_dim,
        head_dim=head_dim,
        vision_dim=vision.shape[0],
        patch_size=vision.shape[-1],
    )


def resolution_noise_scale(height: int, width: int, p: SenseNovaParams) -> float:
    tokens = math.ceil(height / p.token_px) * math.ceil(width / p.token_px)
    scale = math.sqrt(tokens / p.noise_base_tokens) * p.noise_scale
    return min(scale, p.noise_scale_max)


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self._w: torch.Tensor | None = None
        self._wkey = None

    def forward(self, x):
        # the cast result is cached by weight identity and dtype (the
        # weights are frozen in training, so this is one dispatch per change)
        key = (self.weight.data_ptr(), x.dtype)
        if self._wkey != key:
            self._w = self.weight.to(x.dtype)
            self._wkey = key
        return F.rms_norm(x, (x.shape[-1],), self._w, self.eps)


def _rope_cos_sin(positions: torch.Tensor, dim: int, theta: float):
    """positions (B, L) -> fp32 cos / sin (B, 1, L, dim), rotate-half layout."""
    freqs = theta ** (
        -torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim
    )
    angles = positions.float().unsqueeze(-1) * freqs
    emb = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return emb.cos(), emb.sin()


def make_rope(indexes: torch.Tensor, p: SenseNovaParams, dtype):
    """indexes (3, B, L) of (t, h, w) -> (cos, signed sin, partner index) over
    the whole head: t on the first half, h / w on the quarters, rotate-half
    inside each part, so one gather + multiply-add applies all three."""
    hd = p.head_dim
    cos, sin, perm, offset = [], [], [], 0
    for pos, dim, theta in (
        (indexes[0], hd // 2, p.rope_theta),
        (indexes[1], hd // 4, p.rope_theta_hw),
        (indexes[2], hd // 4, p.rope_theta_hw),
    ):
        c, s = _rope_cos_sin(pos, dim, theta)
        half = dim // 2
        cos.append(c)
        sin.append(torch.cat((-s[..., :half], s[..., half:]), dim=-1))
        perm.append(offset + (torch.arange(dim, device=pos.device) + half) % dim)
        offset += dim
    return (
        torch.cat(cos, dim=-1).to(dtype),
        torch.cat(sin, dim=-1).to(dtype),
        torch.cat(perm),
    )


def _apply_rope(x, rope):
    cos, sin, perm = rope
    return x * cos + x.index_select(-1, perm) * sin


def _attention(q, k, v, mask=None, is_causal=False):
    """SDPA. Masked calls expand the kv heads: the memory-efficient kernel takes
    masks but not enable_gqa (that combination falls back to the math kernel)."""
    if mask is not None and k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True
    )


class Attention(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.p = p
        h, hd = p.hidden_size, p.head_dim
        self.q_proj = nn.Linear(h, p.num_heads * hd, bias=False)
        self.k_proj = nn.Linear(h, p.num_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(h, p.num_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(p.num_heads * hd, h, bias=False)
        self.q_norm = RMSNorm(hd // 2, p.eps)
        self.q_norm_hw = RMSNorm(hd // 2, p.eps)
        self.k_norm = RMSNorm(hd // 2, p.eps)
        self.k_norm_hw = RMSNorm(hd // 2, p.eps)
        self._qk_w: dict = {}

    def _qk(self, x, proj, norm_t, norm_hw, heads, rope):
        # RMSNorm per half head (t / hw), each with its own weight
        b, n, _ = x.shape
        half = self.p.head_dim // 2
        y = proj(x).view(b, n, heads, 2, half)
        y = F.rms_norm(y, (half,), eps=self.p.eps)
        # the stacked half-head weight only changes with the norm weights or
        # dtype; the frozen table is built once per key
        wkey = (norm_t.weight.data_ptr(), norm_hw.weight.data_ptr(), y.dtype)
        weight = self._qk_w.get(wkey)
        if weight is None:
            weight = torch.stack((norm_t.weight, norm_hw.weight)).to(y.dtype)
            self._qk_w[wkey] = weight
        y = (y * weight).view(b, n, heads, 2 * half).transpose(1, 2)
        fused = fused_apply_rope(y, rope)
        return fused if fused is not None else _apply_rope(y, rope)

    def project(self, x, rope):
        """-> q (B, H, L, D), k / v (B, KV, L, D)."""
        b, n, _ = x.shape
        p = self.p
        q = self._qk(x, self.q_proj, self.q_norm, self.q_norm_hw, p.num_heads, rope)
        k = self._qk(x, self.k_proj, self.k_norm, self.k_norm_hw, p.num_kv_heads, rope)
        v = self.v_proj(x).view(b, n, p.num_kv_heads, p.head_dim).transpose(1, 2)
        return q, k, v

    def out(self, attn):
        b, _, n, _ = attn.shape
        return self.o_proj(attn.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.gate_proj = nn.Linear(p.hidden_size, p.intermediate_size, bias=False)
        self.up_proj = nn.Linear(p.hidden_size, p.intermediate_size, bias=False)
        self.down_proj = nn.Linear(p.intermediate_size, p.hidden_size, bias=False)

    def forward(self, x):
        g = self.gate_proj(x)
        u = self.up_proj(x)
        if _SWIGLU_OK and _liger_swiglu is not None and g.is_cuda:
            h = _liger_swiglu(g, u)
        else:
            h = F.silu(g) * u
        w = self.down_proj
        q = getattr(w, "ostris_quantizer", None)
        if q is not None and getattr(w, "aitk_fpm_matrix_mult", False):
            # the checkpoint's int8_tensorwise + full_precision_matrix_mult
            # marker: this layer's matmul runs on unquantized activations
            # (W8A16), dequantized per forward through the fork's convrot
            # primitives in the same op order as the reference path
            from toolkit.util.convrot_quant import rotate

            weight = q._dequantize_rotated(w, h.dtype)
            return F.linear(rotate(h, q._rot(w)), weight, w.bias)
        return w(h)


class DecoderLayer(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.self_attn = Attention(p)
        self.mlp = MLP(p)
        self.input_layernorm = RMSNorm(p.hidden_size, p.eps)
        self.post_attention_layernorm = RMSNorm(p.hidden_size, p.eps)

    def forward_prefix(self, x, rope, mask):
        """Causal / block-causal self attention. Returns (x, k, v)."""
        q, k, v = self.self_attn.project(self.input_layernorm(x), rope)
        attn = _attention(q, k, v, mask, is_causal=mask is None)
        x = x + self.self_attn.out(attn)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, k, v

    def forward(self, x, rope, prefix_k, prefix_v, key_mask):
        """Generation: image tokens attend to [prefix | image], no causality."""
        q, k, v = self.self_attn.project(self.input_layernorm(x), rope)
        k = torch.cat((prefix_k.to(k.dtype), k), dim=2)
        v = torch.cat((prefix_v.to(v.dtype), v), dim=2)
        attn = _attention(q, k, v, key_mask)
        x = x + self.self_attn.out(attn)
        return x + self.mlp(self.post_attention_layernorm(x))


class VisionEmbeddings(nn.Module):
    """16 px conv + GELU, 2D RoPE on the patch features (x on the first half
    of the channels, y on the second, interleaved pairs), 2x2 conv to the LLM
    width. Images are (B, 3, H, W) with H, W multiples of 32."""

    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.p = p
        self.patch_embedding = nn.Conv2d(
            3, p.vision_dim, kernel_size=p.patch_size, stride=p.patch_size
        )
        self.dense_embedding = nn.Conv2d(
            p.vision_dim, p.hidden_size, kernel_size=p.merge_size, stride=p.merge_size
        )

    def _rope_2d(self, feats):
        _, c, h, w = feats.shape
        half = c // 2
        freqs = 1.0 / (
            self.p.rope_theta_vision
            ** (torch.arange(0, half, 2, device=feats.device, dtype=torch.float32) / half)
        )
        x = feats.float()

        def rotate(part, pos):
            # part (B, half, h, w), pos (h, w) -> interleaved-pair rotation
            ang = pos.float()[None, None] * freqs[None, :, None, None]
            cos, sin = ang.cos(), ang.sin()
            a, b2 = part[:, 0::2], part[:, 1::2]
            out = torch.empty_like(part)
            out[:, 0::2] = a * cos - b2 * sin
            out[:, 1::2] = a * sin + b2 * cos
            return out

        ys = torch.arange(h, device=feats.device)[:, None].expand(h, w)
        xs = torch.arange(w, device=feats.device)[None, :].expand(h, w)
        x = torch.cat((rotate(x[:, :half], xs), rotate(x[:, half:], ys)), dim=1)
        return x.to(feats.dtype)

    def forward(self, image):
        feats = F.gelu(self.patch_embedding(image.to(self.patch_embedding.weight.dtype)))
        feats = self._rope_2d(feats)
        return self.dense_embedding(feats).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    _freqs: ClassVar[dict] = {}

    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, t):
        half = self.freq_dim // 2
        fkey = (t.device, half)
        freqs = self._freqs.get(fkey)
        if freqs is None:
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(half, dtype=torch.float32, device=t.device)
                / half
            )
            self._freqs[fkey] = freqs
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class ConvDecoder(nn.Module):
    """(B, 4096, H/32, W/32) -> (B, 3, H, W): shuffle 2, conv, GELU, shuffle 2,
    conv, shuffle 8."""

    def __init__(self, p: SenseNovaParams, hidden: int = 1024):
        super().__init__()
        self.conv1 = nn.Conv2d(p.hidden_size // 4, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden // 4, 3 * (p.token_px // 4) ** 2, 3, padding=1)
        self.shuffle_last = p.token_px // 4

    def forward(self, x):
        x = F.gelu(self.conv1(F.pixel_shuffle(x, 2)))
        return F.pixel_shuffle(self.conv2(F.pixel_shuffle(x, 2)), self.shuffle_last)


# ---------------------------------------------------------------------------
# prefix (understanding weights)
# ---------------------------------------------------------------------------


def prefix_key_mask(
    lengths: list[int], full: int, image_len: int, device: torch.device
) -> torch.Tensor | None:
    """(B, 1, 1, full + image_len) bool masking the padded prefix columns;
    None when no row is padded. A pure function of the conditioning's own
    lengths and the generated image size."""
    if all(n == full for n in lengths):
        return None
    lens = torch.tensor(lengths, device=device)
    prefix_ok = torch.arange(full, device=device)[None] < lens[:, None]
    image_ok = torch.ones(len(lengths), image_len, dtype=torch.bool, device=device)
    return torch.cat((prefix_ok, image_ok), dim=1)[:, None, None]


def batch_prefix(pe, batch_size: int):
    """Batch the cached conditioning tensors the way the phase-2 embed
    entries store them (AdvancedPromptEmbeds: one tensor per batch item
    under each key, lists extended -- never padded -- by concat). Returns
    (keys, values, time, lengths): the tensors the transformer consumes,
    K/V right-padded to the batch max length. Per-item cache entries were
    each encoded alone, so their tensor shape is their real length; a
    single batched tensor per key (a live multi-prompt encode) carries
    padding and its real lengths come from the bookkeeping tensor."""
    first = pe["prefix_k_00"]
    if len(first) not in (1, batch_size):
        raise ValueError(
            f"SenseNova cached conditioning has {len(first)} tensors for "
            f"a batch of {batch_size} - the embed store and the batch disagree"
        )
    if len(first) == 1 and batch_size > 1:
        # one shared entry standing in for the whole batch: forward repeats
        # it (with lengths and time) once the image size is known
        lengths = [int(n) for t in pe["prefix_lengths"] for n in t.reshape(-1)]
    elif len(first) == 1 or all(t.shape[0] == 1 for t in first):
        lengths = [int(t.shape[2]) for t in first]
    else:
        lengths = [int(n) for t in pe["prefix_lengths"] for n in t.reshape(-1)]
    full = max(lengths)
    ragged = any(n != full for n in lengths)
    keys, values = [], []
    for i in range(SenseNovaParams().num_layers):
        for store, side in ((keys, "k"), (values, "v")):
            per_item = pe[f"prefix_{side}_{i:02d}"]
            if len(per_item) == 1:
                store.append(per_item[0])
                continue
            if not ragged:
                store.append(torch.cat(per_item, 0))
                continue
            head = per_item[0]
            out = torch.zeros(
                batch_size, head.shape[1], full, head.shape[3],
                dtype=head.dtype, device=head.device,
            )
            for b, t in enumerate(per_item):
                n = lengths[b]
                out[b, :, :n] = t[0, :, :n]
            store.append(out)
    if len(pe["prefix_time"]) == 1:
        time = pe["prefix_time"][0]
    else:
        time = torch.cat(pe["prefix_time"], 0)
    return keys, values, time, lengths


class _LanguageBackbone(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.embed_tokens = nn.Embedding(p.vocab_size, p.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(p) for _ in range(p.num_layers))
        self.norm = RMSNorm(p.hidden_size, p.eps)


class _LanguageModel(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.model = _LanguageBackbone(p)


class SenseNovaPrefixEncoder(nn.Module, OstrisModelMixin):
    """ComfyUI ``text_encoders.*`` layout: ``vision_model.{patch,dense}_embedding``
    + ``language_model.model.*`` (no lm_head: never needed for images)."""

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        p = params_from_state_dict(
            state_dict, "language_model.model.layers.", "vision_model.patch_embedding.weight"
        )
        p.vocab_size = state_dict["language_model.model.embed_tokens.weight"].shape[0]
        return p

    @classmethod
    def get_quantization_exclude_modules(cls):
        return ["vision_model*"]

    def __init__(self, params: SenseNovaParams | None = None):
        super().__init__()
        self.params = params or SenseNovaParams()
        self.vision_model = VisionEmbeddings(self.params)
        self.language_model = _LanguageModel(self.params)

    @property
    def device(self):
        return self.language_model.model.norm.weight.device

    @property
    def dtype(self):
        return self.language_model.model.norm.weight.dtype

    @torch.no_grad()
    def encode(
        self,
        items: list[tuple],  # (ids (L,), indexes (3, L), mask (L, L) | None, slots (L,) | None, refs)
        dtype: torch.dtype,
        device: torch.device | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, list[int]]:
        """One pass for a batch of prefixes, right-padded; returns
        (keys, values, time, lengths) with the per-layer K/V and the real
        token count per item -- the padding is masked as keys here and in the
        generation pass (prefix_key_mask). mask None = plain causal;
        refs are (1, 3, h, w) ImageNet-normalized."""
        device = device if device is not None else self.device
        lm = self.language_model.model
        lengths = [int(item[0].shape[0]) for item in items]
        batch, full = len(items), max(lengths)

        ids = torch.full((batch, full), PAD_ID, dtype=torch.long)
        indexes = torch.zeros(3, batch, full, dtype=torch.long)
        for b, (item_ids, item_idx, *_rest) in enumerate(items):
            ids[b, : lengths[b]] = item_ids
            indexes[:, b, : lengths[b]] = item_idx
        x = lm.embed_tokens(ids.to(lm.embed_tokens.weight.device)).to(device, dtype)
        for b, (_ids, _idx, _mask, slots, refs) in enumerate(items):
            if refs:
                embeds = torch.cat(
                    [self.vision_model(r.to(device, dtype)) for r in refs], dim=1
                ).to(dtype)
                x[b, : lengths[b]][slots.to(device)] = embeds[0]

        attn_mask = None
        if batch > 1 or items[0][2] is not None:
            attn_mask = torch.full((batch, 1, full, full), float("-inf"))
            for b, (_ids, _idx, mask, *_rest) in enumerate(items):
                n = lengths[b]
                if mask is None:
                    mask = torch.full((n, n), float("-inf")).triu_(1)
                attn_mask[b, 0, :n, :n] = mask
                # padded query rows read the real keys (no all -inf rows)
                attn_mask[b, 0, n:, :n] = 0
            attn_mask = attn_mask.to(device, dtype)

        rope = make_rope(indexes.to(device), self.params, dtype)
        keys, values = [], []
        for layer in lm.layers:
            x, k, v = layer.forward_prefix(x, rope, attn_mask)
            keys.append(k)
            values.append(v)
        time = torch.stack([item[1][0].max() + 1 for item in items]).to(device)
        return keys, values, time, lengths


# ---------------------------------------------------------------------------
# generation (MoT generation weights)
# ---------------------------------------------------------------------------


class SenseNovaTransformer(nn.Module, OstrisModelMixin):
    """ComfyUI ``diffusion_model.*`` layout. forward(noisy pixels, t, prefix)
    -> x0 pixels. t is denoising progress in [0, 1] (1 = clean)."""

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        return params_from_state_dict(
            state_dict, "layers.", "patch_embed.patch_embedding.weight"
        )

    @classmethod
    def get_quantization_exclude_modules(cls):
        # what the comfy int8 file keeps in bf16
        return ["patch_embed*", "timestep_embedder*", "noise_scale_embedder*", "head*"]

    def __init__(self, params: SenseNovaParams | None = None):
        super().__init__()
        p = params or SenseNovaParams()
        self.params = p
        self.layers = nn.ModuleList(DecoderLayer(p) for _ in range(p.num_layers))
        self.norm = RMSNorm(p.hidden_size, p.eps)
        self.patch_embed = VisionEmbeddings(p)
        self.timestep_embedder = TimestepEmbedder(p.hidden_size)
        self.noise_scale_embedder = TimestepEmbedder(p.hidden_size)
        self.head = ConvDecoder(p)
        self.gradient_checkpointing = False

    @property
    def device(self):
        return self.norm.weight.device

    @property
    def dtype(self):
        return self.norm.weight.dtype

    def enable_gradient_checkpointing(self, enable: bool = True):
        self.gradient_checkpointing = enable

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        prefix_keys: list[torch.Tensor],
        prefix_values: list[torch.Tensor],
        prefix_time: torch.Tensor,
        prefix_lengths: list[int],
    ):
        p = self.params
        batch, _, height, width = x.shape
        if height % p.token_px or width % p.token_px:
            raise ValueError(f"image size must be a multiple of {p.token_px}, got {height}x{width}")
        th, tw = height // p.token_px, width // p.token_px
        n = th * tw
        dtype = self.dtype
        device = self.device
        if prefix_keys[0].shape[0] != batch:
            if batch % prefix_keys[0].shape[0]:
                raise ValueError("batch must be a multiple of the prefix batch")
            rep = batch // prefix_keys[0].shape[0]
            prefix_keys = [k.repeat_interleave(rep, 0) for k in prefix_keys]
            prefix_values = [v.repeat_interleave(rep, 0) for v in prefix_values]
            prefix_time = prefix_time.repeat_interleave(rep)
            prefix_lengths = [l for l in prefix_lengths for _ in range(rep)]

        t = t.to(device, torch.float32).reshape(-1).expand(batch)
        img = self.patch_embed(x.to(device, dtype))
        scale = resolution_noise_scale(height, width, p) / p.noise_scale_max
        temb = self.timestep_embedder(t) + self.noise_scale_embedder(torch.full_like(t, scale))
        img = img + temb[:, None].to(img.dtype)

        pos = torch.arange(n, device=device)
        indexes = torch.stack(
            (
                prefix_time.to(device)[:, None].expand(batch, n),
                (pos // tw)[None].expand(batch, n),
                (pos % tw)[None].expand(batch, n),
            )
        )
        rope = make_rope(indexes, p, dtype)
        key_mask = prefix_key_mask(prefix_lengths, prefix_keys[0].shape[2], n, device)

        for i, layer in enumerate(self.layers):
            args = (img, rope, prefix_keys[i], prefix_values[i], key_mask)
            if self.gradient_checkpointing and torch.is_grad_enabled():
                img = checkpoint(layer, *args, use_reentrant=False)
            else:
                img = layer(*args)

        img = self.norm(img)
        img = img.transpose(1, 2).reshape(batch, p.hidden_size, th, tw)
        return self.head(img)
