"""MiniMax-H3 diffusion transformer (33B), weight-compatible with the original
``MiniMaxAI/MiniMax-H3`` checkpoint keys (``video_patch_proj``, ``blocks.N.*``,
``final_layer.*``, ...).

MiniMax-H3 runs one stack of blocks over a single packed 1-D sequence holding
``[text | keyframe-condition video rows | audio rows | target video rows]``.
Full self-attention, no cross-attention, no per-modality weights: modality-
specific behavior comes only from the two input patch projections, the per-row
AdaLN modality tag (0 = video, 1 = text, 2 = audio) and the two output heads.

Deviations from the reference implementations (both are pure generalizations —
with batch size 1 and no padding the math is identical):

  - every structural input (``position_ids``, ``token_tags``, ``row_timesteps``)
    carries a batch axis, so items with different prompt lengths can share a
    training batch (pad rows are tagged ``-1`` and masked out of attention)
  - timesteps are passed per row and deduplicated internally instead of the
    caller supplying ``timestep`` + ``timestep_indices``

Mixed precision follows the shipped checkpoint: ``video_patch_proj``,
``audio_patch_proj``, ``time_embedder``, ``final_layer.video_out/audio_out``
and ``rope.inv_freq`` are float32 islands, everything else runs bf16. Inputs
are aligned to each projection's own parameter dtype at the call site.

Timesteps are consumed unscaled in [0, 1] with t = 1 - sigma (t=1 means clean),
and both heads predict the data-ward velocity ``clean - noise``.
"""

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from toolkit.models.v2._mixin import OstrisModelMixin

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .kernels import fused_norm as _fused_norm, swiglu_mul as _fused_swiglu_mul
from .adaln_fusion import fused_norm_modulated, gated_residual, modulated_norm

MODALITY_NUM = 3  # 0 = video, 1 = text, 2 = audio; -1 marks padding rows


@dataclass
class MiniMaxH3TransformerParams:
    hidden_size: int = 5376
    num_layers: int = 50
    token_refiner_num_layers: int = 2
    num_attention_heads: int = 56
    attention_head_dim: int = 128  # heads * head_dim = 7168 > hidden_size
    ffn_hidden_size: int = 14336
    latents_dim: int = 24
    audio_latents_dim: int = 32
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    timestep_input_dim: int = 256
    time_embed_hidden_size: int = 5376
    time_embed_dim: int = 2688
    rope_inv_freq_len: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    # VSA-trained checkpoints (FastVideo FastH3) carry a per-token gate for
    # the coarse compression branch: blocks.N.attn.to_gate_compress
    gate_compress: bool = False
    # "pruned" checkpoints (e.g. Comfy-Org *_pruned_*) replace the timestep
    # MLP with a small lookup table: ``adaln_t_table`` of shape
    # (adaln_t_table_size, time_embed_dim) sampled by linear interpolation at
    # t * (size - 1), consumed by the AdaLN projections WITHOUT the SiLU.
    # These checkpoints also shrink time_embed_dim (8 in the released files)
    # and add a bias to the block AdaLN linears, which the original weights
    # lack (the final layer's AdaLN carries a bias in both variants).
    adaln_t_table_size: Optional[int] = None
    # PDD checkpoints stack pdd_steps output heads per stream on the unshifted
    # [1, 0] grid: block 0 is a full head, later blocks are offsets from it; a
    # step uses the dt-weighted blend of the heads it spans
    pdd_steps: int = 1
    # image checkpoints (MiniMax-H3-Image) drop the audio stream: no
    # audio_patch_proj, no final_layer.audio_out, no audio rows in the pack
    audio_enabled: bool = True
    # HyperFlow flash two-time checkpoints: a second (endpoint) time embedder
    # blended as ``emb_t + gate * (emb_r - emb_t)``, checkpoint-native low-rank
    # factorized linears (module path -> rank), and the deployment sigma grid
    # the trainer samples (t, r) pairs on. All absent on base checkpoints;
    # sniffed by aitk_config_from_state_dict.
    lowrank_ranks: Optional[Dict[str, int]] = None
    hyperflow_gate: Optional[float] = None
    hyperflow_sigmas: Optional[Tuple[float, ...]] = None

    @property
    def adaln_apply_silu(self) -> bool:
        return self.adaln_t_table_size is None

    @property
    def adaln_bias(self) -> bool:
        # pruned checkpoints and the HyperFlow flash both carry a block AdaLN
        # bias; the flash keeps the MLP embedder (and its SiLU) as well
        return self.adaln_t_table_size is not None or self.hyperflow_gate is not None


class MiniMaxH3Rope(nn.Module):
    """3-axis rotary embedding over the packed (t, h, w) coordinates.

    One shared ``inv_freq`` of 16 frequencies per axis; the three 16-angle
    blocks concatenate to 48 and duplicate to 96, so the first 96 of the 128
    head channels rotate (rotate-half convention) and the last 32 pass through.
    """

    def __init__(self, inv_freq_len: int = 16, theta: float = 10000.0):
        super().__init__()
        dim = 2 * inv_freq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # present in the checkpoint, so persistent
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def forward(self, position_ids: torch.Tensor):
        """position_ids (B, S, 3) -> cos, sin each (B, S, 96), float32."""
        # compute on the input's device: the frequency buffer may be left
        # CPU-resident by layer offloading / low_vram loads
        position_ids = position_ids.to(dtype=torch.float32)
        inv_freq = self.inv_freq.to(position_ids.device)
        freqs = position_ids.unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
        # (B, S, 3, 16) -> (B, S, 48) in (t, h, w) axis order -> duplicate to 96
        freqs = freqs.flatten(2, 3)
        freqs = torch.cat([freqs, freqs], dim=-1)
        return freqs.cos(), freqs.sin()


_FROST_SDPA = False


def set_frost_sdpa(flag: bool) -> None:
    global _FROST_SDPA
    _FROST_SDPA = bool(flag)


_SOL3_ATTN = False
_SOL3_SAMPLE_PRECISION = "fp8"

# Shipped covariance-correction coefficient for the H3 sol3 branch. The
# package default (1.0) is measured harmful on H3 live layers; 0.0 keeps
# the sparse forward 0.03-0.08 relative from dense and trains with the
# control (docs/kernel_opt/sol3/SOL3.md). A/B: SOL3_COV_GAMMA env var.
_SOL3_GAMMA = 0.0


def set_sol3_attn(flag: bool, sample_precision: str = "fp8") -> None:
    global _SOL3_ATTN, _SOL3_SAMPLE_PRECISION
    if sample_precision not in ("bf16", "fp8"):
        raise ValueError("sol3_sample_precision must be 'bf16' or 'fp8'")
    _SOL3_ATTN = bool(flag)
    _SOL3_SAMPLE_PRECISION = sample_precision


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """x (B, S, H, D); cos/sin (B, S, rot) rotate the leading ``rot`` channels."""
    # fused Triton path when available; returns None (and the env kill switch
    # lives in rope_fusion) to fall through to the torch ops below
    from .rope_fusion import fused_rope

    out = fused_rope(x, cos, sin)
    if out is not None:
        return out
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    cos = cos.to(x.dtype).unsqueeze(2)
    sin = sin.to(x.dtype).unsqueeze(2)
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return torch.cat([x_rot * cos + rotated * sin, x_pass], dim=-1)


class MiniMaxH3TimeEmbedder(nn.Module):
    """Sinusoidal embedding (cos before sin, unscaled t in [0, 1]) -> MLP.

    A float32 island in the checkpoint; the output stays float32 so every
    block's AdaLN applies its SiLU at full precision before casting down.
    """

    def __init__(self, freq_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = nn.Linear(freq_dim, hidden, bias=True)
        self.proj_out = nn.Linear(hidden, out_dim, bias=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        emb = emb.to(self.proj_in.weight.dtype)
        return self.proj_out(F.silu(self.proj_in(emb)))


class MiniMaxH3Attention(nn.Module):
    """Fused-QKV self-attention with per-head RMSNorm on q/k and partial RoPE."""

    def __init__(
        self,
        hidden: int,
        heads: int,
        head_dim: int,
        qk_norm_eps: float,
        gate_compress: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        self.out_proj = nn.Linear(inner, hidden, bias=False)
        self.to_gate_compress = (
            nn.Linear(hidden, inner, bias=False) if gate_compress else None
        )
        # only the main blocks route through Sol3; the token refiner's
        # text-only attention keeps its own dense path
        self.sol3_eligible = False

    def forward(
        self,
        x: torch.Tensor,  # (B, S, hidden)
        rotary_emb=None,  # (cos, sin) each (B, S, rot) or None
        attn_mask: Optional[torch.Tensor] = None,  # (B, 1, 1, S) bool, True = attend
        varlen_ctx=None,  # (idx, cu, max_len) packed live rows, or None
        vsa=None,  # H3VSAContext or None (dense)
        sol3_prefix: Optional[int] = None,  # first target-video row index
    ) -> torch.Tensor:
        b, s, _ = x.shape
        if self.qkv_proj is not None:
            q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        else:
            # checkpoint-native split low-rank projections (HyperFlow flash)
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        q = q.view(b, s, self.heads, self.head_dim)
        k = k.view(b, s, self.heads, self.head_dim)
        v = v.view(b, s, self.heads, self.head_dim)

        if (
            rotary_emb is not None
            and not torch.is_grad_enabled()
            and getattr(self, "sample_fused_qk_rope", False)
        ):
            from .rope_fusion import fused_norm_rope

            q = fused_norm_rope(
                q, self.q_norm.weight, self.q_norm.eps, *rotary_emb
            )
            k = fused_norm_rope(
                k, self.k_norm.weight, self.k_norm.eps, *rotary_emb
            )
        else:
            q = _fused_norm(q, self.q_norm)
            k = _fused_norm(k, self.k_norm)
            if rotary_emb is not None:
                q = apply_rotary_emb(q, *rotary_emb)
                k = apply_rotary_emb(k, *rotary_emb)

        if vsa is not None and self.to_gate_compress is not None:
            from .vsa import vsa_attention

            gate = self.to_gate_compress(x).view(b, s, self.heads, self.head_dim)
            out = vsa_attention(q, k, v, gate, vsa)
            return self.out_proj(out.reshape(b, s, -1))

        if _SOL3_ATTN and self.sol3_eligible:
            # Opt-in Sol3 sparse attention (model_kwargs sol3_attn). Under
            # grad the walk autograd Function runs (validated against the
            # fp32 oracle at live activation scales); without grad the
            # forward-only kernel entry runs. Every other context raises
            # instead of running dense -- a silent fallback would corrupt
            # both the timing and the output comparison.
            #
            # gamma: the package ships the covariance correction at 1.0,
            # measured harmful on H3 (live dumps: the arm reaches 0.4-0.8x
            # of the softmax output and pulls the forward 0.25-1.0 relative
            # from dense, where gamma=0 sits 0.03-0.08 away and LoRA
            # training descends with the control). SOL3_COV_GAMMA is the
            # A/B escape hatch; the shipped default is the measured-best 0.
            if b != 1:
                raise RuntimeError(
                    f"sol3_attn requires batch size 1, got {b}; multi-sample "
                    "packing needs the varlen backward (pending)"
                )
            if attn_mask is not None or varlen_ctx is not None:
                raise RuntimeError(
                    "sol3_attn requires an unpadded batch (no attn_mask "
                    "or varlen_ctx)"
                )
            if sol3_prefix is None:
                raise RuntimeError(
                    "sol3_attn requires the sol3_prefix row index (first "
                    "target-video row); the caller did not supply one"
                )
            gamma = float(os.environ.get("SOL3_COV_GAMMA", _SOL3_GAMMA))
            if torch.is_grad_enabled():
                qs, ks, vs = (t.contiguous() for t in (q, k, v))
            else:
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
                qs, ks, vs = q, k, v
            try:
                if torch.is_grad_enabled():
                    from toolkit.attention.sol3_vendored.sol3_attn \
                        .backends.sm120.trainable import sol3_attn_trainable as _sol3_fn
                    out = _sol3_fn(qs, ks, vs, prefix_tokens=sol3_prefix,
                                   gamma=gamma)
                else:
                    from toolkit.attention.sol3_vendored.sol3_attn import \
                        sol3_attn as _sol3_fn
                    out = _sol3_fn(qs, ks, vs, prefix_tokens=sol3_prefix,
                                   gamma=gamma, precision=_SOL3_SAMPLE_PRECISION)
            except ImportError as e:
                from toolkit.util.kernel_report import report_missing

                report_missing("h3_sol3_attn", f"sol3_attn package unavailable: {e}")
                raise
            return self.out_proj(out.reshape(b, s, -1))

        if varlen_ctx is not None:
            # packed live rows -> flash varlen; exact key-mask semantics on
            # any pad layout (the (B,1,1,S) mask form forces torch onto the
            # sm80 mem-efficient kernels at ~3x cost on these shapes). Pad
            # outputs are left zero; the final heads select the live rows,
            # so pad values are discarded everywhere downstream.
            idx, cu, max_len = varlen_ctx
            from .flash_varlen import flash_varlen_sdpa

            qf = q.reshape(b * s, self.heads, self.head_dim)[idx]
            kf = k.reshape(b * s, self.heads, self.head_dim)[idx]
            vf = v.reshape(b * s, self.heads, self.head_dim)[idx]
            of = flash_varlen_sdpa(qf, kf, vf, cu, max_len, self.head_dim**-0.5)
            out = q.new_zeros(b * s, self.heads * self.head_dim)
            out = out.index_copy(0, idx, of.reshape(-1, self.heads * self.head_dim))
            return self.out_proj(out.view(b, s, -1))

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # torch SDPA is the default (see 74dbca1): on datasets with
        # mixed resolutions cudnn plan compiles fire on every new sequence
        # length.
        # model_kwargs {frost_sdpa: true} opts the dense path into the
        # sm120 kernels -- intended for jobs with uniform dataset shapes,
        # where the plan set is finite.
        out = None
        if attn_mask is None and _FROST_SDPA:
            from toolkit.attention.frost import fused_sdpa

            out = fused_sdpa(q, k, v, self.head_dim**-0.5)
        if out is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, s, -1)
        return self.out_proj(out)


class MiniMaxH3Mlp(nn.Module):
    """SwiGLU: fc1 packs [gate | up]; silu(gate) * up -> fc2. No biases."""

    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, ffn * 2, bias=False)
        self.fc2 = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        h = _fused_swiglu_mul(gate, up)
        del gate, up
        return self.fc2(h)


class MiniMaxH3AdalnProj(nn.Module):
    """Timestep embedding -> per-(timestep, modality) modulation parameters.

    (M, time_embed_dim) -> ``expand`` tensors of (M * modalities, hidden); row
    layout ``[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]``, addressed by
    ``timestep_index * MODALITY_NUM + tag``. The whole projection computes in
    float32 (pruned checkpoints store these linears fp16, whose 65504 ceiling
    overflows here); the weights stay at their stored dtype and are only
    upcast for the matmul, so whole-model casts can't undo this. Outputs are
    float32; the use sites cast them to the block dtype.
    """

    def __init__(
        self,
        t_dim: int,
        hidden: int,
        expand: int,
        modalities: int,
        apply_silu: bool = True,
        bias: bool = True,
    ):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=bias)

    def forward(self, temb: torch.Tensor):
        if self.apply_silu:
            temb = F.silu(temb)
        # follow temb's device: the raw params may be CPU-resident under layer
        # offloading / low_vram, and F.linear bypasses the paging hooks
        weight = self.linear.weight.to(device=temb.device, dtype=torch.float32)
        bias = self.linear.bias
        if bias is not None:
            bias = bias.to(device=temb.device, dtype=torch.float32)
        x = F.linear(temb.float(), weight, bias)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


class MiniMaxH3RefinerBlock(nn.Module):
    """Plain pre-norm block over the projected text stream. No AdaLN, no RoPE."""

    def __init__(self, p: MiniMaxH3TransformerParams):
        super().__init__()
        self.norm1 = nn.RMSNorm(p.hidden_size, eps=p.norm_eps)
        self.norm2 = nn.RMSNorm(p.hidden_size, eps=p.norm_eps)
        self.attn = MiniMaxH3Attention(
            p.hidden_size, p.num_attention_heads, p.attention_head_dim, p.qk_norm_eps
        )
        self.mlp = MiniMaxH3Mlp(p.hidden_size, p.ffn_hidden_size)

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        x = x + self.attn(_fused_norm(x, self.norm1), attn_mask=attn_mask)
        x = x + self.mlp(_fused_norm(x, self.norm2))
        return x


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(self, p: MiniMaxH3TransformerParams):
        super().__init__()
        self.blocks = nn.ModuleList(
            [MiniMaxH3RefinerBlock(p) for _ in range(p.token_refiner_num_layers)]
        )
        self.final_norm = nn.RMSNorm(p.hidden_size, eps=p.final_norm_eps)
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = checkpoint(block, x, attn_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask)
        return _fused_norm(x, self.final_norm)


class MiniMaxH3Block(nn.Module):
    """Pre-norm attention + SwiGLU MLP, each modulated by AdaLN parameters
    gathered per row from the (timestep, modality) table."""

    def __init__(self, p: MiniMaxH3TransformerParams):
        super().__init__()
        self.norm1 = nn.RMSNorm(p.hidden_size, eps=p.norm_eps)
        self.norm2 = nn.RMSNorm(p.hidden_size, eps=p.norm_eps)
        self.attn = MiniMaxH3Attention(
            p.hidden_size,
            p.num_attention_heads,
            p.attention_head_dim,
            p.qk_norm_eps,
            gate_compress=p.gate_compress,
        )
        self.mlp = MiniMaxH3Mlp(p.hidden_size, p.ffn_hidden_size)
        self.adaln_proj = MiniMaxH3AdalnProj(
            p.time_embed_dim,
            p.hidden_size,
            expand=6,
            modalities=MODALITY_NUM,
            apply_silu=p.adaln_apply_silu,
            bias=p.adaln_bias,
        )
        self.attn.sol3_eligible = True

    def forward(
        self,
        x: torch.Tensor,  # (B, S, hidden)
        temb: torch.Tensor,  # (M, time_embed_dim) float32
        adaln_indices: torch.Tensor,  # (B, S) long into the (M * 3) table
        rotary_emb,  # (cos, sin)
        attn_mask: Optional[torch.Tensor] = None,
        varlen_ctx=None,  # (idx, cu, max_len) packed live rows, or None
        vsa=None,  # H3VSAContext or None (dense)
        sol3_prefix: Optional[int] = None,  # first target-video row index
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_proj(temb)
        )

        # one fused kernel per modulation point: the eager form gathered six
        # (B, S, hidden) float32 table rows and cast them per block, which
        # dominated the bs4 elementwise traffic (see adaln_fusion.py)
        use_sample_norm_mod = (
            not torch.is_grad_enabled()
            and getattr(self, "sample_fused_norm_mod", False)
        )
        if use_sample_norm_mod:
            h = fused_norm_modulated(
                x, self.norm1.weight, self.norm1.eps,
                scale_msa, shift_msa, adaln_indices,
            )
        else:
            h = modulated_norm(
                _fused_norm(x, self.norm1), scale_msa, shift_msa, adaln_indices
            )
        x = gated_residual(
            x,
            gate_msa,
            self.attn(h, rotary_emb, attn_mask, varlen_ctx, vsa, sol3_prefix),
            adaln_indices,
        )

        if use_sample_norm_mod:
            h = fused_norm_modulated(
                x, self.norm2.weight, self.norm2.eps,
                scale_mlp, shift_mlp, adaln_indices,
            )
        else:
            h = modulated_norm(
                _fused_norm(x, self.norm2), scale_mlp, shift_mlp, adaln_indices
            )
        x = gated_residual(x, gate_mlp, self.mlp(h), adaln_indices)
        return x


class MiniMaxH3FinalLayer(nn.Module):
    """Shared shift/scale-modulated RMSNorm + the two per-modality heads.

    Both heads run over every row (matching the reference); the caller selects
    each modality's rows from the results. Heads are float32 islands.
    """

    def __init__(self, p: MiniMaxH3TransformerParams):
        super().__init__()
        video_patch_dim = (
            p.latents_dim * p.patch_size[0] * p.patch_size[1] * p.patch_size[2]
        )
        self.norm = nn.RMSNorm(p.hidden_size, eps=p.final_norm_eps)
        self.adaln_proj = MiniMaxH3AdalnProj(
            p.time_embed_dim,
            p.hidden_size,
            expand=2,
            modalities=1,
            apply_silu=p.adaln_apply_silu,
            bias=True,
        )
        self.pdd_steps = p.pdd_steps
        self.video_out = nn.Linear(
            p.hidden_size, video_patch_dim * p.pdd_steps, bias=True
        )
        self.audio_latents_dim = p.audio_latents_dim
        self.audio_out = (
            nn.Linear(p.hidden_size, p.audio_latents_dim * p.pdd_steps, bias=True)
            if p.audio_enabled
            else None
        )

    def forward(
        self,
        x: torch.Tensor,  # (B, S, hidden)
        temb: torch.Tensor,  # (M, time_embed_dim)
        timestep_indices: torch.Tensor,  # (B, S) long into the M rows
        pdd_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        shift, scale = self.adaln_proj(temb)
        dt = x.dtype
        h = self.norm(x) * (1.0 + scale[timestep_indices].to(dt)) + shift[
            timestep_indices
        ].to(dt)
        h = h.to(self.video_out.weight.dtype)
        video_all = self.video_out(h)
        if self.pdd_steps > 1:
            if pdd_weights is None:
                raise ValueError("PDD heads need pdd_weights for the current step")
            # heads run through the Linear's own forward so LoRA hooks apply
            video_all = _blend_pdd_heads(video_all, pdd_weights[0], self.pdd_steps)
        if self.audio_out is None:
            # no audio stream: zero audio rows
            return video_all, video_all.new_zeros(
                (video_all.shape[0], 0, self.audio_latents_dim)
            )
        audio_all = self.audio_out(h)
        if self.pdd_steps > 1:
            audio_all = _blend_pdd_heads(audio_all, pdd_weights[1], self.pdd_steps)
        return video_all, audio_all


def _blend_pdd_heads(out: torch.Tensor, weights: torch.Tensor, n: int):
    """(B, N, n * d) stacked head outputs, (B, n) weights -> (B, N, d)."""
    b, rows, _ = out.shape
    return torch.einsum(
        "brkd,bk->brd", out.view(b, rows, n, -1), weights.to(out.device, out.dtype)
    )


class MiniMaxH3LowRankLinear(nn.Module):
    """Checkpoint-native low-rank factorized linear (HyperFlow flash):
    ``y = up(down(x))``, neither factor biased."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


# The HyperFlow flash ComfyUI-layout repack is hosted by Video Rebirth in
# its own repo/subfolder (see the tuple key in MiniMaxH3Transformer's
# candidate table).
FLASH_REPO = "VideoRebirthAI/hyperflow-h3-flash"


class MiniMaxH3Transformer(nn.Module, OstrisModelMixin):
    # comfy checkpoints carry a deliberate bf16/fp16/fp32 mix
    aitk_cast_on_load = False

    # every H3 DiT variant ships in the Comfy-Org repack; which one a job
    # uses is chosen by the model's partition filter (see
    # MinimaxH3Model.select_comfy_candidates), not a separate lookup.
    # The HyperFlow flash repack is the exception: Video Rebirth hosts it
    # in its own repo/subfolder (see the tuple key below).
    aitk_comfy_repo = "Comfy-Org/MiniMax-H3"
    aitk_comfy_weight_names = {
        "Comfy-Org/MiniMax-H3": [
            "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            # the FastH3 distill repack is hosted by FastVideo, not by this
            # repo: the pair declares its true download repo
            (
                "FastVideo/FastVideo-FastH3-Comfy",
                "diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
            ),
        ],
        # FastH3 jobs naming the FastVideo repack directly: same files
        # (the partition filter keeps only the fasth3 candidate)
        "FastVideo/FastVideo-FastH3-Comfy": [
            "diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
        ],
        # MiniMax-H3-Image: the audio-less 6-PDD-head pruned DiT, three
        # precision variants; the image arch's candidate filter ranks them by
        # the requested qtype
        "Comfy-Org/MiniMax-H3-Image": [
            "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_image_pruned_bf16.safetensors",
            "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
        ],
        # the HyperFlow flash ComfyUI-layout repack: its own repo/subfolder,
        # resolved only when a job asks for this source explicitly
        (FLASH_REPO, "fl2va_int8_convrot_comfyui"): {
            "repo": FLASH_REPO,
            "files": [
                "fl2va_int8_convrot_comfyui/"
                "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors",
            ],
        },
    }

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        params = MiniMaxH3TransformerParams()
        table = state_dict.get("adaln_t_table", None)
        if table is not None:
            # pruned checkpoint: factored timestep table instead of the MLP
            params.adaln_t_table_size = table.shape[0]
            params.time_embed_dim = table.shape[1]
        params.gate_compress = "blocks.0.attn.to_gate_compress.weight" in state_dict
        # image checkpoints (MiniMax-H3-Image) drop the audio stream
        params.audio_enabled = "audio_patch_proj.weight" in state_dict
        # PDD checkpoints stack pdd_steps heads on video_out / audio_out
        video_out = state_dict.get("final_layer.video_out.weight", None)
        if video_out is not None:
            p = params.patch_size
            params.pdd_steps = video_out.shape[0] // (
                params.latents_dim * p[0] * p[1] * p[2]
            )
        # block count varies by repack (the flash repack renumbers past its
        # dropped blocks down to 47); derive it from the block keys
        block_indices = set()
        for key in state_dict.keys():
            if key.startswith("blocks."):
                parts = key.split(".")
                if len(parts) > 2 and parts[1].isdigit():
                    block_indices.add(int(parts[1]))
        if block_indices:
            params.num_layers = max(block_indices) + 1
        # the time embedder's output width varies by variant (2688 base, 16
        # flash); sniff it from the MLP's output projection
        proj_out = state_dict.get("time_embedder.proj_out.weight", None)
        if proj_out is not None:
            params.time_embed_dim = int(proj_out.shape[0])
        gate = state_dict.get("hyperflow_gate", None)
        if gate is not None:
            # HyperFlow flash: two-time (t, r) conditioning; the deployment
            # sigma grid rides along for the trainer's step sampling
            params.hyperflow_gate = float(gate.item()) if torch.is_tensor(gate) else float(gate)
            sigmas = state_dict.get("hyperflow_sigmas", None)
            if sigmas is not None:
                params.hyperflow_sigmas = tuple(float(x) for x in sigmas.tolist())
        ranks = {}
        for key in state_dict.keys():
            if key.endswith(".down.weight"):
                ranks[key[: -len(".down.weight")]] = int(state_dict[key].shape[0])
        if ranks:
            params.lowrank_ranks = ranks
        return params

    def _apply_lowrank_ranks(self, ranks: Dict[str, int], p: MiniMaxH3TransformerParams):
        """Replace plain linears with `MiniMaxH3LowRankLinear` per the
        checkpoint's factorization map. q/k/v arrive as separate factored
        projections, so the fused ``qkv_proj`` is dropped on those blocks and
        the attention branches on its absence."""
        split_attns = set()
        for prefix, rank in ranks.items():
            parent_path, attr = prefix.rsplit(".", 1)
            if attr in ("q_proj", "k_proj", "v_proj"):
                inner = p.num_attention_heads * p.attention_head_dim
                in_features, out_features = p.hidden_size, inner
                split_attns.add(parent_path)
            elif attr == "out_proj":
                inner = p.num_attention_heads * p.attention_head_dim
                in_features, out_features = inner, p.hidden_size
            elif attr == "fc1":
                in_features, out_features = p.hidden_size, p.ffn_hidden_size * 2
            elif attr == "fc2":
                in_features, out_features = p.ffn_hidden_size, p.hidden_size
            else:
                raise ValueError(f"unsupported low-rank target {prefix!r}")
            setattr(
                self.get_submodule(parent_path),
                attr,
                MiniMaxH3LowRankLinear(in_features, out_features, rank),
            )
        for attn_path in split_attns:
            attn = self.get_submodule(attn_path)
            if getattr(attn, "qkv_proj", None) is not None:
                attn.qkv_proj = None

    @classmethod
    def aitk_from_config(cls, config):
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            return cls(config)

    @classmethod
    def get_transformer_block_names(cls):
        return ["blocks"]

    def __init__(self, params: Optional[MiniMaxH3TransformerParams] = None):
        super().__init__()
        if params is None:
            params = MiniMaxH3TransformerParams()
        self.params = params
        p = params

        video_patch_dim = (
            p.latents_dim * p.patch_size[0] * p.patch_size[1] * p.patch_size[2]
        )
        self.video_patch_proj = nn.Linear(video_patch_dim, p.hidden_size, bias=True)
        self.audio_patch_proj = (
            nn.Linear(p.audio_latents_dim, p.hidden_size, bias=True)
            if p.audio_enabled
            else None
        )
        self.condition_proj = nn.Linear(p.text_dim, p.hidden_size, bias=True)

        if p.adaln_t_table_size is not None:
            # pruned checkpoints: the timestep MLP is replaced by a lookup
            # table sampled with linear interpolation at t * (size - 1)
            self.time_embedder = None
            self.register_buffer(
                "adaln_t_table",
                torch.zeros(p.adaln_t_table_size, p.time_embed_dim),
                persistent=True,
            )
        else:
            self.time_embedder = MiniMaxH3TimeEmbedder(
                p.timestep_input_dim, p.time_embed_hidden_size, p.time_embed_dim
            )
        self.rope = MiniMaxH3Rope(p.rope_inv_freq_len, p.rope_theta)
        self.token_refiner = MiniMaxH3TokenRefiner(p)
        self.blocks = nn.ModuleList([MiniMaxH3Block(p) for _ in range(p.num_layers)])
        self.final_layer = MiniMaxH3FinalLayer(p)

        if p.hyperflow_gate is not None:
            # HyperFlow flash: endpoint embedder for the step endpoint r,
            # blended against the base embedder by the gate in the forward.
            # The gate and the deployment sigma grid ride in the checkpoint
            # as tensors, so they are persistent buffers the loader maps.
            self.endpoint_time_embedder = MiniMaxH3TimeEmbedder(
                p.timestep_input_dim, p.time_embed_hidden_size, p.time_embed_dim
            )
            self.register_buffer(
                "hyperflow_gate", torch.tensor([p.hyperflow_gate]), persistent=True
            )
            if p.hyperflow_sigmas is not None:
                self.register_buffer(
                    "hyperflow_sigmas",
                    torch.tensor(p.hyperflow_sigmas, dtype=torch.float32),
                    persistent=True,
                )
        if p.lowrank_ranks:
            self._apply_lowrank_ranks(p.lowrank_ranks, p)

        self.gradient_checkpointing = False
        # None = dense attention. Set by the FastH3 model wrapper; only takes
        # effect on gate_compress checkpoints when the caller passes the grid.
        self.vsa_sparsity: Optional[float] = None

    # float32 islands of the shipped checkpoint; used by the loader to keep
    # these keys at full precision when the rest is cast to bf16
    FP32_KEY_PREFIXES = (
        "video_patch_proj",
        "audio_patch_proj",
        "time_embedder",
        "endpoint_time_embedder",
        "final_layer.video_out",
        "final_layer.audio_out",
        "rope",
    )

    def enable_gradient_checkpointing(self, enable: bool = True):
        self.gradient_checkpointing = enable
        self.token_refiner.gradient_checkpointing = enable

    def disable_gradient_checkpointing(self):
        self.enable_gradient_checkpointing(False)

    @property
    def device(self):
        return self.condition_proj.weight.device

    @property
    def dtype(self):
        # working dtype of the block stack (norm weights are never quantized)
        return self.token_refiner.final_norm.weight.dtype

    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """(M,) float32 in [0, 1] -> (M, time_embed_dim) float32."""
        if self.time_embedder is not None:
            return self.time_embedder(t)
        table = self.adaln_t_table.float()
        pos = t.clamp(0.0, 1.0) * (table.shape[0] - 1)
        # the table may stay CPU-resident under offloading while timesteps
        # arrive on cuda: interpolate on the table's device, return on t's
        pos = pos.to(table.device)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=table.shape[0] - 1)
        frac = (pos - lo.float()).unsqueeze(1)
        return (table[lo] * (1.0 - frac) + table[hi] * frac).to(t.device)

    def forward(
        self,
        hidden_states: torch.Tensor,  # (B, Nv, 96) patchified video rows (cond + target)
        audio_hidden_states: torch.Tensor,  # (B, Na, 32) audio rows
        encoder_hidden_states: torch.Tensor,  # (B, L, 5120) text conditioning
        row_timesteps: torch.Tensor,  # (B, S) float in [0, 1], t = 1 - sigma
        token_tags: torch.Tensor,  # (B, S) long: 0 video, 1 text, 2 audio, -1 pad
        position_ids: torch.Tensor,  # (B, S, 3) float (t, h, w) rotary coords
        video_indices: torch.Tensor,  # (Nv,) long positions of video rows in the pack
        audio_indices: torch.Tensor,  # (Na,) long
        text_indices: torch.Tensor,  # (L,) long
        row_endpoints: Optional[torch.Tensor] = None,  # (B, S) endpoint r for two-time checkpoints
        vsa_video_grid: Optional[
            Tuple[int, int, int]
        ] = None,  # target-video token grid (t, h, w)
        # PDD checkpoints only: per-sample (video, audio) head weights, each
        # (B, pdd_steps), from packing.build_pdd_grid_weights
        pdd_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sol3_prefix: Optional[int] = None,  # first target-video row index
    ):
        """Returns (video_out (B, Nv, 96), audio_out (B, Na, 32)) — the
        data-ward velocity ``clean - noise`` for every row, in input order.
        Conditioning rows come back unmasked; discarding them is the caller's
        job."""
        batch_size, seq_len = token_tags.shape

        rotary_emb = self.rope(position_ids)

        video_embeds = self.video_patch_proj(
            hidden_states.to(self.video_patch_proj.weight.dtype)
        )
        audio_embeds = None
        if self.audio_patch_proj is not None:
            audio_embeds = self.audio_patch_proj(
                audio_hidden_states.to(self.audio_patch_proj.weight.dtype)
            )
        text_embeds = self.condition_proj(encoder_hidden_states.to(self.dtype))

        # pad rows never act as attention keys; as queries they see everything
        # (their outputs are discarded), which keeps SDPA rows finite
        attn_mask = None
        text_attn_mask = None
        varlen_ctx = None
        is_pad = token_tags < 0
        if bool(is_pad.any()):
            live = ~is_pad
            text_attn_mask = live[:, text_indices][:, None, None, :]
            from .flash_varlen import varlen_ok

            if varlen_ok():
                # pack live rows (b-major) into a varlen stream; works for
                # interleaved pads, which a length-based ragged expression
                # cannot express. Sync is free here: is_pad.any() above
                # already drained the pipeline once per model forward.
                idx = live.reshape(-1).nonzero(as_tuple=True)[0]
                n_live = live.sum(dim=1)
                cu = torch.zeros(
                    batch_size + 1, dtype=torch.int32, device=live.device
                )
                cu[1:] = n_live.cumsum(0).to(torch.int32)
                varlen_ctx = (idx, cu, int(n_live.max()))
            else:
                attn_mask = live[:, None, None, :]

        text_embeds = self.token_refiner(text_embeds, text_attn_mask)

        x = text_embeds.new_zeros((batch_size, seq_len, text_embeds.shape[-1]))
        # the destination is this function's own zero buffer: the copies are
        # in place (same writes, no per-call full-size intermediate)
        x.index_copy_(1, text_indices, text_embeds)
        x.index_copy_(1, video_indices, video_embeds.to(x.dtype))
        if audio_embeds is not None:
            x.index_copy_(1, audio_indices, audio_embeds.to(x.dtype))

        # one timestep embedding per distinct noise level across the batch
        if self.params.hyperflow_gate is not None:
            # two-time (t, r) checkpoints (HyperFlow flash): one embedding per
            # distinct (t, r) pair, blended emb_t + gate * (emb_r - emb_t).
            # Conditioning anchors keep r = t, so their pair collapses onto
            # the single-time table.
            if row_endpoints is None:
                raise ValueError(
                    "two-time (HyperFlow flash) checkpoints require "
                    "row_endpoints; they have no single-time mode"
                )
            pairs = torch.stack(
                (
                    row_timesteps.to(torch.float32),
                    row_endpoints.to(torch.float32),
                ),
                dim=-1,
            ).reshape(-1, 2)
            unique_t, inverse = torch.unique(
                pairs, sorted=True, return_inverse=True, dim=0
            )
            inverse = inverse.view(row_timesteps.shape)
            temb_t = self._time_embedding(unique_t[:, 0])
            temb_r = self.endpoint_time_embedder(unique_t[:, 1])
            temb = temb_t + float(self.params.hyperflow_gate) * (temb_r - temb_t)
        else:
            if row_endpoints is not None:
                raise ValueError(
                    "row_endpoints passed to a single-time checkpoint"
                )
            unique_t, inverse = torch.unique(
                row_timesteps.to(torch.float32), sorted=True, return_inverse=True
            )
            temb = self._time_embedding(unique_t)
        adaln_indices = inverse * MODALITY_NUM + token_tags.clamp(min=0)

        vsa_ctx = None
        if (
            self.vsa_sparsity is not None
            and self.params.gate_compress
            and vsa_video_grid is not None
        ):
            from .vsa import build_vsa_context, vsa_is_available

            # no triton -> warn once and run every block dense instead
            vsa_ctx = (
                None
                if not vsa_is_available()
                else build_vsa_context(
                    seq_len=seq_len,
                    num_text_rows=int(text_indices.shape[0]),
                    video_grid=tuple(int(g) for g in vsa_video_grid),
                    token_tags=token_tags,
                    sparsity=self.vsa_sparsity,
                    device=x.device,
                )
            )

        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = checkpoint(
                    block,
                    x,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    attn_mask,
                    varlen_ctx,
                    vsa_ctx,
                    sol3_prefix,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    attn_mask,
                    varlen_ctx,
                    vsa_ctx,
                    sol3_prefix,
                )

        video_all, audio_all = self.final_layer(x, temb, inverse, pdd_weights)
        video_out = video_all.index_select(1, video_indices)
        audio_out = audio_all.index_select(1, audio_indices)
        return video_out, audio_out
