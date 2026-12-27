"""The BFL-style Flux2 KL autoencoder (32ch latents, 2x2 pixel-shuffle
packing to 128ch), shared by the flux2 family and ideogram4.

This module is also the ``flux2`` vae_id contract (registration at the
bottom): the comfy file resolution, the vendored no-dtype loader, and the
class's own ``encode_images`` / ``decode_latents``. Models join by declaring
``vae_id = "flux2"`` and carry no vae code of their own.

This vae loads the raw BFL ae.safetensors layout and its encode/decode
(the BatchNorm running-stats latent normalization) IS the canonical cache
form for the id: what ``encode_images`` returns is what the latent caches
store. Models on the id whose DiT consumes a different packing or
normalization of the same latents convert at their noising/target/decode
boundaries (see ideogram4's src/latent_layout.py) -- never on the cache
path, so one cache serves every model on the id.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
from dataclasses import dataclass, field

import torch
import torch.utils.checkpoint as ckpt
from einops import rearrange
from torch import Tensor, nn

from ...vae_registry import VaeEntry, register_vae_entry
from .._mixin import OstrisModelMixin


@dataclass
class AutoEncoderParams:
    resolution: int = 256
    in_channels: int = 3
    ch: int = 128
    out_ch: int = 3
    ch_mult: list[int] = field(default_factory=lambda: [1, 2, 4, 4])
    num_res_blocks: int = 2
    z_channels: int = 32

@dataclass
class AutoEncoderSmallDecoderParams:
    resolution: int = 256
    in_channels: int = 3
    ch: int = 128
    ch_encoder: int = 96
    out_ch: int = 3
    ch_mult: list[int] = field(default_factory=lambda: [1, 2, 4, 4])
    num_res_blocks: int = 2
    z_channels: int = 32


def swish(x: Tensor) -> Tensor:
    return nn.functional.silu(x, inplace=True)


_NORM_BAND_TARGET_PIXELS = 1_000_000
_BAND_TARGET_BYTES = 512 << 20
_BAND_MIN_INPUT_BYTES = 1 << 30


def _band_h_for_bytes(h, w, channels, floor=32):
    bytes_per_row = max(1, w * channels * 4)
    return max(floor, min(h, _BAND_TARGET_BYTES // bytes_per_row))


def _conv_band_compatible(conv: nn.Conv2d) -> bool:
    return (
        (
            (conv.kernel_size == (3, 3) and conv.padding == (1, 1))
            or (conv.kernel_size == (1, 1) and conv.padding == (0, 0))
        )
        and conv.stride == (1, 1)
        and conv.dilation == (1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
    )


def _group_norm_stats(norm: nn.GroupNorm, x: Tensor, band_h: int):
    b, c, h, w = x.shape
    g = norm.num_groups
    cpg = c // g
    sums = torch.zeros((b, g), dtype=torch.float64, device=x.device)
    sumsq = torch.zeros((b, g), dtype=torch.float64, device=x.device)
    for r0 in range(0, h, band_h):
        r1 = min(h, r0 + band_h)
        xb = x[:, :, r0:r1, :].to(torch.float32).contiguous()
        xb = xb.view(b, g, cpg, r1 - r0, w)
        sums += xb.sum(dim=(2, 3, 4), dtype=torch.float64)
        sumsq += xb.square().sum(dim=(2, 3, 4), dtype=torch.float64)
    count = cpg * h * w
    mean = (sums / count).to(torch.float32).view(b, g, 1, 1, 1)
    var = (sumsq / count) - (sums / count).square()
    inv_std = torch.rsqrt(var + norm.eps).to(torch.float32).view(b, g, 1, 1, 1)
    weight = (
        norm.weight.to(torch.float32).view(1, g, cpg, 1, 1)
        if norm.weight is not None
        else None
    )
    bias = (
        norm.bias.to(torch.float32).view(1, g, cpg, 1, 1)
        if norm.bias is not None
        else None
    )
    return g, cpg, mean, inv_std, weight, bias


def _norm_silu_band(xb, g, cpg, mean, inv_std, weight, bias):
    b, c, bh, w = xb.shape
    y = xb.view(b, g, cpg, bh, w)
    y = (y - mean) * inv_std
    if weight is not None:
        y = y * weight + bias
    return nn.functional.silu(y, inplace=True)


def _group_norm_silu(norm: nn.GroupNorm, x: Tensor) -> Tensor:
    if (
        x.device.type != "cuda"
        or x.dim() != 4
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.numel() * x.element_size() < _BAND_MIN_INPUT_BYTES
    ):
        return swish(norm(x))
    b, c, h, w = x.shape
    band_h = max(16, min(h, _NORM_BAND_TARGET_PIXELS // w))
    if band_h >= h:
        return swish(norm(x))
    g, cpg, mean, inv_std, weight, bias = _group_norm_stats(norm, x, band_h)
    out = torch.empty_like(x)
    for r0 in range(0, h, band_h):
        r1 = min(h, r0 + band_h)
        xb = x[:, :, r0:r1, :].to(torch.float32).contiguous()
        y = _norm_silu_band(xb, g, cpg, mean, inv_std, weight, bias)
        out[:, :, r0:r1, :] = y.view(b, c, r1 - r0, w).to(x.dtype)
        del xb, y
    return out


def _conv2d_banded(conv: nn.Conv2d, x: Tensor) -> Tensor:
    if (
        x.device.type != "cuda"
        or x.dim() != 4
        or not _conv_band_compatible(conv)
        or x.numel() * x.element_size() < _BAND_MIN_INPUT_BYTES
    ):
        return conv(x)
    b, c, h, w = x.shape
    band_h = _band_h_for_bytes(h, w, c, floor=64)
    if band_h >= h:
        return conv(x)
    out = None
    is1x1 = conv.kernel_size == (1, 1)
    for r0 in range(0, h, band_h):
        r1 = min(h, r0 + band_h)
        if is1x1:
            xb = x[:, :, r0:r1, :]
            pad_y = (0, 0)
            conv_pad = (0, 0)
        else:
            top = max(0, r0 - 1)
            bot = min(h, r1 + 1)
            xb = x[:, :, top:bot, :]
            pad_y = (1 if r0 == 0 else 0, 1 if r1 == h else 0)
            conv_pad = (0, 1)
        if pad_y != (0, 0):
            xb = nn.functional.pad(xb, (0, 0, pad_y[0], pad_y[1]))
        y = nn.functional.conv2d(
            xb,
            conv.weight,
            conv.bias,
            stride=conv.stride,
            padding=conv_pad,
            dilation=conv.dilation,
            groups=conv.groups,
        )
        if out is None:
            out = torch.empty((b, y.shape[1], h, w), dtype=y.dtype, device=x.device)
        out[:, :, r0:r1, :] = y
        del xb, y
    return out


def _group_norm_silu_conv(norm: nn.GroupNorm, conv: nn.Conv2d, x: Tensor) -> Tensor:
    if (
        x.device.type != "cuda"
        or x.dim() != 4
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not _conv_band_compatible(conv)
        or x.numel() * x.element_size() < _BAND_MIN_INPUT_BYTES
    ):
        return _conv2d_banded(conv, _group_norm_silu(norm, x))
    b, c, h, w = x.shape
    conv_band_h = _band_h_for_bytes(h, w, c, floor=64)
    if conv_band_h >= h:
        return _conv2d_banded(conv, _group_norm_silu(norm, x))
    norm_band_h = max(16, min(h, _NORM_BAND_TARGET_PIXELS // w))
    g, cpg, mean, inv_std, weight, bias = _group_norm_stats(
        norm, x, norm_band_h
    )
    out = None
    for r0 in range(0, h, conv_band_h):
        r1 = min(h, r0 + conv_band_h)
        top = max(0, r0 - 1)
        bot = min(h, r1 + 1)
        xb = x[:, :, top:bot, :].to(torch.float32).contiguous()
        y = _norm_silu_band(xb, g, cpg, mean, inv_std, weight, bias)
        yb = y.view(b, c, bot - top, w).to(x.dtype)
        pad_y = (1 if r0 == 0 else 0, 1 if r1 == h else 0)
        if pad_y != (0, 0):
            yb = nn.functional.pad(yb, (0, 0, pad_y[0], pad_y[1]))
        yc = nn.functional.conv2d(
            yb,
            conv.weight,
            conv.bias,
            stride=conv.stride,
            padding=(0, 1),
            dilation=conv.dilation,
            groups=conv.groups,
        )
        if out is None:
            out = torch.empty((b, yc.shape[1], h, w), dtype=yc.dtype, device=x.device)
        out[:, :, r0:r1, :] = yc
        del xb, y, yb, yc
    return out


def _upsample_conv_banded(conv: nn.Conv2d, x: Tensor) -> Tensor:
    if (
        x.device.type != "cuda"
        or x.dim() != 4
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not _conv_band_compatible(conv)
        or x.numel() * x.element_size() < _BAND_MIN_INPUT_BYTES
    ):
        y = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return _conv2d_banded(conv, y)
    b, c, h, w = x.shape
    oh, ow = 2 * h, 2 * w
    band_h = _band_h_for_bytes(oh, ow, c, floor=64)
    if band_h >= oh:
        y = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return _conv2d_banded(conv, y)
    out = None
    for r0 in range(0, oh, band_h):
        r1 = min(oh, r0 + band_h)
        in_top = max(0, (r0 - 1) // 2)
        in_bot = min(h, r1 // 2 + 1)
        ub = nn.functional.interpolate(
            x[:, :, in_top:in_bot, :], scale_factor=2.0, mode="nearest"
        )
        g_start = max(0, r0 - 1)
        g_end = min(oh - 1, r1)
        ub = ub[:, :, g_start - 2 * in_top : g_end - 2 * in_top + 1, :]
        pad_y = (1 if r0 == 0 else 0, 1 if r1 == oh else 0)
        if pad_y != (0, 0):
            ub = nn.functional.pad(ub, (0, 0, pad_y[0], pad_y[1]))
        yc = nn.functional.conv2d(
            ub,
            conv.weight,
            conv.bias,
            stride=conv.stride,
            padding=(0, 1),
            dilation=conv.dilation,
            groups=conv.groups,
        )
        if out is None:
            out = torch.empty((b, yc.shape[1], oh, ow), dtype=yc.dtype, device=x.device)
        out[:, :, r0:r1, :] = yc
        del ub, yc
    return out


_ENCODE_FP32_ENV = "FLUX2_VAE_ENC_FP32"
_DECODE_FP32_ENV = "FLUX2_VAE_DEC_FP32"


def _conv_autocast(device, env_name):
    if (
        device.type == "cuda"
        and os.environ.get(env_name, "").lower()
        not in ("1", "true", "yes", "on")
    ):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _encode_autocast(device):
    return _conv_autocast(device, _ENCODE_FP32_ENV)


def _decode_autocast(device):
    return _conv_autocast(device, _DECODE_FP32_ENV)


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        self.norm = nn.GroupNorm(
            num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
        )

        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def attention(self, h_: Tensor) -> Tensor:
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b 1 (h w) c").contiguous()
        k = rearrange(k, "b c h w -> b 1 (h w) c").contiguous()
        v = rearrange(v, "b c h w -> b 1 (h w) c").contiguous()
        h_ = nn.functional.scaled_dot_product_attention(q, k, v)

        return rearrange(h_, "b 1 (h w) c -> b c h w", h=h, w=w, c=c, b=b)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(
            num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
        )
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.norm2 = nn.GroupNorm(
            num_groups=32, num_channels=out_channels, eps=1e-6, affine=True
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        if self.in_channels != self.out_channels:
            self.nin_shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0
            )

    def forward(self, x):
        h = x
        h = _group_norm_silu_conv(self.norm1, self.conv1, h)
        h = _group_norm_silu_conv(self.norm2, self.conv2, h)

        if self.in_channels != self.out_channels:
            x = _conv2d_banded(self.nin_shortcut, x)

        if torch.is_grad_enabled():
            return x + h
        return h.add_(x)


class Downsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        # no asymmetric padding in torch conv, must do it ourselves
        self.conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=2, padding=0
        )

    def forward(self, x: Tensor):
        pad = (0, 1, 0, 1)
        x = nn.functional.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)
        return x


class Upsample(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x: Tensor):
        return _upsample_conv_banded(self.conv, x)


class Encoder(nn.Module):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
    ):
        super().__init__()
        self.quant_conv = torch.nn.Conv2d(2 * z_channels, 2 * z_channels, 1)
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.z_channels = z_channels
        # downsampling
        self.conv_in = nn.Conv2d(
            in_channels, self.ch, kernel_size=3, stride=1, padding=1
        )

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        block_in = self.ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # end
        self.norm_out = nn.GroupNorm(
            num_groups=32, num_channels=block_in, eps=1e-6, affine=True
        )
        self.conv_out = nn.Conv2d(
            block_in, 2 * z_channels, kernel_size=3, stride=1, padding=1
        )
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, x: Tensor) -> Tensor:
        # downsampling
        h = self.conv_in(x)
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    h = ckpt.checkpoint(self.down[i_level].block[i_block], h)
                    if len(self.down[i_level].attn) > 0:
                        h = ckpt.checkpoint(self.down[i_level].attn[i_block], h)
                else:
                    h = self.down[i_level].block[i_block](h)
                    if len(self.down[i_level].attn) > 0:
                        h = self.down[i_level].attn[i_block](h)
            if i_level != self.num_resolutions - 1:
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    h = ckpt.checkpoint(self.down[i_level].downsample, h)
                else:
                    h = self.down[i_level].downsample(h)

        # middle
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            h = ckpt.checkpoint(self.mid.block_1, h)
            h = ckpt.checkpoint(self.mid.attn_1, h)
            h = ckpt.checkpoint(self.mid.block_2, h)
        else:
            h = self.mid.block_1(h)
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h)
        # end
        h = _group_norm_silu_conv(self.norm_out, self.conv_out, h)
        # deterministic encode consumes only the mean half of the KL moments
        h = nn.functional.conv2d(
            h,
            self.quant_conv.weight[: self.z_channels],
            self.quant_conv.bias[: self.z_channels],
        )
        return h


class Decoder(nn.Module):
    def __init__(
        self,
        ch: int,
        out_ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        in_channels: int,
        resolution: int,
        z_channels: int,
    ):
        super().__init__()
        self.post_quant_conv = torch.nn.Conv2d(z_channels, z_channels, 1)
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.ffactor = 2 ** (self.num_resolutions - 1)

        # compute in_ch_mult, block_in and curr_res at lowest res
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // 2 ** (self.num_resolutions - 1)
        self.z_shape = (1, z_channels, curr_res, curr_res)

        # z to block_in
        self.conv_in = nn.Conv2d(
            z_channels, block_in, kernel_size=3, stride=1, padding=1
        )

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # prepend to get consistent order

        # end
        self.norm_out = nn.GroupNorm(
            num_groups=32, num_channels=block_in, eps=1e-6, affine=True
        )
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, z: Tensor) -> Tensor:
        z = self.post_quant_conv(z)

        # get dtype for proper tracing
        upscale_dtype = next(self.up.parameters()).dtype

        # z to block_in
        h = self.conv_in(z)

        # middle
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            h = ckpt.checkpoint(self.mid.block_1, h)
            h = ckpt.checkpoint(self.mid.attn_1, h)
            h = ckpt.checkpoint(self.mid.block_2, h)
        else:
            h = self.mid.block_1(h)
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h)

        # cast to proper dtype
        h = h.to(upscale_dtype)
        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    h = ckpt.checkpoint(self.up[i_level].block[i_block], h)
                    if len(self.up[i_level].attn) > 0:
                        h = ckpt.checkpoint(self.up[i_level].attn[i_block], h)
                else:
                    h = self.up[i_level].block[i_block](h)
                    if len(self.up[i_level].attn) > 0:
                        h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    h = ckpt.checkpoint(self.up[i_level].upsample, h)
                else:
                    h = self.up[i_level].upsample(h)

        # end
        h = _group_norm_silu_conv(self.norm_out, self.conv_out, h)
        return h


class AutoEncoder(nn.Module, OstrisModelMixin):
    # ---- comfy weight sources (the flux2 vae_id's file resolution) ----
    # One physical file, one download source. The comfy repos of the models
    # that use this vae publish it byte-identical, so a
    # non-gated one is the default source and the job's own repo never has to
    # carry it. Chosen over the flux3 package repo's copy of the same name
    # because that one is not byte-identical to the file we train on (and is
    # gated); FLUX.2's own BFL/Comfy-Org repos are gated too.
    aitk_subfolder = "vae"
    aitk_comfy_repo = "Comfy-Org/MOSS-Image"
    # every standard name_or_path of a model on this vae maps to the same
    # properly-named file; a job naming any of them fetches one shared vae
    aitk_comfy_weight_names = {
        # every standard name_or_path of a model on this vae maps to the same
        # properly-named file; a job naming any of them fetches one shared vae
        # from the single ungated source repo (keys name jobs' repos, not
        # hosts -- some carry no vae/ dir at all, and the flux3 package copy
        # is not byte-identical), so each non-default entry pins its source
        "black-forest-labs/flux-3-image-klein-comfy": {
            "repo": "Comfy-Org/MOSS-Image",
            "files": ["vae/flux2-vae.safetensors"],
        },
        "Comfy-Org/Fibo-2.0": {
            "repo": "Comfy-Org/MOSS-Image",
            "files": ["vae/flux2-vae.safetensors"],
        },
        "Comfy-Org/MOSS-Image": ["vae/flux2-vae.safetensors"],
        # ideogram4's only official release is quantized (fp8/nf4, diffusers
        # layout); its comfy packaging ships the same byte-identical vae
        "Comfy-Org/Ideogram-4": {
            "repo": "Comfy-Org/MOSS-Image",
            "files": ["vae/flux2-vae.safetensors"],
        },
        # Ideogram 4.6's comfy package hosts its own copy at the same path
        "ideogram-ai/Ideogram-4.6-dev-Comfy": ["vae/flux2-vae.safetensors"],
        "OpenMOSS-Team/MOSS-Image-Base": {
            "repo": "Comfy-Org/MOSS-Image",
            "files": ["vae/flux2-vae.safetensors"],
        },
    }

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        # small decoder builds report 96ch at the first decoder block
        if state_dict["decoder.up.0.block.0.conv1.bias"].shape[0] == 96:
            return AutoEncoderSmallDecoderParams()
        return AutoEncoderParams()

    def __init__(self, params: AutoEncoderParams):
        super().__init__()
        self.params = params
        self.encoder = Encoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        decoder_ch = params.ch
        if hasattr(params, "ch_encoder"):
            decoder_ch = params.ch_encoder
        self.decoder = Decoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=decoder_ch,
            out_ch=params.out_ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )

        self.bn_eps = 1e-4
        self.bn_momentum = 0.1
        self.ps = [2, 2]
        self.bn = torch.nn.BatchNorm2d(
            math.prod(self.ps) * params.z_channels,
            eps=self.bn_eps,
            momentum=self.bn_momentum,
            affine=False,
            track_running_stats=True,
        )
        self._gradient_checkpointing = False

    @property
    def gradient_checkpointing(self):
        return self._gradient_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool):
        self._gradient_checkpointing = value
        self.encoder.gradient_checkpointing = value
        self.decoder.gradient_checkpointing = value

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True
        self.encoder.enable_gradient_checkpointing()
        self.decoder.enable_gradient_checkpointing()

    @classmethod
    def load_to_device(cls, file_path: str, device) -> "AutoEncoder":
        """Stream a comfy-layout checkpoint onto ``device`` at the precision
        it ships in (the file's own mix, fp32 for the shipped flux2 vae).

        Vendored on the minimax_h3 / qwen_image pattern: the shell is built
        with meta parameters, tensors materialize on the device one at a time
        (peak ram is the largest tensor, never the model), and the load is
        ``strict=True`` so a wrong file dies here instead of leaving part of
        the network at its initialization. There is no dtype argument: the
        upstream "cast the vae to the job's dtype" step is what rounds the
        latents, so this path cannot ask for it.
        """
        from accelerate import init_empty_weights
        from toolkit.util.weight_source import WeightSource

        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with init_empty_weights(include_buffers=False):
            model = cls(cls._params_from_checkpoint(file_path))
        state = WeightSource.open(file_path).materialize(dev)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        # the meta shell leaves non-persistent buffers at their init device;
        # parameters are already resident so this only relocates those
        model.to(dev)
        model.eval().requires_grad_(False)
        return model

    @staticmethod
    def _params_from_checkpoint(file_path: str):
        """The file decides the architecture, from its header alone (no weight
        read): small-decoder builds report 96ch at the first decoder block."""
        from safetensors import safe_open

        with safe_open(file_path, framework="pt") as f:
            width = f.get_slice("decoder.up.0.block.0.conv1.bias").get_shape()[0]
        return AutoEncoderSmallDecoderParams() if width == 96 else AutoEncoderParams()

    def normalize(self, z):
        self.bn.eval()
        return self.bn(z)

    def inv_normalize(self, z):
        self.bn.eval()
        s = torch.sqrt(self.bn.running_var.view(1, -1, 1, 1) + self.bn_eps)
        m = self.bn.running_mean.view(1, -1, 1, 1)
        return z * s + m

    def encode(self, x: Tensor) -> Tensor:
        with _encode_autocast(self.device):
            z = self.encoder(x)
        z = rearrange(
            z,
            "... c (i pi) (j pj)  -> ... (c pi pj) i j",
            pi=self.ps[0],
            pj=self.ps[1],
        )
        # normalize and return canonical fp32 latents even under autocast encode
        z = self.normalize(z.float())
        return z

    def decode(self, z: Tensor) -> Tensor:
        z = self.inv_normalize(z)
        z = rearrange(
            z,
            "... (c pi pj) i j -> ... c (i pi) (j pj)",
            pi=self.ps[0],
            pj=self.ps[1],
        )
        with _decode_autocast(self.device):
            dec = self.decoder(z)
        return dec.float()

    # -- the vae does the vae work ------------------------------------------------
    # These are what phase 1 caches and what sampling decodes, so they belong to
    # the vae rather than to any model: device and precision come from this
    # module's own parameters, which is what makes one cached latent valid for
    # every model that declares this id, and what stops a job config from
    # rounding the latents. device/dtype say where the CALLER wants the result;
    # they never change how it is computed. Residency is the holder's job.

    @torch.no_grad()
    def encode_images(self, image_list, device=None, dtype=None) -> Tensor:
        """Images (C, H, W) in [-1, 1], or a stacked batch -> normalized latents
        (B, 128, H/16, W/16): encode(), i.e. 2x2-packed + BatchNorm normalized,
        the exact form the DiT consumes."""
        if isinstance(image_list, Tensor) and image_list.dim() == 4:
            batch = image_list.to(self.device, dtype=self.dtype)
        else:
            batch = torch.stack([img.to(self.device, dtype=self.dtype) for img in image_list])
        z = self.encode(batch)
        return z if device is None and dtype is None else z.to(device, dtype=dtype)

    @torch.no_grad()
    def decode_latents(self, latents: Tensor, device=None, dtype=None) -> Tensor:
        """Normalized latents (B, 128, h, w) -> images in [-1, 1]."""
        images = self.decode(latents.to(self.device, dtype=self.dtype))
        return images if device is None and dtype is None else images.to(device, dtype=dtype)


_NUM_RESOLUTIONS = 4

# ----------------------------------------------------------------------
# the flux2 vae_id contract: file resolution + load
# ----------------------------------------------------------------------


def _load_flux2_vae(model):
    """Resolve the properly-named comfy file through the generic door (the
    ``vae_path`` model_kwargs override short-circuits it) and stream it onto
    the vae device at the precision it ships in. Candidate names and the
    download source are declared on the class, so no model carries vae file
    knowledge and no job's own repo has to ship the vae.

    One file, one build: the ``flux2-vae_small.safetensors`` sibling in the
    same repo is a decode-only build (identical encoder, narrowed decoder)
    and is deliberately not a candidate -- resolution is by exact filename,
    so it can never be picked up here."""
    path = model._resolve_comfy_file("vae", AutoEncoder)
    model.print_and_status_update(f"Loading image VAE from {path}")
    return AutoEncoder.load_to_device(path, model.vae_device_torch)


register_vae_entry(
    VaeEntry(
        vae_id="flux2",
        components={"vae": AutoEncoder},
        load=_load_flux2_vae,
    )
)
