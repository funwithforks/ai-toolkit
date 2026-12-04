# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stable Audio Open VAE — self-contained model definitions.

Adapted from https://github.com/GAIR-NLP/daVinci-MagiHuman (Apache-2.0),
which extracted the minimal VAE subset from Stability-AI/stable-audio-tools.
All external dependencies on the original stable_audio_tools package
are eliminated; this file only requires PyTorch.

The architecture classes below are the MAGI-2 preview vendor tree's
(``vendor/magi2/inference/model/sa_audio_vae.py``) verbatim, so a checkpoint
that loads there loads here. On top of them sits the fork-side component
class ``StableAudioOpenVAE``: comfy-door metadata, the streaming
``load_to_device`` loader (the released file is the full diffusion_cond
checkpoint; only ``pretransform.model.*`` is read), an fp32 pin, and
encode/decode at the component's shipped precision.

The pretransform config below is vendored from the released
``stable-audio-open-1.0/model_config.json`` (same values, mechanically
compared): oobleck encoder 2→128 latent channels (the mean/log-scale pair
the vae bottleneck splits into 2×64), strides [2,4,4,8,8] product 2048 =
the downsampling ratio, snake activations, no final tanh; sample rate
44100, io_channels 2. The release's rescale stats are identity
(``mean=[0.0]``, ``std=[1.0]``), so encode/decode pass latents through
unmodified.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from toolkit.models.v2._mixin import OstrisModelMixin

# ---------------------------------------------------------------------------
#  Activations
# ---------------------------------------------------------------------------

def _snake_beta(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True,
                 alpha_logscale: bool = True):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = nn.Parameter(torch.zeros(in_features) * alpha)
        self.beta = nn.Parameter(torch.zeros(in_features) * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha, beta = torch.exp(alpha), torch.exp(beta)
        return _snake_beta(x, alpha, beta)


def _get_activation(activation: Literal["elu", "snake", "none"], channels: int | None = None) -> nn.Module:
    if activation == "elu":
        return nn.ELU()
    if activation == "snake":
        return SnakeBeta(channels)
    if activation == "none":
        return nn.Identity()
    raise ValueError(f"Unknown activation {activation}")


# ---------------------------------------------------------------------------
#  Weight-normed convolutions
# ---------------------------------------------------------------------------

def wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


# ---------------------------------------------------------------------------
#  Bottleneck
# ---------------------------------------------------------------------------

class VAEBottleneck(nn.Module):
    def encode(self, x: torch.Tensor, return_info: bool = False, **kwargs):
        mean, scale = x.chunk(2, dim=1)
        stdev = F.softplus(scale) + 1e-4
        var = stdev * stdev
        logvar = torch.log(var)
        latents = torch.randn_like(mean) * stdev + mean
        kl = (mean * mean + var - logvar - 1).sum(1).mean()
        if return_info:
            return latents, {"kl": kl}
        return latents

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        """Posterior mean (the deterministic bottleneck pick; the sampling
        path in encode() is the stochastic one)."""
        return x.chunk(2, dim=1)[0]


# ---------------------------------------------------------------------------
#  Encoder / Decoder blocks
# ---------------------------------------------------------------------------

class ResidualUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, use_snake: bool = False):
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        act = "snake" if use_snake else "elu"
        self.layers = nn.Sequential(
            _get_activation(act, channels=out_channels),
            wn_conv1d(in_channels, out_channels, kernel_size=7, dilation=dilation, padding=padding),
            _get_activation(act, channels=out_channels),
            wn_conv1d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + x


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, use_snake: bool = False):
        super().__init__()
        act = "snake" if use_snake else "elu"
        self.layers = nn.Sequential(
            ResidualUnit(in_channels, in_channels, 1, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 3, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 9, use_snake=use_snake),
            _get_activation(act, channels=in_channels),
            wn_conv1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride,
                     padding=math.ceil(stride / 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 use_snake: bool = False, use_nearest_upsample: bool = False):
        super().__init__()
        act = "snake" if use_snake else "elu"
        if use_nearest_upsample:
            upsample = nn.Sequential(
                nn.Upsample(scale_factor=stride, mode="nearest"),
                wn_conv1d(in_channels, out_channels, kernel_size=2 * stride, stride=1,
                         bias=False, padding="same"),
            )
        else:
            upsample = wn_conv_transpose1d(in_channels, out_channels, kernel_size=2 * stride,
                                         stride=stride, padding=math.ceil(stride / 2))
        self.layers = nn.Sequential(
            _get_activation(act, channels=in_channels),
            upsample,
            ResidualUnit(out_channels, out_channels, 1, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 3, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 9, use_snake=use_snake),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ---------------------------------------------------------------------------
#  Encoder / Decoder
# ---------------------------------------------------------------------------

class OobleckEncoder(nn.Module):
    def __init__(self, in_channels: int = 2, channels: int = 128, latent_dim: int = 32,
                 c_mults: list[int] | None = None, strides: list[int] | None = None,
                 use_snake: bool = False, **_kwargs):
        super().__init__()
        c_mults = [1, 2, 4, 8] if c_mults is None else c_mults
        strides = [2, 4, 8, 8] if strides is None else strides
        c_mults = [1] + list(c_mults)
        layers: list[nn.Module] = [wn_conv1d(in_channels, c_mults[0] * channels, kernel_size=7, padding=3)]
        for i in range(len(c_mults) - 1):
            layers.append(EncoderBlock(c_mults[i] * channels, c_mults[i + 1] * channels,
                                       strides[i], use_snake=use_snake))
        act = "snake" if use_snake else "elu"
        layers.extend([
            _get_activation(act, channels=c_mults[-1] * channels),
            wn_conv1d(c_mults[-1] * channels, latent_dim, kernel_size=3, padding=1),
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    def __init__(self, out_channels: int = 2, channels: int = 128, latent_dim: int = 32,
                 c_mults: list[int] | None = None, strides: list[int] | None = None,
                 use_snake: bool = False, use_nearest_upsample: bool = False,
                 final_tanh: bool = True, **_kwargs):
        super().__init__()
        c_mults = [1, 2, 4, 8] if c_mults is None else c_mults
        strides = [2, 4, 8, 8] if strides is None else strides
        c_mults = [1] + list(c_mults)
        layers: list[nn.Module] = [wn_conv1d(latent_dim, c_mults[-1] * channels, kernel_size=7, padding=3)]
        for i in range(len(c_mults) - 1, 0, -1):
            layers.append(DecoderBlock(c_mults[i] * channels, c_mults[i - 1] * channels,
                                       strides[i - 1], use_snake=use_snake,
                                       use_nearest_upsample=use_nearest_upsample))
        act = "snake" if use_snake else "elu"
        layers.extend([
            _get_activation(act, channels=c_mults[0] * channels),
            wn_conv1d(c_mults[0] * channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.Tanh() if final_tanh else nn.Identity(),
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ---------------------------------------------------------------------------
#  AudioAutoencoder
# ---------------------------------------------------------------------------

class AudioAutoencoder(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, latent_dim: int,
                 downsampling_ratio: int, sample_rate: int, io_channels: int = 2,
                 bottleneck: nn.Module | None = None, in_channels: int | None = None,
                 out_channels: int | None = None, soft_clip: bool = False):
        super().__init__()
        self.downsampling_ratio = downsampling_ratio
        self.sample_rate = sample_rate
        self.latent_dim = latent_dim
        self.io_channels = io_channels
        self.in_channels = in_channels or io_channels
        self.out_channels = out_channels or io_channels
        self.bottleneck = bottleneck
        self.encoder = encoder
        self.decoder = decoder
        self.soft_clip = soft_clip

    def encode(self, audio: torch.Tensor, skip_bottleneck: bool = False,
               return_info: bool = False, **kwargs) -> torch.Tensor:
        info: dict[str, Any] = {}
        latents = self.encoder(audio)
        info["pre_bottleneck_latents"] = latents
        if self.bottleneck is not None and not skip_bottleneck:
            latents, bottleneck_info = self.bottleneck.encode(latents, return_info=True, **kwargs)
            info.update(bottleneck_info)
        if return_info:
            return latents, info
        return latents

    def decode(self, latents: torch.Tensor, skip_bottleneck: bool = False, **kwargs) -> torch.Tensor:
        if self.bottleneck is not None and not skip_bottleneck:
            latents = self.bottleneck.decode(latents)
        decoded = self.decoder(latents, **kwargs)
        if self.soft_clip:
            decoded = torch.tanh(decoded)
        return decoded


# ---------------------------------------------------------------------------
#  Factory helpers
# ---------------------------------------------------------------------------

def _create_encoder(cfg: dict) -> nn.Module:
    assert cfg.get("type") == "oobleck", f"Only oobleck encoder supported, got {cfg.get('type')}"
    enc = OobleckEncoder(**cfg["config"])
    if not cfg.get("requires_grad", True):
        for p in enc.parameters():
            p.requires_grad = False
    return enc


def _create_decoder(cfg: dict) -> nn.Module:
    assert cfg.get("type") == "oobleck", f"Only oobleck decoder supported, got {cfg.get('type')}"
    dec = OobleckDecoder(**cfg["config"])
    if not cfg.get("requires_grad", True):
        for p in dec.parameters():
            p.requires_grad = False
    return dec


def _create_bottleneck(cfg: dict) -> nn.Module:
    assert cfg.get("type") == "vae", f"Only vae bottleneck supported, got {cfg.get('type')}"
    bn = VAEBottleneck()
    if not cfg.get("requires_grad", True):
        for p in bn.parameters():
            p.requires_grad = False
    return bn


def create_model_from_config(config: dict) -> AudioAutoencoder:
    """Build an AudioAutoencoder from a Stable Audio Open config dict."""
    assert config.get("model_type") == "autoencoder"
    ae = config["model"]
    encoder = _create_encoder(ae["encoder"])
    decoder = _create_decoder(ae["decoder"])
    bottleneck = _create_bottleneck(ae["bottleneck"]) if ae.get("bottleneck") else None
    return AudioAutoencoder(
        encoder=encoder, decoder=decoder,
        latent_dim=ae["latent_dim"], downsampling_ratio=ae["downsampling_ratio"],
        sample_rate=config["sample_rate"], io_channels=ae["io_channels"],
        bottleneck=bottleneck,
        in_channels=ae.get("in_channels"), out_channels=ae.get("out_channels"),
        soft_clip=ae["decoder"].get("soft_clip", False),
    )


# released stable-audio-open-1.0 pretransform config, vendored from
# model_config.json (model.pretransform.config + top-level sample_rate):
# a load needs the weights file and nothing else.
SA_PRETRANSFORM_CONFIG = {
    "model_type": "autoencoder",
    "sample_rate": 44100,
    "model": {
        "encoder": {
            "type": "oobleck",
            "requires_grad": False,
            "config": {
                "in_channels": 2,
                "channels": 128,
                "c_mults": [1, 2, 4, 8, 16],
                "strides": [2, 4, 4, 8, 8],
                "latent_dim": 128,
                "use_snake": True,
            },
        },
        "decoder": {
            "type": "oobleck",
            "config": {
                "out_channels": 2,
                "channels": 128,
                "c_mults": [1, 2, 4, 8, 16],
                "strides": [2, 4, 4, 8, 8],
                "latent_dim": 64,
                "use_snake": True,
                "final_tanh": False,
            },
        },
        "bottleneck": {"type": "vae"},
        "latent_dim": 64,
        "downsampling_ratio": 2048,
        "io_channels": 2,
    },
}

# the released pretransform applies (x - mean)/std with these stats; the
# shipped values are identity, so the component omits the arithmetic.
SA_RESCALE_MEAN = [0.0]
SA_RESCALE_STD = [1.0]

# checkpoint key prefix of the pretransform weights inside the full
# diffusion_cond model.safetensors
_PRETRANSFORM_PREFIX = "pretransform.model."

# comfy candidates: the file path within the hosting repo
_SAO_FILES = ["stable-audio-open-1.0/model.safetensors"]


class StableAudioOpenVAE(nn.Module, OstrisModelMixin):
    """Frozen Stable Audio Open autoencoder, the MAGI-2 audio side.

    - ``encode``: stereo waveform ``(B, 2, samples)`` at 44.1 kHz ->
      latents ``(B, 64, T)`` via the posterior **mean** (deterministic
      cache bytes; the stochastic sample path stays available through
      ``AudioAutoencoder.encode``)
    - ``decode``: latents ``(B, 64, T)`` -> waveform ``(B, 2, T * 2048)``

    The latent rescale of the release is identity, so latents are the raw
    bottleneck output. Pinned to fp32: the producer encodes in fp32 and
    the caches store fp32.
    """

    SAMPLE_RATE = 44100
    HOP_LENGTH = 2048
    LATENT_CHANNELS = 64

    # comfy door: the file is hosted by the MAGI-2 preview repo under
    # stable-audio-open-1.0/ (full diffusion_cond checkpoint; only
    # pretransform.model.* keys are read). Keys cover the name_or_path
    # values a magi2 job carries: the wan release id (the video side's
    # identity through the shared wan_2.2_vae id) and the magi2 repo ids.
    # Keys other than the hosting repo pin it explicitly.
    aitk_comfy_repo = "sand-ai/MAGI-2-preview"
    aitk_comfy_weight_names: ClassVar[dict] = {
        "sand-ai/MAGI-2-preview": _SAO_FILES,
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers": {
            "repo": "sand-ai/MAGI-2-preview",
            "files": _SAO_FILES,
        },
        "colinb83/MAGI-2-preview-NVFP4": {
            "repo": "sand-ai/MAGI-2-preview",
            "files": _SAO_FILES,
        },
    }

    def __init__(self):
        super().__init__()
        self.autoencoder = create_model_from_config(SA_PRETRANSFORM_CONFIG)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def sample_rate(self) -> int:
        return self.SAMPLE_RATE

    @property
    def downsampling_ratio(self) -> int:
        return self.HOP_LENGTH

    def _apply(self, fn, recurse=True):
        # fp32 pin: device moves pass through, but any cast that would land
        # a float tensor in a non-fp32 dtype is rewritten to a device-move
        # of the original tensor kept at fp32.
        def guarded(t):
            out = fn(t)
            if (
                torch.is_tensor(out)
                and out.is_floating_point()
                and out.dtype != torch.float32
            ):
                return t.to(device=out.device, dtype=torch.float32)
            return out

        return super()._apply(guarded, recurse)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Stereo waveform ``(B, 2, samples)`` at 44.1 kHz -> normalized-
        identity latents ``(B, 64, T)`` (posterior mean). The tail is
        zero-padded to a multiple of the 2048-sample hop."""
        waveform = waveform.float()
        remainder = waveform.shape[-1] % self.HOP_LENGTH
        if remainder:
            waveform = F.pad(waveform, (0, self.HOP_LENGTH - remainder))
        pre = self.autoencoder.encoder(waveform)
        return self.autoencoder.bottleneck.mean(pre)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents ``(B, 64, T)`` -> waveform ``(B, 2, T * 2048)``, fp32."""
        latents = latents.float()
        return self.autoencoder.decoder(latents)

    @classmethod
    def load_to_device(cls, file_path, device) -> StableAudioOpenVAE:
        """Stream one checkpoint onto ``device`` at its shipped (fp32)
        precision: meta shell, then only the pretransform.model.* keys —
        the file is the full diffusion_cond checkpoint (~4.9 GB) and the
        diffusion/conditioning towers are never resident here. The
        checkpoint stores the raw weight-norm parametrization
        (``weight_g``/``weight_v``), matching the ``nn.utils.weight_norm``
        modules the architecture is built with; the keys assign directly."""
        import time as _time

        from accelerate import init_empty_weights

        from toolkit.util.weight_source import WeightSource

        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        t0 = _time.perf_counter()
        with init_empty_weights(include_buffers=False):
            model = cls()

        source = WeightSource.open(file_path)
        all_keys = source.keys()
        keys = [k for k in all_keys if k.startswith(_PRETRANSFORM_PREFIX)]
        if not keys:
            raise ValueError(
                f"{file_path}: no {_PRETRANSFORM_PREFIX}* keys — this is not "
                "a stable-audio-open diffusion_cond checkpoint"
            )
        state = {
            k[len(_PRETRANSFORM_PREFIX):]: source.get(k, dev)
            for k in keys
        }
        del source
        state = {
            k: (v.float() if v.is_floating_point() and v.dtype != torch.float32 else v)
            for k, v in state.items()
        }
        model.autoencoder.load_state_dict(state, strict=True, assign=True)
        del state
        model.to(dev)
        model.eval().requires_grad_(False)
        print(
            f"[load-timing] StableAudioOpenVAE: streamed pretransform "
            f"({len(keys)} keys) to {dev} {(_time.perf_counter() - t0):.1f}s"
        )
        return model
