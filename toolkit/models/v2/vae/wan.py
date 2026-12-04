"""The wan-family causal video VAEs: one class per physical encoder, one id each.

This module carries the ``wan_2.1_vae`` and ``wan_2.2_vae`` vae_id contracts:
the component classes (candidate metadata, key layout, loader, and their own
``encode_images`` / ``decode_latents`` methods), plus the registry
registrations. Models join an id by declaring ``vae_id``; a future model on one
of these encoders adds nothing here, and alternate encode paths for THIS vae
live here as this vae's implementation -- they never fork the id.

``WanVAE`` is the 16-channel wan 2.1 VAE that every 14B wan22 model (t2v and
i2v) rides. ``Wan22VAE`` is the 48-channel Wan2.2 TI2V VAE (16x spatial); it
is registered so the id and its normalization are declared through the same
mechanism, and the 5B holder adopts it on its own schedule.

Loading is vendored here on purpose (the same call the qwen_image vae loader
makes): the module shell is built with meta parameters, the checkpoint is
streamed straight onto the target device one tensor at a time (no process-side
copy of the model), and the tensors are assigned as they land. There is no
``dtype`` argument anywhere in this path -- a vae is loaded at the precision it
ships in, and a blanket cast to some other dtype is the loss-of-quality pattern
this fork does not keep. Upstream's ``AutoencoderKL.from_pretrained`` /
``aitk_cast_on_load`` machinery is bypassed entirely rather than opted out of.

File format is not identity: the comfy single-file repack
(``Comfy-Org/Wan_2.2_ComfyUI_Repackaged``) and the diffusers folder hold the
same weights tensor-for-tensor. The repack uses the wan-native module naming
(``encoder.downsamples.*``, root ``conv1``/``conv2``, ``middle.*``/``head``)
while this class's tree is the diffusers one (``quant_conv``, ``down_blocks``/
``up_blocks``, ``mid_block``). The 2.1 rename is diffusers' own
``convert_wan_vae_to_diffusers`` -- the same converter ``from_pretrained`` runs
on an original wan checkpoint, so reading the comfy file matches the diffusers
folder the legacy holder loads, key for key and tensor for tensor. The 2.2
TI2V tree is a different structure (nested residual groups with strided
resample tails) that the 2.1 converter mis-maps, so its rename lives in this
module (``convert_comfy_wan22_state_dict``).
"""

from typing import ClassVar

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan

from ....util.weight_source import WeightSource
from ...vae_registry import VaeEntry, register_vae_entry
from .._mixin import OstrisModelMixin

# Architecture and latent normalization of this physical vae, vendored so a
# load needs nothing but the checkpoint file (no config folder, no hub
# round-trip). These are the AutoencoderKLWan defaults, i.e. the contents of
# the wan ``vae/config.json``; the model cannot be built without them and they
# are what make the latents the distribution the wan models were trained
# against. scale_factor_temporal=4 / scale_factor_spatial=8 are the temporal
# and spatial compression; the dataloader reads scale_factor_temporal off the
# vae config to snap frame counts to the 4n+1 grid.
WAN_VAE_CONFIG = {
    "base_dim": 96,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "z_dim": 16,
    "is_residual": False,
    "in_channels": 3,
    "out_channels": 3,
    "patch_size": None,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 8,
    "latents_mean": [
        -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
    ],
    "latents_std": [
        2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
    ],
}

# The 48-channel Wan2.2 TI2V VAE (16x spatial, 4x temporal): the published
# AutoencoderKLWan vae/config.json of Wan-AI/Wan2.2-TI2V-5B-Diffusers, vendored
# for the same reason as above. The latents_mean/std are the same 48 numbers as
# the "Wan22" entry of the latent format table
# (extensions_built_in/inference_engine/latent_format_tables.py), the
# ComfyUI-mirror preview table.
WAN22_VAE_CONFIG = {
    "base_dim": 160,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "z_dim": 48,
    "is_residual": True,
    "in_channels": 12,
    "out_channels": 12,
    "patch_size": 2,
    "decoder_base_dim": 256,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 16,
    "latents_mean": [
        -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
        -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
        -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
        -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
        -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
        0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
    ],
    "latents_std": [
        0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
        0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
        0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
        0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
        0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
        0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
    ],
}


class WanVAE(AutoencoderKLWan, OstrisModelMixin):
    """The 16-channel Wan 2.1 causal video VAE, shared by the 14B wan22
    family. Registered as the ``wan_2.1_vae`` vae_id entry at the bottom of
    this module.

    Use :meth:`load_to_device` (the entry's loader): it reads a comfy
    single-file checkpoint onto the target device at shipped precision. The
    latent shape is ``(B, z_dim, (F-1)//4 + 1, H//8, W//8)`` for a
    ``(B, C, F, H, W)`` pixel clip.
    """

    # the id's architecture + latent normalization; load_to_device builds from
    # it so a subclass adds a VAE by declaring config, table, and registration
    VAE_CONFIG = WAN_VAE_CONFIG

    # This encoder's own output on the clip ComfyUI's WanImageToVideo node
    # builds for first-frame conditioning: [first_frame, 0.5-gray, ...] in
    # [0,1] space, i.e. 0.0 in the repo's [-1,1] encode convention,
    # normalized with this vae's own latents_mean/std. The causal encoder's
    # temporal state differs per latent frame, so rows are per-index: they
    # cover latent-frame indices 1..4 plus the steady state reached by index
    # ~5. i2v folds fill conditioning frames past the conditioned prefix
    # with these values: the padding content does NOT encode to zero raw
    # latent (the per-channel offset reaches ~2.6), so zeros are out of
    # distribution for checkpoints trained on padded-conditioning clips.
    ENCODED_GRAY: ClassVar[list] = [
        [1.101562, -0.425781, 0.236328, -0.453125, 0.074707, 1.132812, -1.273438, 0.500000,
         -0.683594, 0.074219, 0.773438, -1.539062, -1.257812, 0.554688, -0.267578, -1.046875],
        [1.039062, -1.367188, 0.125977, -0.427734, -0.578125, 2.265625, -1.648438, 1.406250,
         -0.843750, -0.511719, 0.980469, -1.835938, -1.765625, -0.539062, -0.435547, -1.421875],
        [0.984375, -1.742188, 0.138672, -0.019897, -0.574219, 2.609375, -1.921875, 1.601562,
         -1.039062, -0.808594, 1.171875, -1.859375, -1.726562, -0.769531, -0.380859, -1.445312],
        [0.906250, -1.851562, 0.144531, 0.115723, -0.394531, 2.593750, -1.968750, 1.601562,
         -1.046875, -0.839844, 1.187500, -1.804688, -1.617188, -0.847656, -0.341797, -1.359375],
        [0.867188, -1.843750, 0.152344, 0.139648, -0.369141, 2.515625, -1.929688, 1.578125,
         -1.054688, -0.882812, 1.171875, -1.796875, -1.578125, -0.785156, -0.298828, -1.343750],
    ]

    aitk_subfolder = "vae"
    aitk_comfy_repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    # one physical vae behind every wan model this vae serves; the vae is
    # shared across t2v/i2v and the bf16 repacks, so each model name_or_path
    # the holder may declare maps to the one repacked file. The comfy repo
    # hosts the file under a path its model name_or_path does not, so every
    # entry pins the download repo explicitly (the intentional-divergence
    # channel in resolve_comfy_weights).
    aitk_comfy_weight_names: ClassVar[dict] = {
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers": {
            "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "files": ["split_files/vae/wan_2.1_vae.safetensors"],
        },
        "Wan-AI/Wan2.2-I2V-A14B-Diffusers": {
            "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "files": ["split_files/vae/wan_2.1_vae.safetensors"],
        },
    }

    @classmethod
    def blank_latent(cls, channels, frames, device=None, dtype=None):
        """Blank-frame conditioning content for this encoder's latents.

        An i2v conditioning block carries content on every frame: the
        ComfyUI method builds it by VAE-encoding
        ``[first_frame, 0.5-gray, 0.5-gray, ...]`` as one clip, so frames
        past the conditioned prefix hold encoded padding, never zeros --
        the padding does NOT encode to zero raw latent, so zeros are out of
        distribution for checkpoints trained on padded-conditioning clips.
        The fill comes from ``ENCODED_GRAY``, this encoder's own
        gray-padding output.

        Args:
            channels: this encoder's latent channel count
            frames: latent-frame count T of the conditioning block; row k of
                the result holds the fill for latent frame index k. Frame 0
                carries real content in every consumer; it repeats the
                steady state so an unoverwritten row still reads as padding.
            device/dtype: where the returned tensor lands

        Returns:
            (1, channels, frames, 1, 1) broadcastable fill tensor
        """
        if cls.ENCODED_GRAY is None:
            raise ValueError(
                f"{cls.__name__} declares no measured ENCODED_GRAY rows, so "
                "blank conditioning frames cannot be filled. Zeros are out "
                "of distribution for i2v conditioning: measure the encoder's "
                "padding output and declare it, do not fall back to zeros."
            )
        rows = torch.tensor(cls.ENCODED_GRAY, device=device, dtype=dtype)
        if rows.shape[1] != channels:
            raise ValueError(
                f"{cls.__name__}.ENCODED_GRAY declares {rows.shape[1]} "
                f"channels, blank fill requested for {channels}"
            )
        t = int(frames)
        if t < 1:
            raise ValueError(f"frames must be >= 1, got {frames!r}")
        # frame index k >= 1 takes row k - 1, clamped to the steady-state row;
        # index 0 repeats the steady state (real content overwrites it)
        idx = torch.arange(t, device=rows.device).sub(1).clamp_(0, rows.shape[0] - 1)
        idx[0] = rows.shape[0] - 1
        return rows[idx].permute(1, 0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

    @classmethod
    def load_to_device(cls, file_path: str, device) -> "WanVAE":
        """Stream a comfy single-file checkpoint onto ``device``.

        Meta-parameter shell (``include_buffers=False`` keeps computed buffers
        real), tensors materialized on the device one at a time so peak ram is
        the largest tensor and never the model, then assigned in place.
        ``strict=True`` makes a key-layout mistake die at load instead of
        quietly leaving part of the network at its initialization. Nothing
        here takes a dtype: the vae keeps the precision it ships in. Built
        from ``cls.VAE_CONFIG``, so each registered wan vae id gets its own
        architecture and normalization.
        """
        from accelerate import init_empty_weights

        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with init_empty_weights(include_buffers=False):
            model = cls(**cls.VAE_CONFIG)
        state = convert_comfy_wan_state_dict(
            WeightSource.open(file_path).materialize(dev)
        )
        model.load_state_dict(state, strict=True, assign=True)
        del state
        # the meta shell leaves non-persistent buffers wherever they were
        # built; parameters are already resident so this only relocates those
        model.to(dev)
        model.eval().requires_grad_(False)
        return model

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        # the checkpoint carries weights only; the architecture and the
        # latent normalization are properties of this vae, declared above
        return dict(cls.VAE_CONFIG)

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        # only reached by the generic loader (holders not on the registry);
        # the entry's loader maps the keys itself
        return convert_comfy_wan_state_dict(state_dict)

    # -- the vae does the vae work ------------------------------------------------
    # These are what phase 1 caches and what sampling decodes, so they belong to
    # the vae rather than to any model: device and precision come from this
    # module's own parameters, which is what makes one cached latent valid for
    # every model that declares this id, and what stops a job config from
    # rounding the latents. device/dtype say where the CALLER wants the result;
    # they never change how it is computed. Residency is the holder's job.

    # full-resolution decode spikes VRAM; holders opt in to tiling it
    # (decode only; encode stays untiled)
    decode_tiled = False

    @torch.no_grad()
    def encode_images(self, image_list, device=None, dtype=None):
        """``image_list`` is a batch of clips: a single image rides a one-frame
        dim ``(C, H, W)`` -> ``(C, 1, H, W)`` and a video clip is
        ``(F, C, H, W)`` -> ``(C, F, H, W)``, stacked to ``(B, C, F, H, W)``.
        Latents normalize with this vae's own latents_mean/std; the math is the
        legacy wan21 encode path's (bitwise-identical), including the snap to a
        multiple-of-8 frame."""
        self.eval()
        self.requires_grad_(False)

        # pristine fp32 pixels arrive here; the vae decides its own compute
        # dtype, so the inputs move to this module's precision before the
        # encoder runs and device/dtype only reposition the result
        norm_images = []
        for image in image_list:
            image = image.to(self.device, dtype=self.dtype)
            if image.ndim == 3:
                # (C, H, W) -> (C, 1, H, W)
                norm_images.append(image.unsqueeze(1))
            elif image.ndim == 4:
                # (F, C, H, W) -> (C, F, H, W)
                norm_images.append(image.permute(1, 0, 2, 3))
            else:
                raise ValueError(f"Invalid image shape: {image.shape}")

        # stack to (B, C, F, H, W)
        images = torch.stack(norm_images)
        B, C, Fdim, H, W = images.shape

        # snap the spatial size to a multiple of 8 so the downsamples divide
        if H % 8 != 0 or W % 8 != 0:
            target_h = H // 8 * 8
            target_w = W // 8 * 8
            images = images.permute(0, 2, 1, 3, 4).reshape(B * Fdim, C, H, W)
            images = F.interpolate(
                images, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
            images = images.view(B, Fdim, C, target_h, target_w).permute(0, 2, 1, 3, 4)

        latents = self.encode(images).latent_dist.sample()

        latents_mean = (
            torch.tensor(self.config.latents_mean)
            .view(1, self.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.config.latents_std).view(
            1, self.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)

        latents = (latents - latents_mean) * latents_std
        return latents if device is None and dtype is None else latents.to(device, dtype=dtype)

    @torch.no_grad()
    def decode_latents(self, latents, device=None, dtype=None):
        """5D ``(B, z_dim, F, H, W)`` latents -> ``(B, C, F*4, H*8, W*8)``
        pixels. The un-normalize is the exact inverse of encode_images'
        normalize (same reciprocal std), matching the wan22 pipeline decode."""
        latents = latents.to(self.device, dtype=self.dtype)

        latents_mean = (
            torch.tensor(self.config.latents_mean)
            .view(1, self.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.config.latents_std).view(
            1, self.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)
        latents = latents / latents_std + latents_mean

        if self.decode_tiled:
            self.enable_tiling()
        try:
            images = self.decode(latents).sample
        finally:
            if self.decode_tiled:
                self.disable_tiling()

        return images if device is None and dtype is None else images.to(device, dtype=dtype)


class Wan22VAE(WanVAE):
    """The 48-channel Wan2.2 TI2V causal video VAE (16x spatial). Registered
    as the ``wan_2.2_vae`` vae_id entry at the bottom of this module; the 5B
    holder keeps its current load path until its own adoption pass.

    Same comfy streaming loader as :class:`WanVAE`, built from
    ``WAN22_VAE_CONFIG``. The latent shape is
    ``(B, 48, (F-1)//4 + 1, H//16, W//16)`` for a ``(B, C, F, H, W)`` clip.
    """

    VAE_CONFIG = WAN22_VAE_CONFIG
    # no measured black rows yet: the 5B TI2V holder does not use the cached
    # fold, and a consumer that asks gets a raise, not silent zeros
    ENCODED_GRAY = None

    aitk_subfolder = "vae"
    aitk_comfy_repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    # the repack hosts the 48-ch vae under split_files/vae/, not under the
    # 5B model's name_or_path, so the entry pins the download repo
    aitk_comfy_weight_names: ClassVar[dict] = {
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers": {
            "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
            "files": ["split_files/vae/wan2.2_vae.safetensors"],
        },
    }


# ----------------------------------------------------------------------
# comfy repack -> this class's tree (pure rename, diffusers' own converter)
# ----------------------------------------------------------------------


def convert_comfy_wan_state_dict(state_dict: dict) -> dict:
    """Comfy wan-layout VAE state dict -> this class's tree. A state dict
    already in the diffusers layout passes through untouched (no root
    ``conv1``). The 2.1 original tree (flat ``encoder.downsamples.{i}``)
    goes through diffusers' own converter, which matches it key for key;
    the 2.2 TI2V tree (nested ``encoder.downsamples.{i}.downsamples.{j}``)
    is a different structure that the 2.1 converter mis-maps every block
    of, so it is renamed here (see convert_comfy_wan22_state_dict)."""
    if "conv1.weight" not in state_dict:
        return state_dict
    if any(k.startswith("encoder.downsamples.0.downsamples.") for k in state_dict):
        return convert_comfy_wan22_state_dict(dict(state_dict))
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    return convert_wan_vae_to_diffusers(dict(state_dict))


# residual-member leaf renames shared by the 2.2 block/middle groups
_WAN22_RESIDUAL_RENAMES = {
    ".residual.0.gamma": ".norm1.gamma",
    ".residual.2.bias": ".conv1.bias",
    ".residual.2.weight": ".conv1.weight",
    ".residual.3.gamma": ".norm2.gamma",
    ".residual.6.bias": ".conv2.bias",
    ".residual.6.weight": ".conv2.weight",
    ".shortcut.bias": ".conv_shortcut.bias",
    ".shortcut.weight": ".conv_shortcut.weight",
}


def _wan22_remap_residual(tail: str) -> str:
    dotted = "." + tail
    for old, new in _WAN22_RESIDUAL_RENAMES.items():
        if dotted.endswith(old):
            # strip the matched tail (old without its leading dot) and the
            # new leaf (also dot-led); rejoin on the dot the tail lost
            return tail[: len(tail) - len(old) + 1] + new[1:]
    return tail


def convert_comfy_wan22_state_dict(state_dict: dict) -> dict:
    """Original Wan2.2 TI2V 48-ch VAE state dict -> this class's tree.

    The published comfy repack of the 2.2 vae carries the Wan-repo module
    naming: root ``conv1``/``conv2`` projections, per-side ``.conv1`` entry
    convs, ``.head.{0,2}`` tails, ``.middle.{0,1,2}`` (residual, attention,
    residual) and the nested ``downsamples.{i}.downsamples.{j}`` /
    ``upsamples.{i}.upsamples.{j}`` block groups whose last member is the
    strided resample (+ ``time_conv`` where the level changes frames). The
    mapping is one-to-one onto the class tree: group tails become
    ``.downsampler.``/``.upsampler.``, sibling residual groups become
    ``.resnets.`` with the leaf renames above, ``.middle.`` follows
    ``mid_block.resnets.{0,1}`` + ``attentions.0``, heads become
    ``norm_out``/``conv_out``, and the root projections become
    ``quant_conv``/``post_quant_conv``. ``strict=True`` at the call site is
    the completeness gate: any missed leaf dies at load, not silently."""
    import re

    out: dict = {}
    for key, value in state_dict.items():
        k = key
        if k.startswith("conv1."):
            k = "quant_conv." + k[len("conv1."):]
        elif k.startswith("conv2."):
            k = "post_quant_conv." + k[len("conv2."):]
        elif k.startswith("encoder.conv1."):
            k = "encoder.conv_in." + k[len("encoder.conv1."):]
        elif k.startswith("decoder.conv1."):
            k = "decoder.conv_in." + k[len("decoder.conv1."):]
        elif k.startswith("encoder.head.0."):
            k = "encoder.norm_out." + k[len("encoder.head.0."):]
        elif k.startswith("encoder.head.2."):
            k = "encoder.conv_out." + k[len("encoder.head.2."):]
        elif k.startswith("decoder.head.0."):
            k = "decoder.norm_out." + k[len("decoder.head.0."):]
        elif k.startswith("decoder.head.2."):
            k = "decoder.conv_out." + k[len("decoder.head.2."):]
        elif k.startswith("encoder.middle.1."):
            k = k.replace("encoder.middle.1.", "encoder.mid_block.attentions.0.", 1)
        elif k.startswith("decoder.middle.1."):
            k = k.replace("decoder.middle.1.", "decoder.mid_block.attentions.0.", 1)
        elif k.startswith("encoder.middle."):
            m = re.match(r"encoder\.middle\.([02])\.(.*)", k)
            k = (f"encoder.mid_block.resnets.{int(m.group(1)) // 2}."
                 f"{_wan22_remap_residual(m.group(2))}")
        elif k.startswith("decoder.middle."):
            m = re.match(r"decoder\.middle\.([02])\.(.*)", k)
            k = (f"decoder.mid_block.resnets.{int(m.group(1)) // 2}."
                 f"{_wan22_remap_residual(m.group(2))}")
        elif k.startswith("encoder.downsamples."):
            m = re.match(r"encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.(.*)", k)
            if not m:
                raise ValueError(f"unexpected wan2.2 vae key {key!r}")
            i, j, tail = m.group(1), m.group(2), m.group(3)
            if tail.startswith(("resample.", "time_conv")):
                k = f"encoder.down_blocks.{i}.downsampler.{tail}"
            else:
                k = (f"encoder.down_blocks.{i}.resnets.{j}."
                     f"{_wan22_remap_residual(tail)}")
        elif k.startswith("decoder.upsamples."):
            m = re.match(r"decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.(.*)", k)
            if not m:
                raise ValueError(f"unexpected wan2.2 vae key {key!r}")
            i, j, tail = m.group(1), m.group(2), m.group(3)
            if tail.startswith(("resample.", "time_conv")):
                k = f"decoder.up_blocks.{i}.upsampler.{tail}"
            else:
                k = (f"decoder.up_blocks.{i}.resnets.{j}."
                     f"{_wan22_remap_residual(tail)}")
        out[k] = value
    return out


# ----------------------------------------------------------------------
# the wan_2.1_vae vae_id contract
# ----------------------------------------------------------------------


def _load_wan_vae(model):
    """Resolve the comfy single file through the door (the generic
    ``vae_path`` model_kwargs override short-circuits it) and stream it onto
    the vae device at the precision it ships in."""
    path = model._resolve_comfy_file("vae", WanVAE)
    model.print_and_status_update(f"Loading Wan VAE from {path}")
    return WanVAE.load_to_device(path, model.vae_device_torch)


def _load_wan22_vae(model):
    """Same door route and streaming loader as the 2.1 id, for the 48-channel
    Wan2.2 TI2V vae file."""
    path = model._resolve_comfy_file("vae", Wan22VAE)
    model.print_and_status_update(f"Loading Wan2.2 VAE from {path}")
    return Wan22VAE.load_to_device(path, model.vae_device_torch)


register_vae_entry(
    VaeEntry(
        vae_id="wan_2.1_vae",
        components={"vae": WanVAE},
        load=_load_wan_vae,
    )
)

register_vae_entry(
    VaeEntry(
        vae_id="wan_2.2_vae",
        components={"vae": Wan22VAE},
        load=_load_wan22_vae,
    )
)
