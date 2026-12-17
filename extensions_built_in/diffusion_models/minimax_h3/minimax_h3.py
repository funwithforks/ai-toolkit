"""MiniMax-H3 (33B joint video+audio DiT) for ai-toolkit.

Supports t2v (t2va) and first-frame i2v (fl2va) training and sampling, with
joint audio when the dataset provides it. Image datasets train as single
latent frames (keyframe-row geometry) and sampling with num_frames 1 renders
a single image. The architecture lives in ./src/:

  - transformer.py: packed-sequence DiT, weight-compatible with the original
    ``MiniMaxAI/MiniMax-H3`` checkpoint keys
  - vae.py / audio_vae.py: the video VAE (causal CNN encoder + ViT decoder,
    16x/17n+5->5n+2) and the waveform audio VAE (DAC/BigVGAN, 32 kHz, 40 Hz)
  - packing.py: packed-sequence geometry, rotary grids, sigma-shift math
  - text_encoder.py: Qwen3-VL-32B conditioning (unnormalized hidden_states[50],
    "<Picture i>: " + vision block presentation for keyframes)
  - pipeline.py: the released sampler (no CFG — the model is guidance-distilled)

Weights load from the Comfy-Org repack (``Comfy-Org/MiniMax-H3``) by default:
the pruned int8-ConvRot transformer, the nvfp4 AWQ Qwen3-VL text encoder (kept
quantized through the toolkit's Ostris quantization backends — convrot8 and
nvfp4 — with dequantized-matmul fallbacks for GPUs without the fast kernels),
and the fp16/fp32 single-file VAEs. Files are resolved under ``MODELS_PATH``
(checked first, both at the repo-relative location and flat at the root) and
downloaded from the hub into ``MODELS_PATH`` when missing. Individual files
can be overridden via ``model_kwargs``: ``dit_<partition>_path``,
``text_encoder_path``, ``video_vae_path``, ``audio_vae_path``;
``model_kwargs.partition`` picks ``fl2va``, ``fl2va_pruned`` (default),
``ref2va``, or ``ref2va_pruned``.

Conventions bridged to ai-toolkit:
  - the model consumes t = 1 - sigma in [0, 1] (t=1 clean) and predicts the
    data-ward velocity ``clean - noise``; ai-toolkit targets ``noise - clean``
    on a 0..1000 timestep scale, so timesteps are flipped and the prediction
    negated in get_noise_prediction
  - the audio stream runs on its own flow shift (3 vs video's 12): its sigma
    is derived per step from the video sigma via the closed-form remap, in
    training and sampling alike
"""

import os
from functools import partial
from typing import TYPE_CHECKING, List, Optional, Union

import torch
import yaml
from PIL import Image
from safetensors.torch import load_file, save_file

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.dto import DTO
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.models.v2.text_encoders.qwen3_vl import Qwen3VLTextEncoder
from toolkit.models.v2.resolver import (
    candidate_file,
    find_file_recursive,
    resolve_comfy_file,
)
from toolkit.paths import MODELS_PATH
from toolkit.print import print_acc
from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
from toolkit.util.ostris_quant import OstrisLinear
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)

from .src import packing

packing_video_exts = [".mp4", ".avi", ".mov", ".webm", ".mkv", ".wmv", ".m4v", ".flv"]
from .src.audio_vae import MiniMaxH3AudioVAE
from .src.packing import (
    KEYFRAME_NOISE_AUG_T,
    build_packed_sequence,
    pack_audio_latents,
    pad_layouts_to_batch,
    unpack_audio_tokens,
    patchify_video_latents,
    remap_sigma,
    unpatchify_video_tokens,
)
from .src.pipeline import MiniMaxH3Pipeline
from .src.ref_video_cache import (
    load_ref_video_latent,
    load_video_ref_for_te,
    ref_frame_indices,
    static_image_video_ref,
)
from .src.text_encoder import (
    TEXT_ENCODER_LAYER,
    VideoRef,
    encode_minimax_h3_prompt,
    load_video_ref,
    trim_caption_tokens,
)
from .src.transformer import (
    FLASH_REPO,
    MiniMaxH3Transformer,
    MiniMaxH3TransformerParams,
)
from .src.vae import MiniMaxH3VideoVAE

# registers the minimax_h3 vae_id entry (its load imports this module's
# bundle lazily, so importing it here is safe and side-effect-free)
from . import minimax_h3_vae_id  # noqa: F401

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

scheduler_config = {
    "num_train_timesteps": 1000,
    "shift": packing.VIDEO_SIGMA_SHIFT,
    "use_dynamic_shifting": False,
}

# Comfy-Org repack of the released weights, at ComfyUI's repo-relative paths
# under MODELS_PATH (diffusion_models/, text_encoders/, vae/). Files are used
# in place when present and downloaded to exactly these locations only when
# missing.
COMFY_REPO = "Comfy-Org/MiniMax-H3"
COMFY_FILES = {
    "dit_fl2va": "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
    "dit_fl2va_pruned": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "dit_ref2va": "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
    "dit_ref2va_pruned": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "text_encoder": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    # the vae files are resolved through the component classes' own
    # aitk_comfy metadata, owned by the minimax_h3 vae_id entry
    "dit_fasth3": "diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
}
# FastH3 8-Step V2 (FastVideo DMD2 + VSA distill) comfy repack: DiT plus the
# shared text encoder and VAEs at the same repo-relative paths
FASTH3_REPO = "FastVideo/FastVideo-FastH3-Comfy"
# tokenizer/processor/text-encoder config come from the original repo (tiny files)
ORIGINAL_REPO = "MiniMaxAI/MiniMax-H3"


def new_save_image_function(
    self: GenerateImageConfig, image, count=0, max_count=0, **kwargs
):
    # video (+ audio) previews save as mp4
    try:
        from diffusers.utils import encode_video
    except ImportError:
        from diffusers.pipelines.ltx2.export_utils import encode_video
    image["output_path"] = self.get_image_path(count, max_count)
    os.makedirs(os.path.dirname(image["output_path"]), exist_ok=True)
    if image.get("audio", None) is None:
        image.pop("audio", None)
        image.pop("audio_sample_rate", None)
    encode_video(**image)
    flush()


def blank_log_image_function(self, *args, **kwargs):
    # todo handle wandb logging of videos with audio
    return


class MiniMaxH3VaeBundle(torch.nn.Module):
    """Holds both frozen autoencoders behind the single ``self.vae`` handle.
    Either member may be None: staged sampling loads/decodes one vae at a
    time and swaps a single-member bundle in for the duration."""

    def __init__(
        self,
        video_vae: Union[MiniMaxH3VideoVAE, None] = None,
        audio_vae: Union[MiniMaxH3AudioVAE, None] = None,
    ):
        super().__init__()
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        # one trim notice per load, not per batch
        self._warned_frame_trim = False

    @property
    def device(self):
        vae = self.video_vae if self.video_vae is not None else self.audio_vae
        return vae.device

    @property
    def dtype(self):
        vae = self.video_vae if self.video_vae is not None else self.audio_vae
        return vae.dtype

    def enable_gradient_checkpointing(self, enable: bool = True):
        if self.video_vae is not None:
            self.video_vae.enable_gradient_checkpointing(enable)
        if self.audio_vae is not None:
            self.audio_vae.enable_gradient_checkpointing(enable)

    def disable_gradient_checkpointing(self):
        self.enable_gradient_checkpointing(False)

    # -- the vae does the vae work ------------------------------------------------
    # encode/decode for everything this id covers. Device and precision come
    # from the members' own shipped parameters, which is what makes one cached
    # latent valid for every model declaring this id, and what stops a job
    # config from rounding the latents. device/dtype say where the CALLER
    # wants the result; they never change how it is computed. Residency (the
    # cpu->vae-device move, and the staged-sampling borrow) is the holder's.

    @torch.no_grad()
    def encode_images(self, image_list, device=None, dtype=None):
        """Images (C, H, W) or videos (T, C, H, W) in [-1, 1] -> normalized
        video latents (B, 24, t, h, w). Video frame counts are trimmed down
        to the VAE's 17n+5 grid when needed."""
        if self.video_vae is None:
            raise RuntimeError("minimax_h3 vae: image encode needs the video vae")
        items = []
        for image in image_list:
            if image.ndim == 3:
                items.append(image.unsqueeze(1))  # (C, 1, H, W)
            elif image.ndim == 4:
                items.append(image.permute(1, 0, 2, 3))  # (C, T, H, W)
            else:
                raise ValueError(f"Invalid image shape: {image.shape}")

        num_frames = items[0].shape[1]
        if num_frames > 1:
            aligned = packing.align_num_frames_down(num_frames)
            if aligned != num_frames and not self._warned_frame_trim:
                print(
                    f"MiniMax-H3: trimming {num_frames}-frame clips to {aligned} "
                    f"frames (the video VAE needs 17n+5: 5, 22, 39, 56, ...). Set "
                    f"the dataset num_frames accordingly to avoid wasted decode."
                )
                self._warned_frame_trim = True
            items = [it[:, :aligned] for it in items]

        batch = torch.stack(items).to(self.device, dtype=self.video_vae.dtype)
        latents = self.video_vae.encode(batch, sample=True)
        return latents if device is None and dtype is None else latents.to(device, dtype=dtype)

    def decode_latents(self, latents, device=None, dtype=None):
        # differentiable: pixel-space losses backprop through the video VAE
        if self.video_vae is None:
            raise RuntimeError("minimax_h3 vae: decode needs the video vae")
        video = self.video_vae.decode(latents.to(self.video_vae.device, self.video_vae.dtype))
        return video if device is None and dtype is None else video.to(device, dtype=dtype)

    @torch.no_grad()
    def encode_keyframe_latents(self, frames):
        """(B, 3, 1, H, W) in [-1, 1] -> normalized latents (B, 24, 1, h, w):
        posterior sample from a fixed seed (packing.KEYFRAME_ENCODE_SEED,
        independent of the request seed), rounded to fp16 before
        normalization. Returned fp32 -- this is the conditioning reference,
        not a cache entry."""
        if self.video_vae is None:
            raise RuntimeError("minimax_h3 vae: keyframe encode needs the video vae")
        generator = torch.Generator(device="cpu").manual_seed(packing.KEYFRAME_ENCODE_SEED)
        return self.video_vae.encode(
            frames.to(self.video_vae.device, self.video_vae.dtype),
            sample=True,
            generator=generator,
            fp16_round=True,
        ).float()

    def decode_audio_latents(self, latents):
        # differentiable, like decode_latents
        """(B, 32, T) normalized -> waveform (B, 1, T*800) at 32 kHz."""
        if self.audio_vae is None:
            raise RuntimeError("minimax_h3 vae: audio decode needs the audio vae")
        if self.audio_vae.device == torch.device("cpu"):
            self.audio_vae.to(self.device)
        return self.audio_vae.decode(latents.to(self.audio_vae.device, torch.float32))

    def encode_audio_latents(self, waveform):
        """Waveform (C, samples) fp32 at 32 kHz -> the mono vae's latents
        (2C, 32, T): each stereo channel rides as its own batch item."""
        if self.audio_vae is None:
            raise RuntimeError("minimax_h3 vae: audio encode needs the audio vae")
        waveform = waveform.to(self.audio_vae.device, torch.float32)
        return self.audio_vae.encode(waveform.unsqueeze(1))


def _strip_family(base: str, family: str):
    """base relative to a new-module family prefix, or None if unrelated."""
    if base == family:
        return ""
    if base.startswith(family + "."):
        return base[len(family) + 1:]
    return None


class MinimaxH3Model(PhasedLoadMixin, BaseModel):
    arch = "minimax_h3"
    # video flow shift; audio stays on AUDIO_SIGMA_SHIFT, remapped from this
    video_sigma_shift = packing.VIDEO_SIGMA_SHIFT
    # hub repo for missing files when name_or_path isn't an org/repo id
    comfy_repo = COMFY_REPO
    use_old_lokr_format = False
    # vae construction/placement owned by the registry (minimax_h3_vae_id)
    vae_id = "minimax_h3"

    def __init__(
        self,
        device,
        model_config: ModelConfig,
        dtype="bf16",
        custom_pipeline=None,
        noise_scheduler=None,
        **kwargs,
    ):
        super().__init__(
            device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs
        )
        self.is_flow_matching = True
        self.is_transformer = True
        self.target_lora_modules = ["MiniMaxH3Transformer"]
        self.supports_model_paths = True
        # keyframes ride into the Qwen3-VL conditioning as vision blocks, so
        # sampling (and control_path datasets) pass control images to
        # get_prompt_embeds
        self.encode_control_in_text_embeddings = True

        self.processor = None  # Qwen3VLProcessor
        # video-ref presentation context: dataset config while caching training
        # embeds; the sample's frame cap while encoding sample prompts
        self._ref_video_dataset_config = None
        self._sample_ref_max_frames = None
        # latent caches key on the vae_id itself ("minimax_h3")
        # caption token cap (vision blocks are never truncated); the released
        # stack has no limit — set 0 to disable
        self.max_text_length = int(
            self.model_config.model_kwargs.get("max_text_length", 512)
        )

    @classmethod
    def get_train_scheduler(cls):
        return CustomFlowMatchEulerDiscreteScheduler(
            **{**scheduler_config, "shift": cls.video_sigma_shift}
        )

    def get_bucket_divisibility(self):
        # 16x VAE spatial compression * 2x2 transformer patch
        return 32

    def _num_audio_latents(self, num_frames: int) -> int:
        """Target audio latents riding with ``num_frames`` video frames
        (MiniMax-H3-Image has no audio stream: 0)."""
        return packing.audio_latent_num_frames(num_frames)

    def _pdd_weights(self, sigma_v, sigma_v_next=None):
        """Head weights for PDD checkpoints (None otherwise). Training passes a
        single sigma per sample: the one grid interval containing it."""
        return None

    def _prompt_encoder_kwargs(self) -> dict:
        """Extra kwargs for encode_minimax_h3_prompt (picture_label variants)."""
        return {}

    def build_sample_sigmas(self, num_inference_steps: int):
        """Sampling sigma schedule override for models distilled on a fixed
        grid (None-returning models keep the shifted-uniform default)."""
        return None

    def get_frame_count_snapper(self):
        # auto_frame_count: snap dataset clips down to the VAE's 17n+5 grid
        return packing.align_num_frames_down

    def prepare_sample_prompt_context(self, gen_config):
        # sample prompts: video refs are treated at the sample's length, not
        # the dataset's (which only applies while caching training embeds)
        self._ref_video_dataset_config = None
        self._sample_ref_max_frames = max(int(gen_config.num_frames), 5)

    @property
    def video_vae(self) -> MiniMaxH3VideoVAE:
        return self.vae.video_vae

    @property
    def audio_vae(self) -> MiniMaxH3AudioVAE:
        return self.vae.audio_vae

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def select_comfy_candidates(self, component, candidates, model_kwargs):
        """Generic-resolution hook: H3's DiT variants all live in one comfy
        repo. The partition model_kwarg (or a FastH3 arch's dedicated file)
        filters the transformer's candidate list; other components pass
        through unfiltered (None = rank by qtype only)."""
        if component != "transformer":
            return None
        partition = str(model_kwargs.get("partition", self._default_partition())).lower()
        if partition not in self._partition_choices():
            raise ValueError(
                f"model_kwargs.partition must be one of {self._partition_choices()}, "
                f"got {partition!r}"
            )
        if partition == "fasth3":
            needle = "fastvideo_fasth3"
        else:
            needle = f"minimax_h3_{partition}"
        filtered = [c for c in candidates if needle in os.path.basename(candidate_file(c))]
        if not filtered:
            raise ValueError(
                f"No {component} candidate matches partition {partition!r} "
                f"among {candidates}"
            )
        return filtered

    def _default_partition(self) -> str:
        return "fl2va_pruned"

    def _partition_choices(self) -> tuple:
        return ("fl2va", "fl2va_pruned", "ref2va", "ref2va_pruned")

    def _default_partition(self) -> str:
        return "fl2va_pruned"

    def load_training_adapter(self, transformer: MiniMaxH3Transformer):
        """Load an assistant LoRA (e.g. a de-distillation adapter) as a LIVE
        module: active during training, deactivated by the sampler. It is
        deliberately NOT merged into the base weights — the transformer is
        pre-quantized, and a merge would resample every int8 scale.

        Path resolution: a local path is used as-is; otherwise the loras
        folder under MODELS_PATH is searched recursively for the filename;
        otherwise a ``user/repo/file.safetensors`` hub path downloads into
        MODELS_PATH/loras/training_adapters/.
        """
        from toolkit.config_modules import NetworkConfig
        from toolkit.lora_special import LoRASpecialNetwork

        self.print_and_status_update("Loading assistant LoRA")
        lora_path = self.model_config.assistant_lora_path
        if not os.path.exists(lora_path):
            filename = os.path.basename(lora_path)
            found = find_file_recursive(os.path.join(MODELS_PATH, "loras"), filename)
            if found is not None:
                lora_path = found
            else:
                lora_splits = lora_path.split("/")
                if len(lora_splits) != 3:
                    raise ValueError(
                        f"Assistant LoRA path {lora_path} is not a local path, a "
                        f"file under {os.path.join(MODELS_PATH, 'loras')}, or a "
                        "'user/repo/file.safetensors' hub path."
                    )
                import huggingface_hub

                target_dir = os.path.join(MODELS_PATH, "loras", "training_adapters")
                os.makedirs(target_dir, exist_ok=True)
                try:
                    lora_path = huggingface_hub.hf_hub_download(
                        repo_id="/".join(lora_splits[:2]),
                        filename=lora_splits[2],
                        local_dir=target_dir,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Failed to download assistant LoRA from {lora_path}: {e}"
                    )
            self.model_config.assistant_lora_path = lora_path

        # load the adapter; it stays a live module (never merged) and the
        # sampler toggles it off for previews
        lora_state_dict = load_file(lora_path)
        dim_key = next(
            k
            for k in lora_state_dict
            if k.endswith("lora_A.weight") or k.endswith("lora_down.weight")
        )
        dim = int(lora_state_dict[dim_key].shape[0])
        print(f"Assistant LoRA: {lora_path} (rank {dim})")
        lora_state_dict = self.convert_lora_weights_before_load(lora_state_dict)

        network_config = NetworkConfig(
            **{
                "type": "lora",
                "linear": dim,
                "linear_alpha": dim,
                "transformer_only": True,
            }
        )
        LoRASpecialNetwork.LORA_PREFIX_UNET = "lora_transformer"
        network = LoRASpecialNetwork(
            text_encoder=None,
            unet=transformer,
            lora_dim=network_config.linear,
            multiplier=1.0,
            alpha=network_config.linear_alpha,
            train_unet=True,
            train_text_encoder=False,
            network_config=network_config,
            network_type=network_config.type,
            transformer_only=network_config.transformer_only,
            is_transformer=True,
            target_lin_modules=self.target_lora_modules,
            is_assistant_adapter=True,
            is_ara=True,
        )
        network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
        network.force_to(self.device_torch, dtype=self.torch_dtype)
        network._update_torch_multiplier()
        network.load_weights(lora_state_dict)

        # frozen: the adapter shapes the training distribution but is never
        # itself trained, so its params must not collect gradients
        network.is_merged_in = False
        for param in network.parameters():
            param.requires_grad_(False)
        network.eval()

        self.assistant_lora: LoRASpecialNetwork = network

        # live during training; the sampler's non-inverted assistant path
        # (BaseModel.generate_images) deactivates it for previews and turns
        # it back on afterwards
        self.assistant_lora.multiplier = 1.0
        self.assistant_lora.is_active = True
        self.invert_assistant_lora = False

    # ------------------------------------------------------------------
    # pi-H3 turbo adapter: sample-round inference lora + DWD overlay
    # ------------------------------------------------------------------
    # comfy-format few-step distill adapter (Lakonik/pi-H3). The lora
    # deltas ride the generic hook mode; the file additionally carries a
    # DWD pixel head (new modules) and full-weight replacements for a
    # subset of the transformer's linears. Everything is installed at
    # sample-round start and fully released at its end; the trained
    # model's own weights are never modified.
    inference_lora_spec = (
        "Lakonik/pi-H3/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"
    )
    # from the adapter's shipped config (SolH3DWDHead geometry)
    DWD_GEOMETRY = {
        "num_layers": 8,
        "pixel_patch_size": (4, 32, 32),
        "first_frame_pixel_patch_size": (1, 32, 32),
        "first_frame_period": 5,
    }
    _dwd_overlay = None
    _dwd_capture = None
    _dwd_capture_armed = False
    _dwd_affine = None

    def setup_inference_lora(self):
        partition = str(
            self.model_config.model_kwargs.get("partition", self._default_partition())
        ).lower()
        if partition != "fl2va_pruned":
            raise ValueError(
                "the pi-H3 turbo adapter targets the pruned fl2va checkpoint; "
                f"model_kwargs.partition is {partition!r}"
            )
        if not self.staged_sampling:
            raise ValueError(
                "the pi-H3 turbo adapter decodes at the staged decode phase; "
                "staged_sampling must stay enabled for this job"
            )
        super().setup_inference_lora()
        self._load_dwd_overlay(self.inference_lora.local_path)

    def teardown_inference_lora(self):
        try:
            self._unload_dwd_overlay()
        finally:
            super().teardown_inference_lora()

    def _load_dwd_overlay(self, lora_path: str):
        """Install the DWD head and the adapter's full weights onto the
        resident transformer for one sampling round.

        Quantized (convrot int8) targets swap their backend buffer storage
        with the adapter's own int8 triplets: same module objects, same
        sampling GEMM path the fork already runs, nothing fp-staged. Plain
        targets take a parameter swap: the old nn.Parameter objects are held
        aside and reinstated at teardown, so the trained model's own storage
        is never modified (a sampling merge_in that lands on the swapped-in
        parameters is discarded with them)."""
        import time

        from safetensors import safe_open

        from .src.dwd import DWDHead, DWDNormOut, PixelAffine

        t_install = time.perf_counter()
        transformer = unwrap_model(self.model)
        if getattr(transformer, "dwd_pixel_refiner", None) is not None:
            raise ValueError("DWD overlay already installed")
        dtype = self.torch_dtype
        device = self.device_torch

        from toolkit.inference_lora import InferenceLoRA

        groups: dict = {}
        with safe_open(lora_path, framework="pt") as f:
            for key in f.keys():
                if InferenceLoRA._split(key)[1] is not None:
                    continue  # adapter lora entries own these
                base, _, part = key.rpartition(".")
                groups.setdefault(base, {})[part] = f.get_tensor(key)

        def full_weight(base: str, parts: dict) -> torch.Tensor:
            """An adapter full weight for a non-quantized target. Quantized
            targets never come through here: they swap int8 buffer storage."""
            if "comfy_quant" in parts:
                raise ValueError(
                    f"DWD overlay: {base!r} ships an int8 triplet but the "
                    "model's module is not quantized"
                )
            return parts["weight"].to(torch.float32)

        hooks: list = []
        param_swaps: list = []
        buf_swaps: list = []
        head_state: dict = {}
        norm_state: dict = {}

        def _park(tensor):
            # a displaced trained weight: keep the host copy and let the
            # device storage go, so the round does not double-hold every
            # swap target; teardown reinstates the original device/dtype
            return (
                tensor.detach().to("cpu", copy=True),
                tensor.device,
                tensor.dtype,
                tensor.requires_grad,
            )

        for base, parts in sorted(groups.items()):
            rel = _strip_family(base, "dwd_pixel_refiner")
            if rel is not None:
                for part, tensor in parts.items():
                    head_state[f"{rel}.{part}" if rel else part] = tensor
                continue
            rel = _strip_family(base, "dwd_norm_out")
            if rel is not None:
                for part, tensor in parts.items():
                    norm_state[f"{rel}.{part}" if rel else part] = tensor
                continue
            parent_path, _, attr = base.rpartition(".")
            parent = transformer.get_submodule(parent_path)
            target = getattr(parent, attr)
            if target is None:
                raise ValueError(
                    f"DWD overlay: model has no {base!r} to replace "
                    "(this checkpoint variant lacks that module)"
                )
            if getattr(target, "is_ostris_quantized", False):
                # the adapter ships these modules as the same convrot int8
                # storage the base checkpoint uses: swap the backend buffers
                # so the module keeps its identity (the trained network's
                # binding and the CUTLASS/chunked sampling GEMM arm are
                # untouched) and no fp weight staging rides the card
                import json

                if not {"weight", "weight_scale", "comfy_quant"} <= set(parts):
                    raise ValueError(
                        f"DWD overlay: quantized target {base!r} has no int8 "
                        "triplet in the adapter"
                    )
                conf = json.loads(bytes(parts["comfy_quant"].flatten().tolist()))
                if conf.get("format") != "int8_tensorwise" or not conf.get("convrot"):
                    raise ValueError(
                        f"DWD overlay: unsupported quantized weight {base!r}: {conf}"
                    )
                if int(conf.get("convrot_groupsize", 256)) != getattr(
                    target, "cr8_rot_size", None
                ):
                    raise ValueError(
                        f"DWD overlay: {base!r} convrot groupsize "
                        f"{conf.get('convrot_groupsize')} != the model's "
                        f"{getattr(target, 'cr8_rot_size', None)}"
                    )
                qbuf = target._buffers.get("cr8_qdata")
                sbuf = target._buffers.get("cr8_scales")
                w = parts["weight"]
                sc = parts["weight_scale"].detach().float().reshape(-1)
                if (
                    qbuf is None or sbuf is None
                    or tuple(qbuf.shape) != tuple(w.shape) or w.dtype != torch.int8
                    or sbuf.numel() != sc.numel() * 4  # stored as a uint8 view of fp32
                ):
                    raise ValueError(
                        f"DWD overlay: {base!r} adapter int8 storage does not "
                        f"match the model's convrot buffers "
                        f"(model qdata {tuple(qbuf.shape) if qbuf is not None else None}"
                        f"/scales {sbuf.numel() if sbuf is not None else None} "
                        f"vs adapter {tuple(w.shape)}/{sc.numel() * 4})"
                    )
                buf_swaps.append((target, "cr8_qdata", _park(qbuf)))
                buf_swaps.append((target, "cr8_scales", _park(sbuf)))
                target._buffers["cr8_qdata"] = w.contiguous().to(device)
                target._buffers["cr8_scales"] = (
                    sc.contiguous().view(torch.uint8).to(device)
                )
                if "bias" in parts and getattr(target, "bias", None) is not None:
                    old = target.bias
                    param_swaps.append((target, "bias", _park(old)))
                    target._parameters["bias"] = torch.nn.Parameter(
                        parts["bias"].to(device=device, dtype=old.dtype),
                        requires_grad=False,
                    )
            else:
                new_w = full_weight(base, parts)
                if new_w.shape != tuple(target.weight.shape):
                    raise ValueError(
                        f"DWD overlay: replacement weight {base} shape "
                        f"{tuple(new_w.shape)} does not match the model's "
                        f"{tuple(target.weight.shape)}"
                    )
                swaps = [("weight", new_w.to(dtype))]
                if "bias" in parts and getattr(target, "bias", None) is not None:
                    swaps.append(("bias", parts["bias"]))
                for pname, tensor in swaps:
                    old = getattr(target, pname)
                    param_swaps.append((target, pname, _park(old)))
                    setattr(
                        target, pname,
                        torch.nn.Parameter(
                            tensor.to(device=old.device, dtype=old.dtype),
                            requires_grad=False,
                        ),
                    )

        if not hasattr(transformer, "params"):
            raise ValueError("DWD overlay: transformer exposes no params")
        p = transformer.params
        norm_out = DWDNormOut(p.hidden_size, norm_state["linear.weight"].shape[1],
                              p.final_norm_eps)
        norm_out.linear.weight = torch.nn.Parameter(
            norm_state["linear.weight"].to(dtype=dtype, device=device), requires_grad=False
        )
        norm_out.linear.bias = torch.nn.Parameter(
            norm_state["linear.bias"].to(dtype=dtype, device=device), requires_grad=False
        )
        norm_out = norm_out.to(device=device)
        norm_out.eval()

        def cap_final(module, args):
            if not self._dwd_capture_armed:
                return
            cap = self._dwd_capture or {}
            cap["final"] = tuple(
                a.detach() if torch.is_tensor(a) else a
                for a in args[:3]
            )
            self._dwd_capture = cap

        def cap_layout(module, args, kwargs):
            if not self._dwd_capture_armed:
                return
            cap = self._dwd_capture or {}
            vi = kwargs.get("video_indices")
            if vi is not None:
                cap["video_indices"] = vi
            self._dwd_capture = cap

        self._dwd_capture = {}
        self._dwd_capture_armed = False
        hooks.append(transformer.final_layer.register_forward_pre_hook(cap_final))
        hooks.append(
            transformer.register_forward_pre_hook(cap_layout, with_kwargs=True)
        )
        setattr(transformer, "dwd_norm_out", norm_out)

        mk = self.model_config.model_kwargs
        self._dwd_affine = PixelAffine(
            mean=tuple(mk.get("dwd_pixel_mean", PixelAffine.DEFAULT_MEAN)),
            std=tuple(mk.get("dwd_pixel_std", PixelAffine.DEFAULT_STD)),
        )
        self._dwd_overlay = {
            "transformer": transformer,
            "hooks": hooks,
            "param_swaps": param_swaps,
            "buf_swaps": buf_swaps,
            "head_state": head_state,
            "head": None,
        }
        # the swaps and dequantizations above left reserved-but-unallocated
        # blocks; reclaim the pool before the denoise loop asks for it
        flush()
        print_acc(
            f"DWD overlay: {len(param_swaps)} parameter swaps, "
            f"{len(buf_swaps)} int8 buffer swaps, "
            f"{self.DWD_GEOMETRY['num_layers']}-layer pixel head staged "
            f"(loads at the decode phase); "
            f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
            f"install {time.perf_counter() - t_install:.1f}s"
        )

    def _dwd_head_load(self):
        """Instantiate the pixel head onto the gpu for one decode phase.
        The denoise loop never touches it: parking ~1.6 GB of idle weights
        through the loop is what pushed the round out of memory."""
        overlay = self._dwd_overlay
        if overlay is None or overlay["head"] is not None:
            raise ValueError("DWD head load outside an overlay round")
        import time

        from toolkit.models.v2._mixin import OstrisModelMixin
        from toolkit.util.comfy_quant_import import import_comfy_quantized_layers

        from .src.dwd import DWDHead

        t_head = time.perf_counter()
        transformer = overlay["transformer"]
        # the denoise loop is over: the hook-mode lora is dead until the
        # round ends (the transformer will not run again this round), and
        # detach drops the hooks together with the device copies their
        # closures staged -- the weights live on the entries, not there
        if self.inference_lora is not None:
            self.inference_lora.detach()
            self.inference_lora.entries = []
            self.inference_lora.unmatched = []
        head = DWDHead(
            in_channels=transformer.params.hidden_size,
            norm_fp32=bool(
                self.model_config.model_kwargs.get("sample_dwd_norm_fp32", True)
            ),
            **self.DWD_GEOMETRY,
        )
        remaining, _num = import_comfy_quantized_layers(
            head, overlay["head_state"], orig_dtype=self.torch_dtype
        )
        # the importer attaches quantized weights/biases directly; this is the
        # sanctioned leftover load that knows those keys are done, not missing
        OstrisModelMixin._load_state_dict_with_quantized(head, remaining)
        head = head.to(device=self.device_torch, dtype=self.torch_dtype)
        head.requires_grad_(False)
        head.eval()
        overlay["head"] = head
        overlay.pop("head_state", None)
        print_acc(
            f"DWD pixel head loaded: "
            f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
            f"load {time.perf_counter() - t_head:.1f}s"
        )
        return head

    def _dwd_head_free(self):
        overlay = getattr(self, "_dwd_overlay", None)
        if overlay is None or overlay["head"] is None:
            return
        del overlay["head"]
        overlay["head"] = None
        flush()

    def _unload_dwd_overlay(self):
        overlay = getattr(self, "_dwd_overlay", None)
        if overlay is None:
            return
        transformer = overlay["transformer"]
        for handle in overlay["hooks"]:
            handle.remove()
        for module, pname, parked in overlay["param_swaps"]:
            tensor, device, dtype, requires_grad = parked
            setattr(
                module,
                pname,
                torch.nn.Parameter(
                    tensor.to(device=device, dtype=dtype),
                    requires_grad=requires_grad,
                ),
            )
        for module, bname, parked in overlay["buf_swaps"]:
            tensor, device, dtype, _ = parked
            module._buffers[bname] = tensor.to(device=device, dtype=dtype)
        self._dwd_head_free()
        for attr in ("dwd_pixel_refiner", "dwd_norm_out"):
            if hasattr(transformer, attr):
                delattr(transformer, attr)
        self._dwd_overlay = None
        self._dwd_capture = None
        self._dwd_capture_armed = False
        self._dwd_affine = None
        flush()
        print_acc("DWD overlay released")

    @torch.no_grad()
    def _dwd_decode_payload(self, payload):
        """Pixel frames from the DWD head, in the same host-parked form the
        video VAE stage returns (uint8 (T, H, W, C), or PIL for images)."""
        from PIL import Image

        head = (self._dwd_overlay or {}).get("head")
        if head is None or self._dwd_affine is None:
            raise ValueError("DWD features in payload but no DWD head loaded")
        self.print_and_status_update("Decoding DWD pixel frames")
        import time

        t_dec = time.perf_counter()
        features = payload.pop("dwd_features").to(self.device_torch)
        grid = payload["dwd_grid"]
        if features.shape[0] != grid[0] * grid[1] * grid[2]:
            raise ValueError(
                f"DWD feature rows {tuple(features.shape)} do not fill grid {grid}"
            )
        pixels = head(features[None], grid)
        del features
        video = self._dwd_affine.decode_uint8_frames(pixels)
        del pixels
        print_acc(
            f"DWD head decode: grid {tuple(grid)}, {video.shape[0]} frames, "
            f"{time.perf_counter() - t_dec:.1f}s"
        )
        if not payload["is_video"]:
            return Image.fromarray(video[0].numpy())
        return video

    def _load_transformer(self) -> MiniMaxH3Transformer:
        # the transformer variant is picked by the partition filter inside
        # the generic candidates resolution (select_comfy_candidates)
        dit_path = self._resolve_comfy_file("transformer", MiniMaxH3Transformer)
        self.print_and_status_update(f"Loading transformer from {dit_path}")
        # the mixin single-file path: config sniffed from the checkpoint
        # (adaln_t_table), pre-quantized ConvRot linears attached, everything
        # else at its stored precision (the bf16/fp16/fp32 mix is deliberate).
        # As-shipped mode streams the file straight onto the gpu; low_vram
        # keeps the legacy cpu parking for the phased placement.
        if self.model_config.model_kwargs.get("frost_sdpa", False):
            from .src.transformer import set_frost_sdpa

            set_frost_sdpa(True)
            print(
                "  - FROST sm120 SDPA enabled via model_kwargs frost_sdpa "
                "(suited to uniform-shape datasets; default is torch SDPA)"
            )
        if self.model_config.model_kwargs.get("sol3_attn", False):
            from .src.transformer import set_sol3_attn

            sol3_precision = str(
                self.model_config.model_kwargs.get("sol3_sample_precision", "fp8")
            ).lower()
            set_sol3_attn(True, sol3_precision)
            print(
                "  - Sol3 sparse attention enabled via model_kwargs "
                "sol3_attn (training steps run the walk autograd "
                "Function; no-grad runs use the forward-only kernel "
                f"entry; sampling precision {sol3_precision}; covariance "
                "correction off per live measurement, SOL3_COV_GAMMA to A/B)"
            )
        transformer = MiniMaxH3Transformer.load_model(
            dit_path,
            dtype=self.torch_dtype,
            aitk_device=None if self.model_config.low_vram else self.device_torch,
        )
        # Same switch as krea2 (krea2.py:249). Default ON: paired 300-step
        # runs measured 1.120 vs 1.027 it/s (+9.1%), and the produced adapter
        # passed review (in character, voice clearer than the eager-backward
        # control). An
        # earlier -8% reading came from a contaminated early-session control
        # and is void. model_kwargs int8_bwd=false restores the eager
        # backward for isolation runs.
        if self.model_config.model_kwargs.get("int8_bwd", True):
            n = 0
            for m in transformer.modules():
                if getattr(m, "cr8_qdata", None) is not None:
                    m.cr8_bwd_mode = "int8"
                    n += 1
            if n:
                self.print_and_status_update(
                    f"  - int8 STE input-gradient backward enabled on {n} "
                    f"quantized linears (upstream grads quantized to int8; "
                    f"set model_kwargs int8_bwd=false for the eager backward)"
                )
        # tensor-core lora-fold epilogue (rank term as tl.dot): measured
        # ~1.5 TB/s vs ~1.15 for the elementwise form at the live shapes,
        # differing by <=1 bf16 ulp in the lora term. H3 ships it on; other
        # models keep the elementwise path (class default off).
        if self.model_config.model_kwargs.get("int8_epi_dot", True):
            n = 0
            for m in transformer.modules():
                if getattr(m, "cr8_qdata", None) is not None:
                    m.cr8_epi_dot = True
                    n += 1
            if n:
                self.print_and_status_update(
                    f"  - int8 lora-fold epilogue using the tl.dot kernel on "
                    f"{n} quantized linears (set model_kwargs "
                    f"int8_epi_dot=false for the elementwise kernel)"
                )
        # fused CUTLASS int8 GEMM (comfy_kitchen) as the forward engine:
        # GEMM+dequant+bias in one kernel; the lora fold then runs as a
        # rank-32 addmm. Opt-in here; the toolkit path stays on
        # _int_mm + triton for every other model.
        # DEFAULT OFF: the win is forward-only. Their tile is NT-only
        # (comfy-kitchen cutlass_gemm_int8.cu; cublas_gemm_int8.cu:121 hardcodes
        # OP_T/OP_N), so the backward orientations need cached K-major operand
        # copies — served by model_kwargs int8_cutlass_bwd below, not by this
        # switch. Opt in with model_kwargs int8_cutlass_gemm=true for
        # experiments.
        if self.model_config.model_kwargs.get("int8_cutlass_gemm", False):
            from toolkit.util.convrot_quant import _get_cutlass_int8

            if _get_cutlass_int8() is not None:
                n = 0
                for m in transformer.modules():
                    if getattr(m, "cr8_qdata", None) is not None:
                        m.cr8_cutlass_gemm = True
                        n += 1
                if n:
                    self.print_and_status_update(
                        f"  - int8 forward GEMM via fused CUTLASS "
                        f"(comfy_kitchen) on {n} quantized linears "
                        f"(set model_kwargs int8_cutlass_gemm=false for "
                        f"torch._int_mm)"
                    )
            else:
                from toolkit.util.convrot_quant import _cutlass_state

                self.print_and_status_update(
                    f"  - int8 CUTLASS forward requested but unavailable "
                    f"({_cutlass_state.get('why', 'unknown')}); using "
                    f"torch._int_mm"
                )
        # backward CUTLASS arm (model_kwargs int8_cutlass_bwd): dX via the
        # fused CUTLASS NT kernel, fed by a per-step tiled triton transpose
        # of the frozen weight into the K-major operand (0.22 ms at the
        # 154 MB class; bitwise-equal to the _int_mm int8 backward under
        # live scales). Measured through the op: fc2-class dX gains ~2.0
        # ms/layer at production m (15k rows) and washes at m~1408, so a
        # run at that m will not show it. An earlier RESIDENT-copy design
        # pinned 154 MB/layer (~15.4 GB over 100 layers), OOM-skipped every
        # 32 GB step measurement, and was dropped for the transpose.
        # Modes: fc2 (default; in_features >= out_features layers, the only
        # group that gains — ~2.0 ms/layer at production m, 15k rows, washes
        # at m~1408) | off (escape hatch; torch._int_mm everywhere) | full
        # (also tags the fc1-class ones, whose dX loses at every m on this
        # kernel — an experiment switch, not a suggestion). Requires int8_bwd
        # (the arm lives in that branch). When comfy_kitchen is unavailable
        # this prints and stays on torch._int_mm.
        cb_mode = str(
            self.model_config.model_kwargs.get("int8_cutlass_bwd", "fc2")
        ).lower()
        if cb_mode not in ("off", "", "fc2", "full"):
            self.print_and_status_update(
                f"  - unknown int8_cutlass_bwd mode '{cb_mode}' "
                f"(expected off|fc2|full); feature OFF"
            )
            cb_mode = "off"
        if cb_mode in ("fc2", "full"):
            from toolkit.util.convrot_quant import _get_cutlass_int8

            if _get_cutlass_int8() is None:
                from toolkit.util.convrot_quant import _cutlass_state

                self.print_and_status_update(
                    f"  - int8_cutlass_bwd requested but comfy_kitchen is "
                    f"unavailable ({_cutlass_state.get('why', 'unknown')}); "
                    f"backward stays on torch._int_mm"
                )
            else:
                n = 0
                n_no_bwd = 0
                n_skipped_class = 0
                n_skipped_align = 0
                n_skipped_small = 0
                for m in transformer.modules():
                    if getattr(m, "cr8_qdata", None) is None:
                        continue
                    if getattr(m, "cr8_bwd_mode", None) != "int8":
                        n_no_bwd += 1
                        continue
                    in_f, out_f = m.in_features, m.out_features
                    if in_f * out_f < 33_554_432:
                        # the STE backward's measured amortization gate
                        n_skipped_small += 1
                        continue
                    if cb_mode == "fc2" and in_f < out_f:
                        n_skipped_class += 1
                        continue
                    if in_f % 16 or out_f % 16:
                        n_skipped_align += 1
                        continue
                    m.cr8_cutlass_bwd = cb_mode
                    n += 1
                self.print_and_status_update(
                    f"  - int8 backward CUTLASS arm (mode {cb_mode}) on {n} "
                    f"quantized linears (dX via NT + per-step tiled "
                    f"transpose, nothing resident)"
                )
                if n_skipped_class:
                    self.print_and_status_update(
                        f"    (fc1-class held on _int_mm by mode fc2: "
                        f"{n_skipped_class} layers — full mode tags them "
                        f"too but their dX measured slower on the NT tile "
                        f"at live m)"
                    )
                if n_skipped_align:
                    self.print_and_status_update(
                        f"    (skipped, operand dims not %16: "
                        f"{n_skipped_align})"
                    )
                if n_no_bwd:
                    self.print_and_status_update(
                        f"    (skipped, int8_bwd not active on them: {n_no_bwd})"
                    )
                if n == 0:
                    self.print_and_status_update(
                        "  - WARNING: int8_cutlass_bwd requested but no layer "
                        "qualified — the feature is inert this run."
                    )
        sampling_kwargs = self.model_config.model_kwargs
        sample_fused_rq = sampling_kwargs.get("sample_fused_rq", None)
        if sample_fused_rq is not None:
            sample_fused_rq = bool(sample_fused_rq)
            n = 0
            for m in transformer.modules():
                if getattr(m, "cr8_qdata", None) is not None:
                    m.cr8_sample_fused_rq = sample_fused_rq
                    n += 1
            if sample_fused_rq and n:
                self.print_and_status_update(
                    f"  - sampling fused rotate+quantize enabled on {n} "
                    f"quantized linears (training path unchanged)"
                )
        sample_lora_fold = bool(sampling_kwargs.get("sample_lora_fold", False))
        if sample_lora_fold:
            n = 0
            for m in transformer.modules():
                if getattr(m, "cr8_qdata", None) is not None:
                    m.cr8_sample_lora_fold = True
                    n += 1
            if n:
                self.print_and_status_update(
                    f"  - sampling LoRA epilogue fold: {n} quantized linears "
                    f"eligible for adapter entries"
                )
        sample_norm_mod = bool(sampling_kwargs.get("sample_fused_norm_mod", False))
        sample_qk_rope = bool(sampling_kwargs.get("sample_fused_qk_rope", False))
        if sample_norm_mod or sample_qk_rope:
            for block in transformer.blocks:
                block.sample_fused_norm_mod = sample_norm_mod
                block.attn.sample_fused_qk_rope = sample_qk_rope
            enabled = [
                name
                for name, flag in (
                    ("norm+modulation", sample_norm_mod),
                    ("QK norm+RoPE", sample_qk_rope),
                )
                if flag
            ]
            self.print_and_status_update(
                f"  - H3 sampling fused kernels enabled: {', '.join(enabled)} "
                f"(training path unchanged)"
            )
        return transformer

    def _load_text_encoder(self):
        from accelerate import init_empty_weights
        from transformers import (
            AutoConfig,
            AutoProcessor,
            AutoTokenizer,
            Qwen3VLForConditionalGeneration,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            ORIGINAL_REPO, subfolder="FL2VA/tokenizer"
        )
        processor = AutoProcessor.from_pretrained(
            ORIGINAL_REPO, subfolder="FL2VA/processor"
        )

        te_path = self.model_config.te_name_or_path
        if te_path is not None and os.path.isdir(te_path):
            # transformers-format folder (e.g. the original repo's text_encoder)
            self.print_and_status_update(
                f"Loading Qwen3-VL text encoder from {te_path}"
            )
            config = AutoConfig.from_pretrained(te_path)
            config.text_config.num_hidden_layers = TEXT_ENCODER_LAYER
            text_encoder = Qwen3VLTextEncoder.from_pretrained(
                te_path, config=config, torch_dtype=self.te_torch_dtype
            )
        else:
            if te_path is not None:
                te_file = te_path
            else:
                te_file = self._resolve_comfy_file("text_encoder", Qwen3VLTextEncoder)
            self.print_and_status_update(
                f"Loading Qwen3-VL text encoder from {te_file}"
            )
            # single-file ComfyUI checkpoint: 50 decoder layers, no final norm,
            # no lm_head; LM linears nvfp4 (AWQ), embeddings int8, vision bf16
            config = AutoConfig.from_pretrained(
                ORIGINAL_REPO, subfolder="FL2VA/text_encoder"
            )
            # only hidden_states[50] is consumed: truncate the decoder stack to
            # 50 layers; the final norm is neutralized below so
            # hidden_states[-1] stays the unnormalized layer-49 output
            config.text_config.num_hidden_layers = TEXT_ENCODER_LAYER
            config.tie_word_embeddings = False
            with init_empty_weights():
                text_encoder = Qwen3VLTextEncoder(config)
            text_encoder.lm_head = None

            def key_map(prefix: str) -> str:
                if prefix.startswith("model."):
                    return "model.language_model." + prefix[len("model.") :]
                if prefix.startswith("visual."):
                    return "model." + prefix
                return prefix

            if not self.model_config.quantize_te:
                # as-shipped mode: stream the file straight onto the gpu
                # through the weight source (no whole-file cpu copy; the 32B
                # file is larger than this machine's usable ram), then attach
                # quantized modules per layer from small marker groups.
                from toolkit.util.weight_source import WeightSource

                num_quantized = 0
                unexpected_keys: list = []
                te_dev = torch.device(self.te_device_torch)
                if te_dev.type == "cuda" and te_dev.index is None:
                    te_dev = torch.device("cuda", torch.cuda.current_device())
                state = WeightSource.open(te_file).materialize(te_dev)
                all_keys = list(state.keys())
                marker_prefixes = [
                    k[: -len(".comfy_quant")]
                    for k in all_keys
                    if k.endswith(".comfy_quant")
                ]
                leftover = {}
                for prefix in marker_prefixes:
                    group = {
                        k: state.pop(k)
                        for k in all_keys
                        if k == f"{prefix}.comfy_quant"
                        or k.startswith(f"{prefix}.")
                    }
                    rest, n = import_comfy_quantized_layers(
                        text_encoder,
                        group,
                        orig_dtype=self.te_torch_dtype,
                        key_map=key_map,
                    )
                    num_quantized += n
                    leftover.update(rest)
                for name, tensor in leftover.items():
                    res = text_encoder.load_state_dict(
                        {key_map(name): tensor}, assign=True, strict=False
                    )
                    unexpected_keys += list(res.unexpected_keys)
                for k in all_keys:
                    if k not in state:
                        continue
                    tensor = state.pop(k)
                    res = text_encoder.load_state_dict(
                        {key_map(k): tensor}, assign=True, strict=False
                    )
                    unexpected_keys += list(res.unexpected_keys)
                del state
                self.print_and_status_update(
                    f" - attached {num_quantized} pre-quantized nvfp4/int8 layers"
                )
                # anything still on meta was neither shipped quantized nor in
                # the file: the same mismatch check the batched path runs
                quantized_keys = set()
                for name, m in text_encoder.named_modules():
                    if isinstance(m, OstrisLinear):
                        quantized_keys.add(f"{name}.weight")
                allowed_missing_prefixes = (
                    "lm_head",
                    "model.language_model.norm",
                    "model.language_model.embed_tokens",
                )
                still_meta = [
                    name
                    for name, p in text_encoder.named_parameters()
                    if p.device.type == "meta"
                ] + [
                    name
                    for name, b in text_encoder.named_buffers()
                    if b is not None and b.device.type == "meta"
                ]
                bad_missing = [
                    k
                    for k in still_meta
                    if k not in quantized_keys
                    and not k.startswith(allowed_missing_prefixes)
                ]
                if bad_missing or unexpected_keys:
                    raise ValueError(
                        f"MiniMax-H3 text encoder load mismatch: missing {bad_missing[:8]}, "
                        f"unexpected {unexpected_keys[:8]}"
                    )
                del still_meta, bad_missing
            else:
                # requantization was requested: the requantizer needs the whole
                # state dict, so keep the batched cpu load
                state_dict = load_file(te_file)
                state_dict, num_quantized = import_comfy_quantized_layers(
                    text_encoder,
                    state_dict,
                    orig_dtype=self.te_torch_dtype,
                    key_map=key_map,
                )
                self.print_and_status_update(
                    f" - attached {num_quantized} pre-quantized nvfp4/int8 layers"
                )
                state_dict = {
                    key_map(k[: k.rfind(".")]) + k[k.rfind(".") :]: v
                    for k, v in state_dict.items()
                }
                result = text_encoder.load_state_dict(state_dict, assign=True, strict=False)
                quantized_keys = set()
                for name, m in text_encoder.named_modules():
                    if isinstance(m, OstrisLinear):
                        quantized_keys.add(f"{name}.weight")
                allowed_missing_prefixes = (
                    "lm_head",
                    "model.language_model.norm",
                    "model.language_model.embed_tokens",
                )
                bad_missing = [
                    k
                    for k in result.missing_keys
                    if k not in quantized_keys
                    and not k.startswith(allowed_missing_prefixes)
                ]
                if bad_missing or result.unexpected_keys:
                    raise ValueError(
                        f"MiniMax-H3 text encoder load mismatch: missing {bad_missing[:8]}, "
                        f"unexpected {result.unexpected_keys[:8]}"
                    )
                del state_dict
        text_encoder.model.language_model.norm = torch.nn.Identity()
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        flush()
        return tokenizer, text_encoder, {'processor': processor}

    display_name = "MiniMax-H3"

    # sampling decodes through the vae only after every prompt in the round
    # has denoised (see BaseModel.generate_images / decode_sample_payload):
    # the video + audio vae bundle does not sit in vram during the denoise
    staged_sampling = True

    def _transformer_pre_post_load(self, transformer):
        # load assistant lora if specified (merged into the quantized weights)
        if self.model_config.assistant_lora_path is not None:
            self.load_training_adapter(transformer)

    def _text_encoder_pre_post_load(self, text_encoder):
        if any(isinstance(m, OstrisLinear) for m in text_encoder.modules()):
            # already nvfp4/int8 quantized; aitk_post_load skips quantize_te
            text_encoder.aitk_is_quantized = True

    # load_vae: PhasedLoadMixin dispatches through the registered
    # minimax_h3 vae_id entry (minimax_h3_vae_id.py) -- the bundle is
    # assembled and placed there, shipped dtypes kept.

    def _build_pipeline(self):
        return MiniMaxH3Pipeline(self)

    # ------------------------------------------------------------------
    # Text conditioning
    # ------------------------------------------------------------------
    def _present_image_control(self, image: Image.Image):
        """Hook: how a control IMAGE enters the Qwen3-VL presentation. The
        default is a plain ``<Picture i>`` image; ref2va can turn it into a
        static video reference (``image_refs_as_video``)."""
        return image

    def get_prompt_embeds(self, prompt, control_images=None) -> AdvancedPromptEmbeds:
        if isinstance(prompt, str):
            prompt = [prompt]
        if self.text_encoder.device == torch.device("cpu"):
            self.text_encoder.to(self.device_torch)

        # control tensors arrive in [0, 1]; the Qwen3-VL processor wants PIL
        keyframes_per_prompt = [None] * len(prompt)
        if control_images is not None:
            if isinstance(control_images, torch.Tensor):
                images = [control_images[i] for i in range(control_images.shape[0])]
            elif isinstance(control_images, list):
                images = [
                    c[0] if isinstance(c, torch.Tensor) and c.ndim == 4 else c
                    for c in control_images
                ]
            else:
                images = [control_images]
            pil_images = []
            for img in images:
                if isinstance(img, torch.Tensor):
                    if img.ndim == 4:
                        img = img[0]
                    arr = (img.float().clamp(0, 1) * 255).round().to(torch.uint8)
                    pil_images.append(
                        self._present_image_control(
                            Image.fromarray(arr.permute(1, 2, 0).cpu().numpy())
                        )
                    )
                elif isinstance(img, str):
                    # a control VIDEO path: 2 fps timestamped presentation over
                    # the SAME frames the latent rows use (dataset treatment
                    # when caching training embeds, sample-length at sampling)
                    ds_cfg = getattr(self, "_ref_video_dataset_config", None)
                    pil_images.append(
                        load_video_ref_for_te(
                            self, img, ds_cfg, max_frames=self._sample_ref_max_frames
                        )
                    )
                else:
                    pil_images.append(img)
            if len(pil_images) == 1:
                keyframes_per_prompt = [pil_images] * len(prompt)
            elif len(pil_images) == len(prompt):
                keyframes_per_prompt = [[img] for img in pil_images]
            else:
                keyframes_per_prompt = [pil_images] * len(prompt)

        embeds_list, tags_list = [], []
        prompt_kwargs = self._prompt_encoder_kwargs()
        for p, keyframes in zip(prompt, keyframes_per_prompt):
            embeds, tags = encode_minimax_h3_prompt(
                self.text_encoder,
                self.tokenizer,
                self.processor,
                p.strip(),
                keyframes=keyframes,
                device=self.device_torch,
                dtype=self.torch_dtype,
                max_length=self.max_text_length,
                **prompt_kwargs,
            )
            embeds_list.append(embeds)
            tags_list.append(tags)

        pe = AdvancedPromptEmbeds(text_embeds=embeds_list, text_token_tags=tags_list)
        pe.frozen_dtype_keys = ["text_token_tags"]
        return pe

    # ------------------------------------------------------------------
    # VAE encode / decode
    # ------------------------------------------------------------------
    # encode_images/decode_latents dispatch to the MiniMaxH3VaeBundle's own
    # methods through PhasedLoadMixin (the bundle is the minimax_h3 vae_id's
    # object). What stays here is only the residency dance the phased
    # contract requires of the holder.

    @torch.no_grad()
    def encode_keyframe_latents(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 3, 1, H, W) in [-1, 1] -> normalized latents (B, 24, 1, h, w).
        Residency only; the keyframe encode (seeded posterior fold, fp16
        rounding before normalization) lives with the vae."""
        # under staged sampling the vae is not resident while denoising:
        # conditioning encodes borrow it for this call and hand it back
        loaded_here = self.vae is None
        if loaded_here:
            # a forced load declares itself: reaching this branch means a
            # reference latent sidecar was missing or invalid for this batch
            print_acc(
                "Control reference latent not cached - borrowing the vae "
                "for this encode (run phase 1 to cache reference latents)"
            )
            self.load_vae()
        if self.vae.device == torch.device("cpu"):
            self.vae.to(self.vae_device_torch)
        latents = self.vae.encode_keyframe_latents(frames)
        if loaded_here:
            self.vae = None
            flush()
        return latents

    def decode_audio_latents(self, latents: torch.Tensor):
        """(B, 32, T) normalized -> waveform (B, 1, T*800) at 32 kHz.
        Differentiable: audio losses backprop through the audio VAE."""
        return self.vae.decode_audio_latents(latents)

    @property
    def audio_sample_rate(self) -> int:
        return packing.AUDIO_SAMPLE_RATE

    def decode_packed_audio_rows(self, rows: torch.Tensor) -> torch.Tensor:
        # differentiable: audio perceptual losses backprop through the audio VAE
        """Packed channel-major audio rows (B, 2*T, 32) -> stereo waveform
        (B, 2, T*800) at 32 kHz. Each stereo channel decodes as its own batch
        item through the mono audio VAE."""
        a_lat = rows.shape[1] // packing.AUDIO_CHANNELS
        latents = unpack_audio_tokens(rows, a_lat)  # (B, 2, 32, T)
        b = latents.shape[0]
        waveform = self.decode_audio_latents(
            latents.reshape(b * packing.AUDIO_CHANNELS, latents.shape[2], a_lat)
        )  # (B*2, 1, samples)
        return waveform.reshape(b, packing.AUDIO_CHANNELS, -1)

    @torch.no_grad()
    def encode_audio(self, audio_data_list):
        """[{"waveform": (C, L), "sample_rate": int}, ...] -> packed audio
        rows (B, 2*T, 32), normalized, channel-major stereo. Returned in the
        audio vae's own precision (fp32); this holder moves to the device and
        never rounds the latents, because what it returns is what the latent
        cache stores."""
        import torchaudio

        if self.vae.device == torch.device("cpu"):
            self.vae.to(self.device_torch)

        packed = []
        for audio_data in audio_data_list:
            waveform = audio_data["waveform"].to(self.audio_vae.device, torch.float32)
            sample_rate = int(audio_data["sample_rate"])
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.shape[0] == 1:
                waveform = waveform.repeat(2, 1)  # mono -> stereo
            elif waveform.shape[0] > 2:
                waveform = waveform[:2]
            if sample_rate != packing.AUDIO_SAMPLE_RATE:
                waveform = torchaudio.functional.resample(
                    waveform, sample_rate, packing.AUDIO_SAMPLE_RATE
                )
            # the mono VAE sees each stereo channel as its own batch item
            z = self.vae.encode_audio_latents(waveform)  # (2, 32, T)
            packed.append(pack_audio_latents(z.unsqueeze(0)))  # (1, 2*T, 32)

        max_len = max(p.shape[1] for p in packed)
        packed = [
            torch.nn.functional.pad(p, (0, 0, 0, max_len - p.shape[1])) for p in packed
        ]
        return torch.cat(packed, dim=0).to(self.device_torch)

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------
    def _build_condition(
        self, batch: "DataLoaderBatchDTO", latent_shape, device, dtype
    ):
        """Build the packed sequence's condition segment for one train step.

        ``latent_shape`` is the target's ``(t_lat, h_lat, w_lat)``. Returns
        ``(cond_rows, cond_audio_rows, keyframe_anchors, ref_blocks)`` where ``cond_rows``
        is ``(B, num_condition_rows, 96)`` or None. The base model implements
        fl2va: the clip's first frame as a keyframe when the dataset asks for
        i2v. MinimaxH3Ref2VAModel overrides this with image references from
        the control images."""
        do_i2v = (
            batch is not None
            and batch.dataset_config.do_i2v
            and getattr(batch, "num_frames", 1) > 1
        )
        if not do_i2v:
            return None, None, (), ()

        if batch.first_frame_latents is not None:
            first_latents = batch.first_frame_latents.to(device, torch.float32)
        else:
            frames = batch.tensor
            if frames is None:
                raise ValueError(
                    "do_i2v needs the first frame; no cached "
                    "first_frame_latents or raw tensors in batch"
                )
            first_frames = frames[:, 0] if frames.ndim == 5 else frames
            first_latents = self.encode_keyframe_latents(
                first_frames.unsqueeze(2).to(device)
            )
        if first_latents.ndim == 4:
            first_latents = first_latents.unsqueeze(2)
        cond_noise = torch.randn_like(first_latents)
        first_latents = (
            KEYFRAME_NOISE_AUG_T * first_latents
            + (1.0 - KEYFRAME_NOISE_AUG_T) * cond_noise
        )
        return patchify_video_latents(first_latents).to(dtype), None, ("first",), ()

    def _row_endpoints(
        self,
        row_t: torch.Tensor,
        sigma_v: torch.Tensor,
        sigma_a: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        num_cond: int,
        num_cond_audio: int,
    ):
        """Optional per-row endpoint column r for two-time (t, r) checkpoints
        (HyperFlow flash). Built next to the row_timestep table so anchors and
        generated rows stay consistent. Returns None on single-time models
        (the default); the transformer treats None as single-time."""
        return None

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 24, t, h, w) noisy latents
        timestep: torch.Tensor,  # (B,) on the 0..1000 scale, 1000 = pure noise
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        device = self.device_torch
        dtype = self.torch_dtype
        if self.model.device == torch.device("cpu"):
            self.model.to(device)

        batch_size, _, t_lat, h_lat, w_lat = latent_model_input.shape

        with torch.no_grad():
            sigma_v = (timestep.to(device, torch.float32) / 1000.0).clamp(1e-6, 1.0)
            if sigma_v.dim() == 0:
                sigma_v = sigma_v.unsqueeze(0)
            if sigma_v.shape[0] != batch_size:
                sigma_v = sigma_v.expand(batch_size)
            sigma_a = remap_sigma(
                sigma_v, self.video_sigma_shift, packing.AUDIO_SIGMA_SHIFT
            )
            t_v = 1.0 - sigma_v
            t_a = 1.0 - sigma_a

            # --- conditioning rows (fl2va keyframe / ref2va references) ----
            (
                cond_rows,
                cond_audio_rows,
                keyframe_anchors,
                ref_blocks,
            ) = self._build_condition(batch, (t_lat, h_lat, w_lat), device, dtype)

            # --- audio rows -------------------------------------------------
            if batch is not None and getattr(batch, "num_frames", None):
                num_frames = batch.num_frames
            else:
                # invert 17n+5 -> 5n+2 from the latent frame count
                num_frames = (t_lat - 2) // 5 * 17 + 5 if t_lat > 1 else 1
            a_lat = self._num_audio_latents(num_frames)
            # audio only trains for video batches from datasets that asked for
            # it. Cached latents can carry audio after do_audio was turned off,
            # and image (single frame) batches must never pick up a soundtrack
            # — either way it rides along as silence with no audio loss.
            do_audio = (
                batch is not None
                and batch.dataset_config is not None
                and batch.dataset_config.do_audio
                and num_frames > 1
            )
            raw_audio = None
            if do_audio and batch.audio_latents is not None:
                raw_audio = batch.audio_latents.to(device, torch.float32)
            elif do_audio and getattr(batch, "audio_data", None) is not None:
                raw_audio = self.encode_audio(batch.audio_data).to(
                    device, torch.float32
                )

            sa = sigma_a.view(-1, 1, 1)
            audio_target = None
            noisy_audio_rows = None
            if raw_audio is not None:
                expected_rows = a_lat * packing.AUDIO_CHANNELS
                if raw_audio.shape[1] > expected_rows:
                    raw_audio = raw_audio[:, :expected_rows]
                elif raw_audio.shape[1] < expected_rows:
                    raw_audio = torch.nn.functional.pad(
                        raw_audio, (0, 0, 0, expected_rows - raw_audio.shape[1])
                    )
                # the audio noise is drawn once per step and shared by every
                # pass (prior, primary, cfg/guidance, preservation) so they all
                # see the same soundtrack and every pass's target matches. It
                # rides on the latents DTO along with the trimmed audio so
                # on-the-fly encodes aren't repeated per pass.
                audio_noise = (
                    batch.latents.get("audio_noise")
                    if isinstance(batch.latents, DTO)
                    else None
                )
                if audio_noise is not None and audio_noise.shape == raw_audio.shape:
                    audio_noise = audio_noise.to(device, torch.float32)
                else:
                    audio_noise = torch.randn_like(raw_audio)
                    if batch.latents is not None:
                        batch.latents = DTO(
                            batch.latents, audio=raw_audio, audio_noise=audio_noise
                        )
                audio_rows = (1.0 - sa) * raw_audio + sa * audio_noise
                # model predicts clean - noise; audio_pred is negated below so
                # the target follows ai-toolkit's noise - clean convention
                audio_target = (audio_noise - raw_audio).detach()
                # what audio perceptual losses need to rebuild the clean
                # estimate (x0 = noisy - sigma_a * pred); rides the pred DTO
                noisy_audio_rows = audio_rows
            else:
                # no soundtrack: silence (zeros) noised at the audio sigma
                # rides along without contributing to the loss
                audio_rows = sa * torch.randn(
                    batch_size,
                    a_lat * packing.AUDIO_CHANNELS,
                    32,
                    device=device,
                    dtype=torch.float32,
                )

            # embeds cached with a longer max_text_length: cap the caption
            # tail (vision blocks are never touched)
            trimmed = [
                trim_caption_tokens(e, t, self.max_text_length)
                for e, t in zip(
                    text_embeddings.text_embeds, text_embeddings.text_token_tags
                )
            ]
            text_embed_list = [e for e, _ in trimmed]
            text_tag_list = [t for _, t in trimmed]

            # --- packed layout (per item: text lengths differ) --------------
            layouts = []
            for i in range(batch_size):
                layouts.append(
                    build_packed_sequence(
                        text_token_tags=text_tag_list[i].to("cpu"),
                        num_latent_frames=t_lat,
                        latent_height=h_lat,
                        latent_width=w_lat,
                        num_audio_latents=a_lat,
                        keyframe_anchors=keyframe_anchors,
                        ref_blocks=ref_blocks,
                    )
                )
            (
                position_ids,
                token_tags,
                video_indices,
                audio_indices,
                text_indices,
                _,
            ) = pad_layouts_to_batch(layouts)
            num_cond = layouts[0].num_condition_video_rows
            num_cond_audio = layouts[0].num_condition_audio_rows

            # per-row timesteps: text/video rows at t_v, audio rows at t_a,
            # condition rows pinned at max(t_v, 0.999); ref soundtracks clean
            row_t = t_v.view(-1, 1).expand(-1, token_tags.shape[1]).clone()
            row_t[:, audio_indices] = t_a.view(-1, 1)
            if num_cond > 0:
                cond_t = torch.maximum(t_v, torch.full_like(t_v, KEYFRAME_NOISE_AUG_T))
                row_t[:, video_indices[:num_cond]] = cond_t.view(-1, 1)
            if num_cond_audio > 0:
                row_t[:, audio_indices[:num_cond_audio]] = 1.0
                audio_rows = torch.cat(
                    [cond_audio_rows.to(audio_rows.dtype), audio_rows], dim=1
                )

            # two-time (t, r) checkpoints add the endpoint column here; None
            # on single-time models
            row_endpoints = self._row_endpoints(
                row_t, sigma_v, sigma_a, video_indices, audio_indices,
                num_cond, num_cond_audio,
            )

            # pad text embeds to the batch max length
            max_text = int(text_indices.shape[0])
            text_batch = torch.zeros(
                batch_size,
                max_text,
                text_embed_list[0].shape[-1],
                device=device,
                dtype=dtype,
            )
            for i, emb in enumerate(text_embed_list):
                text_batch[i, : emb.shape[0]] = emb.to(device, dtype)

            video_rows = patchify_video_latents(
                latent_model_input.to(device, torch.float32)
            ).to(dtype)
            if cond_rows is not None:
                video_rows = torch.cat([cond_rows, video_rows], dim=1)

        video_pred, audio_pred = self.model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows.to(dtype),
            encoder_hidden_states=text_batch,
            row_timesteps=row_t.to(device),
            row_endpoints=None if row_endpoints is None else row_endpoints.to(device),
            token_tags=token_tags.to(device),
            position_ids=position_ids.to(device),
            video_indices=video_indices.to(device),
            audio_indices=audio_indices.to(device),
            text_indices=text_indices.to(device),
            # target-video token grid (patch 1x2x2); consumed only by VSA models
            vsa_video_grid=(t_lat, h_lat // 2, w_lat // 2),
            pdd_weights=self._pdd_weights(sigma_v),
            # Sol3 prefix: rows before the first target-video row (text,
            # conditioning, target audio) stay exact; shape metadata only,
            # no device sync
            sol3_prefix=int(token_tags.shape[1] - (video_indices.shape[0] - num_cond)),
        )

        if num_cond_audio > 0:
            # reference soundtrack rows are conditioning, not targets
            audio_pred = audio_pred[:, num_cond_audio:]

        video_pred = video_pred[:, num_cond:]
        noise_pred = unpatchify_video_tokens(video_pred, t_lat, h_lat, w_lat)
        if audio_target is not None:
            # every pass's DTO carries its own audio stream; preds flipped to
            # ai-toolkit's noise - clean convention
            return DTO(
                -noise_pred,
                audio=-audio_pred,
                audio_target=audio_target,
                audio_noisy=noisy_audio_rows,
                audio_sigma=sigma_a,
            )
        return -noise_pred

    def get_loss_target(self, *args, **kwargs):
        noise = kwargs.get("noise")
        batch = kwargs.get("batch")
        return (noise - batch.latents).detach()

    # ------------------------------------------------------------------
    # Sampling (training previews)
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return MiniMaxH3Pipeline(self)

    def generate_single_image(
        self,
        pipeline: MiniMaxH3Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        sc = self.get_bucket_divisibility()
        gen_config.width = max(sc, int(gen_config.width // sc * sc))
        gen_config.height = max(sc, int(gen_config.height // sc * sc))

        is_video = gen_config.num_frames > 1
        if is_video:
            gen_config.num_frames = packing.align_num_frames_down(gen_config.num_frames)
            gen_config.fps = packing.FPS
            gen_config.save_image = partial(new_save_image_function, gen_config)
            gen_config.log_image = partial(blank_log_image_function, gen_config)
            gen_config.output_ext = "mp4"

        ctrl_img = None
        if gen_config.ctrl_img is not None:
            ctrl_img = Image.open(gen_config.ctrl_img).convert("RGB")
            ctrl_img = packing.prepare_keyframe_image(
                ctrl_img, gen_config.height, gen_config.width, stretch=True
            )

        with_audio = bool(self.model_config.model_kwargs.get("sample_audio", True))

        result = pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_frames=gen_config.num_frames,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            ctrl_img=ctrl_img,
            with_audio=with_audio and is_video,
            decode=not self.staged_sampling,
        )
        if self.staged_sampling:
            # latents payload (on the host: the pipeline parks it at return,
            # the decode passes pull it back for each vae's turn):
            # BaseModel.generate_images decodes it after the whole round
            return result
        if is_video:
            return result  # dict consumed by new_save_image_function
        return result[0]

    def decode_sample_payload(self, payload):
        # staged_sampling fallback (unused while decode_staged_samples
        # exists): both vae bundles resident through one decode
        from .src.pipeline import decode_h3_payload

        result = decode_h3_payload(
            self,
            payload["video_latents"],
            payload["audio_latents"],
            payload["is_video"],
            payload["with_audio"],
        )
        if payload["is_video"]:
            return result
        return result[0]

    def _staged_video_vae(self):
        """The video vae the staged-sampling decode phase streams in. Hook:
        the MiniMax-H3-Image arch swaps in its own single-frame decoder.
        model_kwargs.decode_with_image_vae forces the image vae's
        single-frame 2D decoder on any arch (decoder A/B on one latent
        space; the encoders are bit-identical)."""
        if self.model_config.model_kwargs.get("decode_with_image_vae", False):
            return MiniMaxH3ImageVideoVAE.load_to_device(
                self._resolve_comfy_file("video_vae", MiniMaxH3ImageVideoVAE),
                self.vae_device_torch,
            )
        return MiniMaxH3VideoVAE.load_to_device(
            self._resolve_comfy_file("video_vae", MiniMaxH3VideoVAE), self.vae_device_torch
        )

    def decode_staged_samples(self, staged_samples):
        """staged_sampling decode phase, one vae at a time: the video vae
        streams onto the gpu, decodes every payload, and is gone before the
        audio vae arrives; only after both are freed are the mp4s muxed and
        saved. Nothing is ever CPU-staged: the vae weights land on the gpu
        directly and the decoded pixels/waveforms park on the cpu."""
        from .src.pipeline import (
            h3_assemble_result,
            h3_decode_audio_payload,
            h3_decode_video_payload,
        )

        # --- video vae alone (or reuse the resident one in keep mode) ---
        # DWD payloads skip this stage entirely: their pixels come from the
        # head the round attached, so a round of only-DWD samples never
        # loads the video vae
        prior = self.vae
        need_video_vae = any(
            payload.get("dwd_features") is None
            for _gc, _i, payload in staged_samples
        )
        own_video = need_video_vae and (prior is None or prior.video_vae is None)
        if own_video:
            self.print_and_status_update("Loading video VAE")
            video_vae = self._staged_video_vae()
            self.vae = MiniMaxH3VaeBundle(video_vae=video_vae)
        frames = []
        has_dwd = any(
            payload.get("dwd_features") is not None
            for _gc, _i, payload in staged_samples
        )
        if has_dwd:
            self._dwd_head_load()
        for _gen_config, _idx, payload in staged_samples:
            if payload.get("dwd_features") is not None:
                frames.append(self._dwd_decode_payload(payload))
            else:
                frames.append(h3_decode_video_payload(self, payload))
        if has_dwd:
            self._dwd_head_free()
            flush()
        if own_video:
            self.vae = prior
            del video_vae
            flush()

        # --- audio vae alone ---
        waves = [None] * len(staged_samples)
        if any(
            payload.get("with_audio") and payload.get("audio_latents") is not None
            for _gc, _i, payload in staged_samples
        ):
            own_audio = prior is None or prior.audio_vae is None
            if own_audio:
                self.print_and_status_update("Loading audio VAE")
                audio_vae = MiniMaxH3AudioVAE.load_to_device(
                    self._resolve_comfy_file("audio_vae", MiniMaxH3AudioVAE), self.vae_device_torch
                )
                self.vae = MiniMaxH3VaeBundle(audio_vae=audio_vae)
            for j, (_gc, _i, payload) in enumerate(staged_samples):
                waves[j] = h3_decode_audio_payload(self, payload)
            if own_audio:
                self.vae = prior
                del audio_vae
                flush()

        # --- mux and save, both vae-s long gone ---
        for j, (gen_config, idx, payload) in enumerate(staged_samples):
            img = h3_assemble_result(frames[j], waves[j], payload)
            gen_config.save_image_atomic(img, idx)
            gen_config.log_image(img, idx)
            self._after_sample_image(idx, len(staged_samples))
            frames[j] = None
            waves[j] = None
            del img
            flush()

    # ------------------------------------------------------------------
    # Saving / bookkeeping
    # ------------------------------------------------------------------
    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    def save_model(self, output_path, meta, save_dtype):
        from toolkit.util.quantize import dequantize_if_quantized

        transformer: MiniMaxH3Transformer = unwrap_model(self.model)
        os.makedirs(os.path.join(output_path, "transformer"), exist_ok=True)
        state_dict = transformer.state_dict()
        save_dict = {}
        for k, v in state_dict.items():
            v = dequantize_if_quantized(v)
            if v.is_floating_point() and not k.startswith(
                MiniMaxH3Transformer.FP32_KEY_PREFIXES
            ):
                v = v.to(save_dtype)
            save_dict[k] = v.clone().to("cpu")
        meta_st = get_meta_for_safetensors(meta, name="minimax_h3")
        save_file(
            save_dict,
            os.path.join(output_path, "transformer", "model.safetensors"),
            metadata=meta_st,
        )
        with open(os.path.join(output_path, "aitk_meta.yaml"), "w") as f:
            yaml.dump(meta, f)

    def get_base_model_version(self):
        return "minimax_h3"

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["blocks"]

    def get_quantization_exclude_modules(self) -> Optional[List[str]]:
        # float32 islands, the conditioning projection, the token refiner and
        # the AdaLN projections — all shipped unquantized in the pre-quantized
        # checkpoints (pruned files carry tiny fp16 adaln linears fed by the
        # 8-dim time table), so excluding them makes quantize with the
        # checkpoint's own qtype an exact no-op and keeps the sensitive
        # modulation path at full precision under any other qtype.
        return [
            "video_patch_proj*",
            "audio_patch_proj*",
            "time_embedder*",
            "final_layer*",
            "condition_proj*",
            "token_refiner*",
            "*adaln_proj*",
        ]

    # ComfyUI's MiniMax-H3 keys are the original checkpoint keys, so the
    # standard diffusion_model prefix maps directly
    lora_keys_use_comfy_prefix = True
    inference_lora_lora_keys_only = True


class MinimaxH3Ref2VAModel(MinimaxH3Model):
    """Reference-to-video (ref2va): the control images ride along as reference
    blocks in the packed sequence (plus ``<Picture i>: `` vision blocks in the
    Qwen3-VL conditioning) instead of anchoring the first frame.

    Image references only for now. Every reference keeps its OWN aspect ratio
    and is resized to the TARGET's pixel area (axes snapped to /32), then sits
    on its own aspect-normalized rotary grid — like the released ref2va's
    per-reference grids, but area-matched to the target instead of the 2048px
    reference short edge. Each reference block advances the rotary media
    clock by 1.0.

    At sampling, ctrl images are ALWAYS references, never first frames.

    ``model_kwargs.image_refs_as_video`` (default off) routes still-image
    references through the VIDEO reference path instead: the image is held
    for ``image_ref_video_frames`` frames (17n+5, default 5) as a silent
    static clip — video sizing (true area match), multi-frame latent block,
    temporal-span rotary advance, and a ``<Video k>: `` timestamped Qwen
    presentation — so a LoRA trained on image references exercises the same
    pathway that video references use at inference.
    """

    arch = "minimax_h3_ref2va"

    # reference images are encoded through the video vae at train time, so
    # the vae must stay resident even when all dataset latents are cached
    require_vae_during_training = True

    def _image_ref_video_frames(self) -> int:
        """Frames a still reference is held for when presented as a static
        video (0 = keep native ``<Picture>`` image references)."""
        kw = self.model_config.model_kwargs
        if not bool(kw.get("image_refs_as_video", False)):
            return 0
        return packing.align_num_frames_down(int(kw.get("image_ref_video_frames", 5)))

    def _reference_pixel_size(
        self, ref_width: int, ref_height: int, target_height: int, target_width: int
    ):
        """(height, width) a still reference is encoded at."""
        return packing.reference_pixel_size(
            ref_width, ref_height, target_height, target_width
        )

    # reference latents are a deterministic function of (control file, target
    # bucket), so they cache in phase 1 and the vae does not need to stay
    # resident for training; the ladder in BaseSDTrainProcess decides from
    # the sidecar state
    supports_control_latent_cache = True

    def get_control_reference_size(
        self, ref_width: int, ref_height: int, target_height: int, target_width: int
    ):
        as_video_frames = self._image_ref_video_frames()
        size_fn = (
            packing.reference_video_pixel_size
            if as_video_frames
            else self._reference_pixel_size
        )
        return size_fn(ref_width, ref_height, target_height, target_width)

    def encode_control_reference(self, pixel_frames: torch.Tensor) -> torch.Tensor:
        # pixel_frames: (1, 3, 1, ph, pw) in [-1, 1]; still refs held for
        # image_ref_video_frames expand to a static clip here, matching
        # _build_condition's pixel path. borrow-and-return keeps this correct
        # whether or not the vae is resident.
        as_video_frames = self._image_ref_video_frames()
        if as_video_frames:
            pixel_frames = pixel_frames.expand(
                -1, -1, as_video_frames, -1, -1).contiguous()
        return self.encode_keyframe_latents(pixel_frames)

    @property
    def text_embedding_space_version(self):
        # the presentation of image references changes the embeds -> new cache key
        n = self._image_ref_video_frames()
        if n:
            return f"{self.arch}:img_as_vid{n}"
        return self.arch

    def _present_image_control(self, image: Image.Image):
        n = self._image_ref_video_frames()
        if n:
            return static_image_video_ref(image, n, fps=packing.FPS)
        return image

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # references arrive as a list per sample (multi_control_paths), at
        # their ORIGINAL size — this model does its own area-matched resize
        self.has_multiple_control_images = True
        self.use_raw_control_images = True
        # control VIDEOS are cached like dataset items and consumed as
        # multi-frame reference blocks
        self.supports_video_control_images = True
        # D-OPSD: a no-grad teacher pass with the target as its own reference
        # becomes the training target for the reference-free student pass
        self.dopsd = bool(self.model_config.model_kwargs.get("dopsd", False))
        if self.dopsd:
            self.dopsd_self_ref = True
            self.require_pixel_tensor_cache = True
            self.dopsd_bleed_strength = float(
                self.model_config.model_kwargs.get("dopsd_bleed_strength", 1.0)
            )

    def _default_partition(self) -> str:
        return "ref2va_pruned"

    def _partition_choices(self) -> tuple:
        return ("ref2va", "ref2va_pruned")

    def get_base_model_version(self):
        return "minimax_h3_ref2va"

    def _build_condition(
        self, batch: "DataLoaderBatchDTO", latent_shape, device, dtype
    ):
        # raw-size control tensors in [0, 1]; each is resized to the TARGET's
        # pixel area with its own aspect kept, then encoded on its own grid
        if batch is None:
            return None, None, (), ()
        if getattr(batch, "dopsd_teacher_pass", False):
            return self._build_dopsd_teacher_condition(
                batch, latent_shape, device, dtype
            )
        controls_per_item = None
        cached_ref_latents = getattr(batch, "control_latent_list", None)
        if cached_ref_latents is not None:
            # phase-1 cached clean reference latents (per item, per ref:
            # (C, T, h, w)); the per-step noise augmentation below is the only
            # thing still applied fresh
            ref_count = len(cached_ref_latents[0])
            if any(len(c) != ref_count for c in cached_ref_latents):
                raise ValueError(
                    "ref2va: every item in a batch must have the same number of "
                    "reference images"
                )
        elif batch.control_tensor_list is not None:
            controls_per_item = batch.control_tensor_list
        elif batch.control_tensor is not None:
            controls_per_item = [
                [batch.control_tensor[b]] for b in range(batch.control_tensor.shape[0])
            ]
        if cached_ref_latents is None:
            if not controls_per_item:
                controls_per_item = (
                    [[] for _ in batch.file_items] if batch.file_items else []
                )
                if not controls_per_item:
                    return None, None, (), ()
            ref_count = len(controls_per_item[0])
            if any(len(c) != ref_count for c in controls_per_item):
                raise ValueError(
                    "ref2va: every item in a batch must have the same number of "
                    "reference images"
                )

        _, h_lat, w_lat = latent_shape
        target_h, target_w = h_lat * 16, w_lat * 16
        # still refs as static video clips: video sizing + multi-frame block
        as_video_frames = self._image_ref_video_frames()
        size_fn = (
            packing.reference_video_pixel_size
            if as_video_frames
            else self._reference_pixel_size
        )

        all_rows = []
        blocks = []
        if cached_ref_latents is not None:
            for ref_idx in range(ref_count):
                per_item = [c[ref_idx] for c in cached_ref_latents]
                shapes = {tuple(r.shape) for r in per_item}
                if len(shapes) > 1:
                    raise ValueError(
                        "ref2va: reference aspect ratios must match across a batch "
                        f"(got latent shapes {sorted(shapes)}); use batch_size 1 for "
                        "mixed-aspect references"
                    )
                stacked = torch.stack(per_item).to(device, torch.float32)
                ref_noise = torch.randn_like(stacked)
                ref_latents = (
                    KEYFRAME_NOISE_AUG_T * stacked
                    + (1.0 - KEYFRAME_NOISE_AUG_T) * ref_noise
                )
                blocks.append(
                    (ref_latents.shape[2], ref_latents.shape[3], ref_latents.shape[4], 0)
                )
                all_rows.append(patchify_video_latents(ref_latents).to(dtype))
        else:
            for ref_idx in range(ref_count):
                resized = []
                for c in controls_per_item:
                    img = c[ref_idx]
                    if img.ndim == 4:
                        img = img[0]
                    ph, pw = size_fn(img.shape[2], img.shape[1], target_h, target_w)
                    # LANCZOS like ComfyUI / the sampling path
                    resized.append(
                        torch.nn.functional.interpolate(
                            img[None].to(device, torch.float32),
                            size=(ph, pw),
                            mode="bicubic",
                            antialias=True,
                        )[0].clamp(0.0, 1.0)
                    )
                shapes = {tuple(r.shape[1:]) for r in resized}
                if len(shapes) > 1:
                    raise ValueError(
                        "ref2va: reference aspect ratios must match across a batch "
                        f"(got pixel shapes {sorted(shapes)}); use batch_size 1 for "
                        "mixed-aspect references"
                    )
                # [0, 1] control -> [-1, 1] pixels; (B, 3, T, H, W) with T = 1
                # for a keyframe-style image ref, or the still held for
                # ``image_ref_video_frames`` frames as a static clip
                frames = (torch.stack(resized) * 2.0 - 1.0).unsqueeze(2)
                if as_video_frames:
                    frames = frames.expand(-1, -1, as_video_frames, -1, -1).contiguous()
                ref_latents = self.encode_keyframe_latents(frames)
                ref_noise = torch.randn_like(ref_latents)
                ref_latents = (
                    KEYFRAME_NOISE_AUG_T * ref_latents
                    + (1.0 - KEYFRAME_NOISE_AUG_T) * ref_noise
                )
                blocks.append(
                    (ref_latents.shape[2], ref_latents.shape[3], ref_latents.shape[4], 0)
                )
                all_rows.append(patchify_video_latents(ref_latents).to(dtype))

        audio_rows = []
        self._append_video_ref_blocks(
            batch, all_rows, audio_rows, blocks, device, dtype, target_h, target_w
        )
        if not all_rows:
            return None, None, (), ()
        cond_audio = torch.cat(audio_rows, dim=1) if audio_rows else None
        return torch.cat(all_rows, dim=1), cond_audio, (), tuple(blocks)

    def _build_dopsd_teacher_condition(self, batch, latent_shape, device, dtype):
        """D-OPSD teacher: the target is its own (only) reference, built from
        the batch's cached pixel tensors; its soundtrack rides as clean
        reference audio rows."""
        if batch.tensor is None:
            raise ValueError(
                "D-OPSD teacher pass needs pixel tensors on the batch; set "
                "cache_tensors_to_disk: true on this dataset"
            )
        px = batch.tensor.detach().to(device, torch.float32)
        if px.ndim == 4:
            # image items: single-frame ref, or a static clip for image_refs_as_video
            frames = px.unsqueeze(2)
            as_video_frames = self._image_ref_video_frames()
            if as_video_frames:
                frames = frames.expand(-1, -1, as_video_frames, -1, -1).contiguous()
        else:
            # video items: (B, T, C, H, W) -> (B, C, T, H, W)
            frames = px.permute(0, 2, 1, 3, 4).contiguous()
        ref_latents = self.encode_keyframe_latents(frames)
        ref_noise = torch.randn_like(ref_latents)
        ref_latents = (
            KEYFRAME_NOISE_AUG_T * ref_latents
            + (1.0 - KEYFRAME_NOISE_AUG_T) * ref_noise
        )
        audio_rows = None
        a_lat = 0
        if (
            batch.dataset_config is not None
            and batch.dataset_config.do_audio
            and batch.audio_latents is not None
            and getattr(batch, "num_frames", 1) > 1
        ):
            a_lat = self._num_audio_latents(batch.num_frames)
            audio_rows = torch.stack(
                [
                    self._fit_audio_rows(
                        batch.audio_latents[b].detach().to(device, torch.float32),
                        a_lat,
                    )
                    for b in range(batch.audio_latents.shape[0])
                ]
            ).to(dtype)
        blocks = (
            (ref_latents.shape[2], ref_latents.shape[3], ref_latents.shape[4], a_lat),
        )
        return patchify_video_latents(ref_latents).to(dtype), audio_rows, (), blocks

    @torch.no_grad()
    def _encode_ref_video_for_sampling(self, path: str, gen_config) -> torch.Tensor:
        """Decode a reference video with the SAME temporal treatment training
        uses (real-time pacing from frame 0 at 24 fps, tail trimmed, snapped
        down to 17n+5, capped at the sample's frame count), area-match it to
        the target with its own aspect, and encode with the keyframe recipe
        used by training. Returns normalized latents (C, T, h, w)."""
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Could not open reference video {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or packing.FPS
        n = int(total / src_fps * packing.FPS)
        n = packing.align_num_frames_down(min(n, max(gen_config.num_frames, 5)))
        indices = ref_frame_indices(total, src_fps, n, packing.FPS, trim_tail=True)
        from .src.ref_video_cache import read_frames_at

        frames = [
            cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in read_frames_at(cap, indices)
        ]
        cap.release()
        h0, w0 = frames[0].shape[:2]
        # match the sample canvas's pixel area, own aspect kept
        ph, pw = packing.reference_video_pixel_size(
            w0, h0, gen_config.height, gen_config.width
        )
        pixels = torch.from_numpy(np.stack(frames)).float() / 255.0 * 2.0 - 1.0
        pixels = pixels.permute(3, 0, 1, 2)[None]  # (1, 3, T, H, W)
        pixels = (
            torch.nn.functional.interpolate(
                pixels.reshape(1 * 3, len(frames), h0, w0).transpose(0, 1),
                size=(ph, pw),
                mode="bilinear",
                antialias=True,
            )
            .transpose(0, 1)
            .reshape(1, 3, len(frames), ph, pw)
        )
        latents = self.encode_keyframe_latents(pixels)
        # soundtrack rides clean when the clip has one (same test as the TE label)
        audio_rows = None
        try:
            from .src.text_encoder import video_has_audio

            if not video_has_audio(path):
                raise RuntimeError("no audio stream")
            import torchaudio

            waveform, sample_rate = torchaudio.load(path)
            # frames cover [0, n / 24) seconds; trim the soundtrack to the
            # same window (matches the training cache) before encoding
            keep = int(round(n / packing.FPS * sample_rate))
            waveform = waveform[:, :keep]
            rows = self.encode_audio(
                [{"waveform": waveform, "sample_rate": sample_rate}]
            )[0]
            a_lat = self._num_audio_latents(n)
            audio_rows = self._fit_audio_rows(rows.float(), a_lat)
        except Exception:
            pass
        return {"latent": latents[0].float(), "audio_rows": audio_rows}

    @torch.no_grad()
    def _encode_static_image_ref_for_sampling(
        self, image: Image.Image, gen_config
    ) -> dict:
        """A still ctrl image as a silent static reference clip
        (``image_refs_as_video``): held for ``image_ref_video_frames`` frames,
        video-sized to the target's pixel area with its own aspect, encoded
        with the keyframe recipe used by training. Same shape of entry as
        :meth:`_encode_ref_video_for_sampling`."""
        import numpy as np

        n = self._image_ref_video_frames()
        ph, pw = packing.reference_video_pixel_size(
            image.size[0], image.size[1], gen_config.height, gen_config.width
        )
        if image.size != (pw, ph):
            image = image.resize((pw, ph), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image)).float() / 255.0 * 2.0 - 1.0
        pixels = pixels.permute(2, 0, 1)[None, :, None]  # (1, 3, 1, H, W)
        pixels = pixels.expand(-1, -1, n, -1, -1).contiguous()
        latents = self.encode_keyframe_latents(pixels)
        return {"latent": latents[0].float(), "audio_rows": None}

    def _append_video_ref_blocks(
        self, batch, all_rows, audio_rows, blocks, device, dtype, target_h, target_w
    ):
        # control videos get the dataset's temporal treatment (frame count,
        # fps), are area-matched to the target, and get one VAE encode
        # disk-cached next to the video; the
        # resulting latents become multi-frame reference blocks packed after
        # the image references
        paths_per_item = getattr(batch, "control_video_paths_list", None)
        if not paths_per_item:
            return
        vid_count = len(paths_per_item[0])
        if any(len(v) != vid_count for v in paths_per_item):
            raise ValueError(
                "ref2va: every item in a batch must have the same number of "
                "reference videos"
            )
        for ref_idx in range(vid_count):
            lats = []
            auds = []
            for per_item in paths_per_item:
                entry = load_ref_video_latent(
                    self, per_item[ref_idx], batch.dataset_config, target_h, target_w
                )
                lats.append(entry["latent"].to(device, torch.float32))
                auds.append(entry.get("audio_rows"))
            shapes = {tuple(l.shape) for l in lats}
            if len(shapes) > 1:
                raise ValueError(
                    "ref2va: reference video latent shapes must match across a "
                    f"batch (got {sorted(shapes)}); use batch_size 1"
                )
            ref_latents = torch.stack(lats)  # (B, C, T, h, w)
            ref_noise = torch.randn_like(ref_latents)
            ref_latents = (
                KEYFRAME_NOISE_AUG_T * ref_latents
                + (1.0 - KEYFRAME_NOISE_AUG_T) * ref_noise
            )
            # soundtrack rows ride clean when every item in the batch has them
            a_lat = 0
            if all(a is not None for a in auds):
                a_lat = self._num_audio_latents(entry["num_frames"])
                trimmed = [
                    self._fit_audio_rows(a.to(device, torch.float32), a_lat)
                    for a in auds
                ]
                if len({t.shape for t in trimmed}) == 1:
                    audio_rows.append(torch.stack(trimmed).to(dtype))
                else:
                    a_lat = 0
            blocks.append(
                (
                    ref_latents.shape[2],
                    ref_latents.shape[3],
                    ref_latents.shape[4],
                    a_lat,
                )
            )
            all_rows.append(patchify_video_latents(ref_latents).to(dtype))

    @staticmethod
    def _fit_audio_rows(rows: torch.Tensor, a_lat: int) -> torch.Tensor:
        """Trim/pad channel-major packed rows (2*T, C) to 2*a_lat rows,
        per stereo channel."""
        t = rows.shape[0] // 2
        per_ch = rows.reshape(2, t, rows.shape[-1])
        if t > a_lat:
            per_ch = per_ch[:, :a_lat]
        elif t < a_lat:
            per_ch = torch.nn.functional.pad(per_ch, (0, 0, 0, a_lat - t))
        return per_ch.reshape(2 * a_lat, rows.shape[-1])

    def generate_single_image(
        self,
        pipeline: MiniMaxH3Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        sc = self.get_bucket_divisibility()
        gen_config.width = max(sc, int(gen_config.width // sc * sc))
        gen_config.height = max(sc, int(gen_config.height // sc * sc))

        is_video = gen_config.num_frames > 1
        if is_video:
            gen_config.num_frames = packing.align_num_frames_down(gen_config.num_frames)
            gen_config.fps = packing.FPS
            gen_config.save_image = partial(new_save_image_function, gen_config)
            gen_config.log_image = partial(blank_log_image_function, gen_config)
            gen_config.output_ext = "mp4"

        # every ctrl file is a REFERENCE (never a first frame): images are
        # resized to the target's pixel area with their own aspect kept;
        # videos are dataset-style encoded into multi-frame latent blocks
        ref_images = []
        for path in (
            gen_config.ctrl_img,
            gen_config.ctrl_img_1,
            gen_config.ctrl_img_2,
            gen_config.ctrl_img_3,
        ):
            if path is None:
                continue
            if os.path.splitext(str(path))[1].lower() in packing_video_exts:
                ref_images.append(
                    self._encode_ref_video_for_sampling(str(path), gen_config)
                )
            else:
                img = Image.open(path).convert("RGB")
                if self._image_ref_video_frames():
                    ref_images.append(
                        self._encode_static_image_ref_for_sampling(img, gen_config)
                    )
                else:
                    ph, pw = self._reference_pixel_size(
                        img.size[0], img.size[1], gen_config.height, gen_config.width
                    )
                    if img.size != (pw, ph):
                        img = img.resize((pw, ph), Image.Resampling.LANCZOS)
                    ref_images.append(img)

        with_audio = bool(self.model_config.model_kwargs.get("sample_audio", True))

        result = pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_frames=gen_config.num_frames,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            ref_images=ref_images or None,
            with_audio=with_audio and is_video,
            # staged sampling: return the latents payload and let
            # decode_staged_samples own the decode phase
            decode=not self.staged_sampling,
        )
        if self.staged_sampling:
            return result
        if is_video:
            return result  # dict consumed by new_save_image_function
        return result[0]


class MinimaxH3FastModel(MinimaxH3Model):
    """FastH3 8-Step V2: FastVideo's DMD2-distilled 8-step MiniMax-H3, trained
    with VSA (Video Sparse Attention) at 80% sparsity and a video flow shift of
    10 (audio stays at 3). Text-to-video(+audio) only — no first-frame or
    reference conditioning.

    Weights come from ``FASTH3_REPO``. The DiT is its int8-ConvRot repack:
    the pruned comfy layout plus a ``blocks.N.attn.to_gate_compress`` linear
    per block. Attention runs
    the trained VSA policy — pooled 64-token (4,4,4) tile top-k block-sparse
    attention with the gated compression branch — via FlexAttention
    (src/vsa.py), in training and sampling alike. Text encoder and VAEs are
    the base model's files, repacked in the same repo.

    ``model_kwargs``:
      - ``vsa`` (default true): false runs dense attention with the gate
        branch off, matching FastVideo's dense LoRA-preview mode
      - ``vsa_sparsity`` (default 0.8, the checkpoint's trained policy)

    Sample with 8 steps (the distilled schedule) and guidance_scale 1.
    """

    arch = "minimax_h3_vsa"
    video_sigma_shift = 10.0
    comfy_repo = FASTH3_REPO
    # FastH3 samples on its trained ladder: [999, 874, ..., 250, 125] on the
    # shared 1000-step grid, each scheduler applying its own shift
    t1000_sample_ladder = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        kw = self.model_config.model_kwargs
        self.vsa_sparsity: Optional[float] = None
        if bool(kw.get("vsa", True)):
            self.vsa_sparsity = float(kw.get("vsa_sparsity", 0.8))

    def _default_partition(self) -> str:
        return "fasth3"

    def _partition_choices(self) -> tuple:
        return ("fasth3",)

    def _load_transformer(self) -> MiniMaxH3Transformer:
        transformer = super()._load_transformer()
        if not transformer.params.gate_compress:
            raise ValueError(
                "minimax_h3_vsa needs a VSA-trained checkpoint with "
                "blocks.N.attn.to_gate_compress weights (FastH3); this file "
                "has none. Use arch minimax_h3 for the base checkpoints."
            )
        transformer.vsa_sparsity = self.vsa_sparsity
        return transformer

    def _build_condition(
        self, batch: "DataLoaderBatchDTO", latent_shape, device, dtype
    ):
        # t2v only: no keyframe or reference conditioning
        return None, None, (), ()

    def get_base_model_version(self):
        return "minimax_h3_vsa"

    @property
    def text_embedding_space_version(self):
        # same Qwen3-VL presentation as the base model: share the embed cache
        return "minimax_h3"


class MinimaxH3FlashModel(MinimaxH3Model):
    """HyperFlow H3 Flash: Video Rebirth's few-step compressed MiniMax-H3
    (13.7B fl2va partition: blocks dropped, 102 low-rank factorized linears,
    180 INT8 convrot linears, two-time (t, r) conditioning, no CFG).

    Checkpoints are the ComfyUI-layout repack of VideoRebirthAI/
    hyperflow-h3-flash; the transformer loads through model_kwargs
    ``transformer_path``. Training samples whole deployment steps: the
    trainer noises at a grid sigma (see ``train_sigma_grid``) and
    ``_row_endpoints`` builds the endpoint column toward the next grid
    point, conditioning anchors keeping r = t. Sample with the checkpoint's
    own step count and guidance_scale 1 — in-training sample rounds are not
    wired for two-time models yet, so leave sampling off.

    model_kwargs:
      - transformer_path (required): the converted flash checkpoint
    """

    arch = "minimax_h3_flash"

    @classmethod
    def select_comfy_candidates(cls, component, candidates, model_kwargs):
        """The flash DiT lives in its own repo/subfolder (the tuple-keyed
        aitk_comfy_weight_names entry), so its candidate pool needs no
        filtering -- return None and let the dedicated entry resolve. The
        base fl2va/ref2va pools never see the flash weights."""
        return None

    def _resolve_transformer_path(self) -> str:
        """The flash DiT resolves from Video Rebirth's own repo/subfolder --
        the config's name_or_path stays the text-encoder/VAE source and
        never feeds the transformer lookup."""
        return MiniMaxH3Transformer.resolve_comfy_weights(
            FLASH_REPO,
            subfolder="fl2va_int8_convrot_comfyui",
            component="transformer",
            model_kwargs=self.model_config.model_kwargs,
            candidate_filter=self.select_comfy_candidates,
            hf_token=os.getenv("HF_TOKEN"),
            status_fn=self.print_and_status_update,
        )

    def _load_transformer(self) -> MiniMaxH3Transformer:
        transformer = super()._load_transformer()
        if transformer.params.hyperflow_gate is None:
            raise ValueError(
                "minimax_h3_flash needs a HyperFlow flash two-time checkpoint "
                "(hyperflow_gate in the file); this checkpoint is single-time. "
                "Use arch minimax_h3 for the base H3 partitions."
            )
        return transformer

    @property
    def train_sigma_grid(self):
        """Deployment sigma grid the trainer samples whole steps from (the
        transformer's params carry it; None before load or on other archs)."""
        params = getattr(self.model, "params", None)
        sigmas = getattr(params, "hyperflow_sigmas", None)
        if not sigmas:
            return None
        return torch.tensor(sigmas, dtype=torch.float32)

    def _row_endpoints(
        self,
        row_t: torch.Tensor,
        sigma_v: torch.Tensor,
        sigma_a: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        num_cond: int,
        num_cond_audio: int,
    ):
        grid = torch.tensor(
            self.model.params.hyperflow_sigmas,
            dtype=torch.float32,
            device=sigma_v.device,
        )
        # the endpoint is the next deployment sigma strictly below each row's
        # sigma: exact grid hits (deployment_grid sampling) step to the
        # following point, off-grid sigmas (sigmoid/continuous sampling) step
        # to the first point below -- the jump the model makes at inference
        # from that noise level
        k = (grid >= sigma_v.unsqueeze(1)).sum(dim=1).clamp(max=grid.shape[0] - 1)
        sigma_next = grid[k]
        sigma_a_next = remap_sigma(
            sigma_next, self.video_sigma_shift, packing.AUDIO_SIGMA_SHIFT
        )
        # generated video rows step toward the next grid sigma, generated
        # audio rows on the remapped audio schedule; conditioning anchors
        # keep r = t (the clone default)
        row_r = row_t.clone()
        row_r[:, video_indices[num_cond:]] = (1.0 - sigma_next).view(-1, 1)
        if audio_indices.shape[0] > num_cond_audio:
            row_r[:, audio_indices[num_cond_audio:]] = (1.0 - sigma_a_next).view(-1, 1)
        return row_r
