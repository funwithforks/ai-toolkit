"""Krea 2 (K2) for ai-toolkit.

Krea 2 is a single-stream MMDiT text-to-image model:
  - text encoder: Qwen3-VL-4B-Instruct (a stack of 12 hidden-state layers is fed
    in; ``src/text_encoder.py``),
  - autoencoder: the Qwen-Image VAE (f8, 16 latent channels, the same VAE the
    ``qwen_image`` arch uses),
  - denoiser: ``SingleStreamDiT`` (``src/mmdit.py``), which fuses the text layers
    with a small ``TextFusionTransformer`` and runs the packed [text | image]
    sequence through ``SingleStreamBlock`` layers.

Flow-matching convention matches ai-toolkit exactly (t=1 noise -> t=0 clean,
target = noise - clean), so ``get_noise_prediction`` does no time flip / negation.
"""

import math
import os
from typing import TYPE_CHECKING, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor
from safetensors.torch import load_file, save_file

import huggingface_hub
from huggingface_hub.errors import EntryNotFoundError
from toolkit.paths import MODELS_PATH
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen2TokenizerFast,
)
from optimum.quanto import freeze

from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
from toolkit.basic import flush
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.models.v2.vae.qwen_image import (
    QwenImageVAE,  # noqa: F401 - importing registers the qwen_image vae_id entry
)
from toolkit.models.v2.text_encoders.qwen3_vl import (
    Qwen3VLTextEncoder,
    patch_qwen_vl_patch_embed,
)
from toolkit.basic import flush
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.accelerator import unwrap_model
from toolkit.metadata import get_meta_for_safetensors
from toolkit.memory_management import MemoryManager

from .src.mmdit import (
    DoubleSharedModulation,
    SimpleModulation,
    SingleMMDiTConfig,
    SingleStreamDiT,
)
from .src.text_encoder import encode_krea_prompt, SELECT_LAYERS
from .src.pipeline import Krea2Pipeline, pad_text_features, predict_velocity

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO


# The reference "single_mmdit_large_wide" architecture (oss_raw / oss_turbo share it).
KREA2_MMDIT_CONFIG = dict(
    features=6144,
    tdim=256,
    txtdim=2560,
    heads=48,
    kvheads=12,
    multiplier=4,
    layers=28,
    patch=2,
    channels=16,
    txtheads=20,
    txtkvheads=20,
    txtlayers=12,
)

# Krea 2's mu schedule is exponential time-shifting whose mu is linearly
# interpolated in image-token count between (256-res -> 0.5) and (1280-res ->
# 1.15) -- exactly what CustomFlowMatchEulerDiscreteScheduler's dynamic shifting
# does, so we mirror those endpoints here for the training timestep distribution.
#   x1 = (256  // (8*2))**2 = 256
#   x2 = (1280 // (8*2))**2 = 6400
scheduler_config = {
    "base_image_seq_len": 256,
    "max_image_seq_len": 6400,
    "base_shift": 0.5,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": True,
    "time_shift_type": "exponential",
}

# Defaults; both overridable via model.model_kwargs. The TE's comfy
# single-file repack (fp8-scaled) is declared as candidates on
# Qwen3VLTextEncoder; the VAE's on QwenImageVAE (toolkit/models/v2/vae/
# qwen_image.py, the qwen_image vae_id entry). The raw repos remain
# available via the corresponding *_path model_kwargs.
QWEN3_VL_PATH = "Qwen/Qwen3-VL-4B-Instruct"

HF_TOKEN = os.getenv("HF_TOKEN", None)


def _load_mmdit_state_dict(name_or_path: str, device=None) -> dict:
    """Read the MMDiT weights from an already-resolved file (generic
    candidates door) or pick the lone safetensors out of a local dir.

    ``device``: when given, tensors stream straight onto it via the weight
    source (no cpu staging); None keeps the legacy cpu read. Hub fetching
    does not live here -- resolution is the candidates door's job.
    """
    from toolkit.util.weight_source import WeightSource

    if os.path.isdir(name_or_path):
        candidates = [f for f in os.listdir(name_or_path) if f.endswith(".safetensors")]
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Could not pick an MMDiT checkpoint in {name_or_path}: found "
                f"{candidates}. Set model.model_kwargs.transformer_path."
            )
        name_or_path = os.path.join(name_or_path, candidates[0])

    def _read() -> dict:
        if device is None:
            return load_file(name_or_path)
        return WeightSource.open(name_or_path).materialize(device)

    return _read()


class Krea2Model(PhasedLoadMixin, BaseModel):
    arch = "krea2"
    # the Qwen-Image VAE, owned by toolkit/models/v2/vae/qwen_image.py;
    # load/encode/decode all come from that entry
    vae_id = "qwen_image"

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
        self.target_lora_modules = ["SingleStreamDiT"]

        self.patch_size = KREA2_MMDIT_CONFIG["patch"]
        self.vae_scale_factor = 8  # Qwen-Image VAE is f8
        # Safety cap on prompt token length (truncation only); embeds are stored
        # per-sample at natural length and padded to the batch max at the model call.
        self.max_text_length = int(
            self.model_config.model_kwargs.get("max_text_length", 512)
        )
        # Qwen2TokenizerFast used to tokenize the assistant suffix (matches the
        # reference's separate processor pass).
        self.processor = None
        # Qwen3-VL AutoProcessor for encoding reference images into the prompt.
        self.vl_processor = None
        self.use_old_lokr_format = False

        # Optional reference-image (edit) conditioning, enabled with
        # model_kwargs.edit = true. Control images feed the model in two places:
        # through the Qwen3-VL encoder alongside the prompt (edit-plus style, so
        # the text embeddings see them) and as clean VAE latents appended to the
        # image sequence at t=0 (ComfyUI Kontext "index_timestep_zero"). Runs in
        # ComfyUI with the ComfyUI-Krea2-Ostris-Edit custom nodes. With edit off
        # (the default) all of it is skipped and this is the plain T2I model.
        self.is_edit = bool(self.model_config.model_kwargs.get("edit", False))
        self.encode_control_in_text_embeddings = self.is_edit
        self.has_multiple_control_images = self.is_edit
        # Reference images keep their own aspect/size (not resized to the target).
        self.use_raw_control_images = self.is_edit
        # edit mode vae-encodes the reference images at train time, so the
        # vae must stay resident even when all dataset latents are cached
        self.require_vae_during_training = self.is_edit
        # model_kwargs.kv_cache = true: train with an asymmetric attention mask
        # where the clean reference tokens attend only to each other (never to
        # text / noisy tokens). Their hidden states then depend only on the
        # refs + t=0 modulation, so at inference their per-layer K/V can be
        # computed once and reused across all denoising steps
        # (OminiControl2-style conditioning feature reuse). Off by default:
        # the base model was trained fully bidirectional, so a LoRA must be
        # trained with kv_cache enabled for kv-cached inference (the ComfyUI
        # node / hub pipeline kv_cache toggles) to work properly.
        self.kv_cache = bool(self.model_config.model_kwargs.get("kv_cache", False))
        # latent_output model_kwarg: staged sampling with no decode. Sampling
        # returns raw latents (fp32) and decode_staged_samples saves them as
        # a latent dataset (safetensors + txt sidecar); the vae never loads.
        self.staged_sampling = bool(
            self.model_config.model_kwargs.get("latent_output", False)
        )
        if self.staged_sampling and self.is_edit:
            raise ValueError(
                "latent_output (latent dataset generation) does not support "
                "edit/control models: reference latents require the vae."
            )
        # never decodes, so the per-sample allocator flush buys nothing and
        # costs a full cudaMalloc warm-up per sample; payloads accumulate on
        # gpu for the round (~1 MB per latent)
        self.staged_sample_flush = not self.staged_sampling

    @staticmethod
    def get_train_scheduler():
        return CustomFlowMatchEulerDiscreteScheduler(**scheduler_config)

    def get_bucket_divisibility(self):
        # 8 for the VAE downsample, 2 for the patch size.
        return self.vae_scale_factor * self.patch_size

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_transformer(self):
        dtype = self.torch_dtype
        self.print_and_status_update("Loading transformer (SingleStreamDiT)")

        mmdit_kwargs = dict(KREA2_MMDIT_CONFIG)
        mmdit_kwargs.update(self.model_config.model_kwargs.get("mmdit_config", {}))
        config = SingleMMDiTConfig(**mmdit_kwargs)

        self.print_and_status_update("  - fetching transformer weights")
        # generic comfy-candidates door: the convrot repack is the registered
        # candidate for Comfy-Org/Krea-2. Legacy checkpoint_filename still
        # works as a direct file override (mapped onto transformer_path).
        model_kwargs = self.model_config.model_kwargs
        if model_kwargs.get("checkpoint_filename") and not model_kwargs.get("transformer_path"):
            fname = model_kwargs["checkpoint_filename"]
            model_kwargs["transformer_path"] = (
                fname if os.path.isabs(fname) or os.path.exists(fname)
                else os.path.join(MODELS_PATH, fname)
            )
        # as-shipped mode streams straight onto the gpu (no cpu staging);
        # low_vram keeps the legacy cpu parking for the phased placement
        mmdit_device = None if self.model_config.low_vram else self.device_torch
        dit_path = self._resolve_comfy_file("transformer", SingleStreamDiT)
        state_dict = _load_mmdit_state_dict(dit_path, device=mmdit_device)
        self.print_and_status_update("  - loading transformer state dict")
        transformer = SingleStreamDiT.load_from_state_dict(
            state_dict, dtype, config=config
        )
        del state_dict
        # Blackwell training policy: dequant-free int8 STE backward is
        # the default on quantized linears (quality-validated on this
        # stack; ~3x faster upstream-gradient GEMMs that run on int8
        # tensor cores instead of dequantizing to bf16). Disable with
        # model_kwargs {int8_bwd: false}.
        # VRAM budget knob for the hybrid checkpoint schedule: 1 block in
        # every ckpt_stride stays resident (no recompute). Higher-res runs
        # have bigger block activations and want a smaller stride; lower the
        # number (or 0 = checkpoint nothing) if the step OOMs at the
        # resident block. Default 4 (KREA2_CKPT_STRIDE env still honoured).
        _st = self.model_config.model_kwargs.get("ckpt_stride", None)
        if _st is not None:
            transformer.ckpt_stride = int(_st)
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
        # fused CUTLASS int8 forward GEMM (comfy_kitchen): GEMM+dequant+bias
        # in one kernel instead of _int_mm + the triton epilogue. Opt-in
        # (model_kwargs int8_cutlass_gemm=true): not bitwise vs the _int_mm
        # path, so quality must be accepted on the latents; every other
        # model and the default here stay on _int_mm. The no-grad forward
        # falls back per launch when the kernel declines a shape.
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
                        f"  - int8 forward GEMM via fused CUTLASS on {n} "
                        f"quantized linears (set model_kwargs "
                        f"int8_cutlass_gemm=false for torch._int_mm)"
                    )
            else:
                from toolkit.util.convrot_quant import _cutlass_state

                self.print_and_status_update(
                    f"  - int8_cutlass_gemm requested but the CUTLASS kernel "
                    f"is unavailable ({_cutlass_state.get('why')}); staying "
                    f"on torch._int_mm"
                )
        # inference-only fast paths (no 256-pad, mask-free all-valid
        # attention): ulp-level numerics shift, so generation-only configs
        # opt in and training keeps the exact padded path
        if self.model_config.model_kwargs.get("fast_attention_paths", False):
            transformer.fast_attention_paths = True
        # fused rotate+hadamard+quant (one CTA per row, shared-memory
        # butterfly, per-row amax folded in): replaces the gemm rotate +
        # triton act-quant chain at ~1.6x. Opt-in (model_kwargs
        # int8_fused_rotate=true); composes with int8_cutlass_gemm (the
        # fused kernel feeds either GEMM engine). Falls back to the chain
        # per launch if the extension is missing.
        if self.model_config.model_kwargs.get("int8_fused_rotate", False):
            from toolkit.util.convrot_quant import _get_fused_rq_ext

            ext = _get_fused_rq_ext()
            if ext is not None and ext is not False:
                n = 0
                for m in transformer.modules():
                    if getattr(m, "cr8_qdata", None) is not None:
                        m.cr8_fused_rq = True
                        n += 1
                if n:
                    self.print_and_status_update(
                        f"  - int8 rotate+quant via the fused shared-memory "
                        f"butterfly enabled on {n} quantized linears "
                        f"(rows wider than the shared-memory budget fall "
                        f"back to the gemm rotate + act-quant chain per "
                        f"launch; set model_kwargs int8_fused_rotate=false "
                        f"for the chain everywhere)"
                    )
            else:
                self.print_and_status_update(
                    "  - int8_fused_rotate requested but the extension is "
                    "unavailable; staying on the gemm rotate + act-quant chain"
                )
        flush()
        return transformer

    def _load_text_encoder(self):
        dtype = self.torch_dtype
        # generic comfy-candidates door: the fp8-scaled repack is the
        # registered candidate for Comfy-Org/Krea-2, resolved like every
        # other component (override -> settings path -> download)
        te_path = self.model_config.model_kwargs.get(
            "text_encoder_path",
            self._resolve_comfy_file("text_encoder", Qwen3VLTextEncoder),
        )
        self.print_and_status_update(f"Loading Qwen3-VL text encoder from {te_path}")

        # the comfy door hands back a single .safetensors file: it carries
        # weights only. transformers treats a file name_or_path as a model
        # dir and parses the file itself as config json - multi-GB ram per
        # attempt - so tokenizer/processor load from the repo side unless
        # the override is a real directory
        tokenizer_src = te_path if os.path.isdir(te_path) else QWEN3_VL_PATH
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_src, max_length=self.max_text_length, token=HF_TOKEN
        )
        processor = Qwen2TokenizerFast.from_pretrained(
            tokenizer_src, max_length=self.max_text_length, token=HF_TOKEN
        )
        text_encoder = Qwen3VLTextEncoder.load_model(
            te_path,
            dtype=dtype,
            subfolder="",
            token=HF_TOKEN,
            # the hub repo supplies the model config for the single-file
            # comfy checkpoint (its own file carries no config json)
            config_path=QWEN3_VL_PATH,
            # stream the shards straight onto the gpu (no cpu staging) in
            # as-shipped mode; low_vram parks the encoder on cpu the old way
            aitk_device=None if self.model_config.low_vram else self.te_device_torch,
        )
        vl_processor = None
        if self.is_edit:
            # Edit mode: reference images are encoded into the text embeddings,
            # so the vision tower stays. Swap its Conv3d patch_embed for an
            # equivalent GEMM (bf16 Conv3d has no fast cuDNN kernel).
            vl_processor = AutoProcessor.from_pretrained(tokenizer_src, token=HF_TOKEN)
            patch_qwen_vl_patch_embed(text_encoder)
        else:
            # We only ever encode text, so the vision tower is dead weight -- drop it to
            # free VRAM and skip loading its (bf16-slow) Conv3d patch_embed onto the GPU.
            text_encoder.drop_vision_tower()
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        flush()
        return tokenizer, text_encoder, {'processor': processor, 'vl_processor': vl_processor}

    def load_training_adapter(self, transformer: SingleStreamDiT):
        self.print_and_status_update("Loading assistant LoRA")
        lora_path = self.model_config.assistant_lora_path
        if not os.path.exists(lora_path):
            # assume it is a hub path
            lora_splits = lora_path.split("/")
            if len(lora_splits) != 3:
                raise ValueError(
                    f"Assistant LoRA path {lora_path} is not a valid local path or hub path."
                )
            repo_id = "/".join(lora_splits[:2])
            filename = lora_splits[2]
            try:
                lora_path = huggingface_hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    token=HF_TOKEN,
                )
                # upgrade path to the local download
                self.model_config.assistant_lora_path = lora_path
            except Exception as e:
                raise ValueError(
                    f"Failed to download assistant LoRA from {lora_path}: {e}"
                )
        # load the adapter and merge it in. We will inference with a -1.0 multiplier so the adapter effects only work during training.
        lora_state_dict = load_file(lora_path)
        # detect the LoRA rank from the first down-projection weight.
        dim_key = next(k for k in lora_state_dict if k.endswith("lora_A.weight"))
        dim = int(lora_state_dict[dim_key].shape[0])

        new_sd = {}
        for key, value in lora_state_dict.items():
            new_key = key.replace("diffusion_model.", "transformer.")
            new_sd[new_key] = value
        lora_state_dict = new_sd

        network_config = {
            "type": "lora",
            "linear": dim,
            "linear_alpha": dim,
            "transformer_only": True,
        }

        network_config = NetworkConfig(**network_config)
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
        self.print_and_status_update("Merging in assistant LoRA")
        network.force_to(self.device_torch, dtype=self.torch_dtype)
        network._update_torch_multiplier()
        network.load_weights(lora_state_dict)

        network.merge_in(merge_weight=1.0)

        # mark it as not merged so inference ignores it.
        network.is_merged_in = False

        # add the assistant so sampler will activate it while sampling
        self.assistant_lora: LoRASpecialNetwork = network

        # deactivate lora during training
        self.assistant_lora.multiplier = -1.0
        self.assistant_lora.is_active = False

        # tell the model to invert assistant on inference since we want remove lora effects
        self.invert_assistant_lora = True
    
    def get_quantization_exclude_modules(self):
        # sensitive modules kept in full precision (fnmatch patterns on module
        # names within SingleStreamDiT):
        #   first             - patchified latent input projection
        #   tmlp* / tproj*    - timestep embedder + modulation projection; feed
        #                       every block's DoubleSharedModulation and LastLayer
        #   txtmlp*           - text feature -> model width projection
        #   txtfusion.projector - tiny (num_txt_layers -> 1) encoder-layer mixer
        #   last*             - final norm/modulated output projection
        return [
            "first",
            "tmlp*",
            "tproj*",
            "txtmlp*",
            "txtfusion.projector",
            "last*",
        ]

    display_name = "Krea 2"
    consumes_sample_settings = True
    # schedule shown when the job leaves sample.scheduler unset, and the
    # shift defaults for schedules that take one (grid math:
    # toolkit/samplers/sigma_grids.py)
    default_sample_schedule = "krea2_mu_shift"
    sample_schedule_defaults = {"simple": 1.15}

    def _transformer_pre_post_load(self, transformer):
        # load assistant lora if specified
        if self.model_config.assistant_lora_path is not None:
            self.load_training_adapter(transformer)
            # set qtype to be float8 if it is qfloat8
            if self.model_config.qtype == "qfloat8":
                self.model_config.qtype = "float8"

    def _build_pipeline(self):
        return Krea2Pipeline(self)

    # ------------------------------------------------------------------
    # Generation (training previews)
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return Krea2Pipeline(self)

    def generate_single_image(
        self,
        pipeline: Krea2Pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        sc = self.get_bucket_divisibility()
        gen_config.width = int(gen_config.width // sc * sc)
        gen_config.height = int(gen_config.height // sc * sc)

        # Reference image(s) -> clean VAE latents for the t=0 sequence tokens.
        # The Qwen3-VL side already saw them (baked into the prompt embeds).
        # ctrl_img_1 mirrors ctrl_img when unset, so use one or the other.
        ctrl_paths = []
        if self.is_edit:
            if gen_config.ctrl_img is not None:
                ctrl_paths.append(gen_config.ctrl_img)
            elif gen_config.ctrl_img_1 is not None:
                ctrl_paths.append(gen_config.ctrl_img_1)
            if gen_config.ctrl_img_2 is not None:
                ctrl_paths.append(gen_config.ctrl_img_2)
            if gen_config.ctrl_img_3 is not None:
                ctrl_paths.append(gen_config.ctrl_img_3)

        ref_latents = None
        if ctrl_paths:
            ctrl_tensors = [
                to_tensor(Image.open(path).convert("RGB")) for path in ctrl_paths
            ]
            target_pixels = gen_config.width * gen_config.height
            # one batch item (preview batch size is 1) -> List[List[(16, h, w)]]
            ref_latents = [
                self._encode_ref_latents(ctrl_tensors, target_pixels=target_pixels)
            ]
        
        # CFG is 0 normalized for this model
        guidance = max(0.0, gen_config.guidance_scale - 1.0)

        # latent datasets: draw the initial noise on-device. A cpu-generator
        # randn + h2d costs ~4-6 ms per sample at 4MP and this path generates
        # thousands; a device generator seeded from the recorded seed is
        # ~0.01 ms. (The seed lands in the safetensors metadata either way.)
        latents_in = gen_config.latents
        if latents_in is None and self.staged_sampling:
            g = torch.Generator(device=self.device_torch).manual_seed(
                gen_config.seed
            )
            latents_in = torch.randn(
                1,
                KREA2_MMDIT_CONFIG["channels"],
                gen_config.height // self.vae_scale_factor,
                gen_config.width // self.vae_scale_factor,
                device=self.device_torch,
                dtype=torch.float32,
                generator=g,
            )

        img = pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=guidance,
            latents=latents_in,
            generator=generator,
            ref_latents=ref_latents,
            return_latents=self.staged_sampling,
        )[0]
        return img

    def decode_staged_samples(self, staged_samples):
        """latent_output mode: the 'decode' pass saves the latents themselves.

        Each payload becomes a fp32 safetensors ``(16, h, w)`` latent whose
        metadata header carries the prompt, resolution, and inference
        parameters. The vae is never loaded. Writes land via tmp + atomic
        replace so a partially written latent is never visible.
        """
        from toolkit.metadata import get_meta_for_safetensors

        total = len(staged_samples)
        mkw = self.model_config.model_kwargs
        for gen_config, idx, payload in staged_samples:
            latent = payload.detach().to('cpu').float().squeeze(0)
            stem = os.path.splitext(
                gen_config.get_image_path(idx, total))[0]
            path = stem + '.safetensors'
            tmp_folder = os.path.join(gen_config.output_folder, '.tmp')
            os.makedirs(tmp_folder, exist_ok=True)
            meta = {
                'prompt': str(gen_config.prompt),
                'negative_prompt': str(gen_config.negative_prompt),
                'width': str(gen_config.width),
                'height': str(gen_config.height),
                'seed': str(gen_config.seed),
                'steps': str(gen_config.num_inference_steps),
                'guidance_scale': str(gen_config.guidance_scale),
                'arch': self.arch,
                'model': str(self.model_config.name_or_path),
                'vae_id': str(self.vae_id),
                'schedule_mu': str(mkw.get('schedule_mu', 'resolution_interpolated')),
                'latent_channels': str(latent.shape[0]),
            }
            save_file(
                {'latent': latent},
                os.path.join(tmp_folder, os.path.basename(path)),
                metadata=get_meta_for_safetensors(meta),
            )
            os.replace(os.path.join(tmp_folder, os.path.basename(path)), path)
            self._after_sample_image(idx, total)
    flush()

    # ------------------------------------------------------------------
    # Reference-image helpers
    # ------------------------------------------------------------------
    def _ref_target_pixels(self, target_pixels: Optional[int]) -> int:
        """Pixel budget each reference image is resized to fit within.

        - default: ``control_image_max_pixels`` model_kwarg (1 MP) -- a hard cap
          so raw, full-size control images don't blow up the token count / VRAM.
        - ``match_target_res`` model_kwarg: use the target generation area instead.
        """
        max_pixels = int(
            self.model_config.model_kwargs.get("control_image_max_pixels", 1024 * 1024)
        )
        if (
            self.model_config.model_kwargs.get("match_target_res", False)
            and target_pixels
        ):
            return int(target_pixels)
        return max_pixels

    def _encode_ref_latents(
        self, control_tensors, target_pixels: Optional[int] = None, cache_keys=None
    ) -> List[torch.Tensor]:
        """Encode ``[0, 1]`` reference image tensors to VAE latents.

        Returns a list of ``(16, h, w)`` latents (one per reference image). Each
        control image is resized so its area fits within the pixel budget (see
        ``_ref_target_pixels``) -- preserving aspect ratio -- then snapped so the
        latent grid is divisible by the patch size. ``control_tensors`` is a list
        of ``(C, H, W)`` or ``(1, C, H, W)`` tensors in ``[0, 1]``.

        ``cache_keys`` (optional, parallel to ``control_tensors``): file
        identity tuples from the dataset for deterministic controls. When given,
        the latent is computed once per file and kept in RAM, so a dataset
        reuses its references instead of re-encoding them every step.
        """
        sc = self.get_bucket_divisibility()  # 16: VAE(8) * patch(2)
        budget = self._ref_target_pixels(target_pixels)
        match = self.model_config.model_kwargs.get("match_target_res", False)

        if not hasattr(self, "_ref_latent_cache"):
            self._ref_latent_cache = {}
        # budget/match change the latent for the same file
        params = (budget, match)

        latents = []
        for i, img in enumerate(control_tensors):
            key = None
            if cache_keys is not None and i < len(cache_keys) and cache_keys[i] is not None:
                key = (cache_keys[i], params)
                hit = self._ref_latent_cache.get(key)
                if hit is not None:
                    latents.append(hit.to(self.device_torch, dtype=self.torch_dtype))
                    continue
            if img.dim() == 3:
                img = img.unsqueeze(0)
            img = img.to(self.device_torch, dtype=self.torch_dtype)

            h, w = img.shape[2], img.shape[3]
            # match_target_res: scale area *to* the budget; otherwise only scale
            # *down* when the image is larger than the budget.
            area = h * w
            if match or area > budget:
                ratio = h / w
                new_h = math.sqrt(budget * ratio)
                new_w = new_h / ratio
            else:
                new_h, new_w = float(h), float(w)

            # snap to a multiple of the bucket divisibility so the VAE latent grid
            # is patchifiable (the transformer rearranges 2x2 latent patches).
            new_h = max(sc, int(round(new_h / sc)) * sc)
            new_w = max(sc, int(round(new_w / sc)) * sc)
            if (new_h, new_w) != (h, w):
                img = F.interpolate(img, size=(new_h, new_w), mode="bilinear")

            # encode_images expects [-1, 1]; control tensors arrive in [0, 1].
            latent = self.encode_images(
                img * 2 - 1, device=self.device_torch, dtype=self.torch_dtype
            )
            latent = latent[0]  # drop batch dim -> (16, h, w)
            if key is not None:
                if len(self._ref_latent_cache) > 512:
                    self._ref_latent_cache.clear()
                self._ref_latent_cache[key] = latent.detach().to("cpu").clone()
            latents.append(latent)
        return latents

    def _batch_ref_latents_from_batch(
        self,
        batch: "DataLoaderBatchDTO",
        batch_size: int,
        target_pixels: Optional[int] = None,
    ) -> Optional[List[List[torch.Tensor]]]:
        """Build predict_velocity's ``ref_latents`` from a train batch."""
        control_list = batch.control_tensor_list
        if control_list is None and batch.control_tensor is not None:
            control_list = [batch.control_tensor[b : b + 1] for b in range(batch_size)]
        if control_list is None:
            return None
        if len(control_list) != batch_size:
            raise ValueError("Control tensor list length does not match batch size")
        # both collate paths order controls by file item, so item i of
        # file_items pairs with entry i of control_list
        item_keys = [
            getattr(fi, "control_cache_keys", None)
            for fi in (batch.file_items or [])
        ]
        if len(item_keys) != len(control_list):
            item_keys = [None] * len(control_list)
        return [
            self._encode_ref_latents(
                controls, target_pixels=target_pixels, cache_keys=keys
            )
            for controls, keys in zip(control_list, item_keys)
        ]

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 16, h, w)
        timestep: torch.Tensor,  # 0..1000 scale
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        # Clean reference latents from the batch's control images (if any); they
        # ride along in the sequence at t=0 and are never noised.
        ref_latents = None
        if batch is not None and self.is_edit:
            with torch.no_grad():
                _, _, lh, lw = latent_model_input.shape
                target_pixels = (lh * self.vae_scale_factor) * (
                    lw * self.vae_scale_factor
                )
                ref_latents = self._batch_ref_latents_from_batch(
                    batch, latent_model_input.shape[0], target_pixels=target_pixels
                )

        # toolkit timestep (0..1000, 1000 = pure noise) -> Krea flow time t in
        # [0, 1] with t=1 = pure noise. Same convention -> straight divide.
        t = timestep.to(self.device_torch, dtype=torch.float32) / 1000.0
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.shape[0] != latent_model_input.shape[0]:
            t = t.expand(latent_model_input.shape[0])

        context, text_mask = pad_text_features(
            text_embeddings.text_embeds, self.device_torch, self.torch_dtype
        )

        pred = predict_velocity(
            self.transformer,
            latent_model_input.to(self.device_torch, self.torch_dtype),
            t,
            context,
            text_mask,
            ref_latents=ref_latents,
            isolate_refs=self.kv_cache,
        )
        return pred

    def _prep_vlm_images(self, ctrl: List[torch.Tensor]) -> List[torch.Tensor]:
        """Resize reference images for the Qwen3-VL pass.

        Downscaled (aspect-preserved, never upscaled) to fit ``vlm_max_pixels``
        total area (384^2 by default, the boogu_image_edit / ComfyUI
        TextEncodeQwenImageEditPlus budget) -- the MLLM only needs a coarse
        understanding of the reference; high-res detail flows through the VAE
        ref latents.
        """
        target = int(self.model_config.model_kwargs.get("vlm_max_pixels", 384 * 384))
        images = []
        for img in ctrl:
            if img.dim() == 4:
                img = img[0]
            img = img.to(self.device_torch)
            h, w = img.shape[1], img.shape[2]
            scale = min(1.0, math.sqrt(target / (h * w)))
            nh, nw = max(round(h * scale), 28), max(round(w * scale), 28)
            if (nh, nw) != (h, w):
                img = (
                    F.interpolate(
                        img.unsqueeze(0).float(),
                        size=(nh, nw),
                        mode="bicubic",
                        antialias=True,
                    )
                    .squeeze(0)
                    .clamp(0, 1)
                )
            images.append(img.float())
        return images

    def get_prompt_embeds(self, prompt, control_images=None) -> AdvancedPromptEmbeds:
        if isinstance(prompt, str):
            prompt = [prompt]

        if self.text_encoder.device == torch.device("cpu"):
            self.text_encoder.to(self.device_torch)

        # Normalize control images to a per-prompt list (List[List[Tensor]]).
        # They arrive as a (B, C, H, W) batch tensor (control_tensor), a list of
        # per-sample lists (control_tensor_list), or a flat list of (1, C, H, W)
        # tensors for a single prompt (sampling / blank-embed caching).
        if control_images is not None:
            if isinstance(control_images, torch.Tensor):
                control_images = [
                    [control_images[i]] for i in range(control_images.shape[0])
                ]
            elif len(control_images) > 0 and not isinstance(control_images[0], list):
                control_images = [control_images]
            if len(control_images) == 1 and len(prompt) > 1:
                control_images = control_images * len(prompt)
            if len(control_images) != len(prompt):
                raise ValueError(
                    "Number of prompts must match number of control image sets"
                )
        else:
            control_images = [None] * len(prompt)

        # Encode each prompt at its natural length and store one (L, 12*2560)
        # tensor per batch item. The (L, 12, 2560) stack is flattened to 2D so the
        # toolkit's batching reads the list length (not the seq length) as the
        # batch size; predict_velocity restores the layer axis. Padding to the
        # batch max is deferred to the model call so caches stay small and any
        # prompts can share a batch.
        features_list = []
        for p, ctrl in zip(prompt, control_images):
            images = self._prep_vlm_images(ctrl) if ctrl is not None else None
            features = encode_krea_prompt(
                self.text_encoder,
                self.tokenizer,
                self.processor,
                p,
                max_length=self.max_text_length,
                select_layers=SELECT_LAYERS,
                images=images,
                vl_processor=self.vl_processor,
                dtype=self.torch_dtype,
            )
            # (L, n, d) -> (L, n*d)
            features = features.reshape(features.shape[0], -1)
            features_list.append(features.to(self.torch_dtype))

        return AdvancedPromptEmbeds(text_embeds=features_list)

    def get_loss_target(self, *args, **kwargs):
        # Flow-matching velocity target: noise - clean.
        noise = kwargs.get("noise")
        batch = kwargs.get("batch")
        return (noise - batch.latents).detach()

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    # ------------------------------------------------------------------
    # VAE (Qwen-Image encoder -- the qwen_image vae_id entry owns load /
    # encode / decode; tiled decode below low_vram thresholds opt-in)
    # ------------------------------------------------------------------
    vae_decode_tiled_on_low_vram = True
    # ------------------------------------------------------------------
    # Saving / bookkeeping
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        from toolkit.util.quantize import dequantize_if_quantized

        if not output_path.endswith(".safetensors"):
            output_path = output_path + ".safetensors"
        transformer: SingleStreamDiT = unwrap_model(self.model)
        state_dict = transformer.state_dict()
        save_dict = {}
        for k, v in state_dict.items():
            # dequantize any quantized (e.g. quanto/torchao) weights so we save plain full precision tensors
            save_dict[k] = (
                dequantize_if_quantized(v).clone().to("cpu", dtype=save_dtype)
            )
        meta = get_meta_for_safetensors(meta, name="krea2")
        save_file(save_dict, output_path, metadata=meta)

    def get_base_model_version(self):
        return "krea2"

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["blocks"]

    lora_keys_use_comfy_prefix = True

