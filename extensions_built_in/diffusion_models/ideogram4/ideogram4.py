import os
from typing import List, Optional

import torch
import yaml
from safetensors.torch import load_file, save_file

from toolkit.config_modules import GenerateImageConfig, ModelConfig, NetworkConfig
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.basic import flush
from toolkit.print import print_acc
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.ideogram_caption import digest_caption_string
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.accelerator import unwrap_model
from toolkit.metadata import get_meta_for_safetensors
from optimum.quanto import QTensor

import huggingface_hub
from huggingface_hub.errors import EntryNotFoundError
from transformers import AutoModel, AutoTokenizer

from .src.transformer import Ideogram4Config, Ideogram4Transformer2DModel
from toolkit.models.v2.vae.flux2_kl import AutoEncoder
from toolkit.models.v2.text_encoders.qwen3_vl import Qwen3VLModelEncoder
from toolkit.ragged import RaggedBatch, is_ragged
from .src.latent_layout import layout_from_file, layout_from_vae, resolve_vae_file
from .src.pipeline import (
    Ideogram4Pipeline,
    get_qwen3_vl_features,
    pad_text_features,
    predict_velocity,
)


scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

# Weight-only FP8 (e4m3) Linear weights carry a per-output-channel float32 scale
# saved alongside as ``<name>.weight_scale``. Folding it back gives bf16 weights.
FP8_SCALE_SUFFIX = ".weight_scale"

# The text encoder is frozen, stock Qwen3-VL-8B-Instruct.
QWEN3_VL_PATH = "Qwen/Qwen3-VL-8B-Instruct"

HF_TOKEN = os.getenv("HF_TOKEN", None)


def _dequantize_fp8_state_dict(
    state_dict: dict,
    dtype: torch.dtype,
    device: torch.device,
    low_vram: bool,
) -> dict:
    """Fold weight-only FP8 scales back into the weights, casting to ``dtype``.

    Linear weights stored as float8 with a sibling ``.weight_scale`` are
    reconstructed as ``weight_fp8.to(float32) * scale[:, None]``. Everything else
    is simply cast to ``dtype`` (non-floating tensors are left untouched). If the
    checkpoint isn't quantized this is just a dtype cast.

    The fold/cast runs on ``device`` (GPU is much faster than CPU). With
    ``low_vram=True`` each tensor is moved to ``device``, processed, then moved
    back to CPU so the whole bf16 model never sits on the GPU at once; otherwise
    the dequantized tensors are left on ``device`` ready to load.
    """
    work_device = torch.device(device)

    def _finish(t: torch.Tensor) -> torch.Tensor:
        return t.to("cpu") if low_vram else t

    num_fp8 = sum(1 for k in state_dict if k.endswith(FP8_SCALE_SUFFIX))
    if num_fp8 > 0:
        print_acc(f"    dequantizing {num_fp8} fp8 weights -> {dtype} on {work_device}")
    else:
        print_acc(f"    casting weights -> {dtype} on {work_device}")

    out = {}
    for key, tensor in state_dict.items():
        if key.endswith(FP8_SCALE_SUFFIX):
            continue
        scale_key = key + "_scale"
        if key.endswith(".weight") and scale_key in state_dict:
            w = tensor.to(work_device, torch.float32)
            scale = state_dict[scale_key].to(work_device, torch.float32)
            out[key] = _finish((w * scale.unsqueeze(1)).to(dtype))
        elif tensor.is_floating_point():
            out[key] = _finish(tensor.to(work_device, dtype))
        else:
            out[key] = tensor
    return out


def _load_component_state_dict(base: str, subfolder: str, basename: str) -> dict:
    """Load a component's weights whether local or on the hub, sharded or single."""
    index_name = f"{basename}.safetensors.index.json"
    single_name = f"{basename}.safetensors"

    # Local directory layout: <base>/<subfolder>/<file>
    local_dir = os.path.join(base, subfolder)
    if os.path.isdir(local_dir):
        index_path = os.path.join(local_dir, index_name)
        if os.path.exists(index_path):
            return _load_sharded(local_dir, index_path, is_local=True)
        return load_file(os.path.join(local_dir, single_name))

    # Hub repo layout: <subfolder>/<file>
    prefix = f"{subfolder}/" if subfolder else ""
    try:
        index_path = huggingface_hub.hf_hub_download(
            repo_id=base, filename=f"{prefix}{index_name}", token=HF_TOKEN
        )
        return _load_sharded(base, index_path, is_local=False, prefix=prefix)
    except EntryNotFoundError:
        single_path = huggingface_hub.hf_hub_download(
            repo_id=base, filename=f"{prefix}{single_name}", token=HF_TOKEN
        )
        return load_file(single_path)


def _load_sharded(base, index_path, is_local, prefix="") -> dict:
    import json

    with open(index_path) as f:
        index = json.load(f)
    shard_files = sorted(set(index["weight_map"].values()))
    state_dict = {}
    num_shards = len(shard_files)
    for i, shard in enumerate(shard_files):
        if is_local:
            shard_path = os.path.join(base, shard)
        else:
            print_acc(f"    downloading shard {i + 1}/{num_shards}: {shard}")
            shard_path = huggingface_hub.hf_hub_download(
                repo_id=base, filename=f"{prefix}{shard}", token=HF_TOKEN
            )
        print_acc(f"    loading shard {i + 1}/{num_shards}: {shard}")
        state_dict.update(load_file(shard_path))
    return state_dict


class Ideogram4Model(PhasedLoadMixin, BaseModel):
    arch = "ideogram4"
    display_name = "Ideogram4"
    # the vae is owned by its id, not by this class: PhasedLoadMixin.load_vae
    # dispatches through the registered "flux2" entry (flux2_kl.py) -- the
    # same physical vae the flux2 family trains on, so one cache serves all
    # of them. The DiT consumes a different channel packing + normalization
    # of that vae's latents; the conversion lives in src/latent_layout.py
    # and runs at the noising/target/decode boundaries (see below), never on
    # the cache path.
    vae_id = "flux2"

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
        self.use_old_lokr_format = False
        self.is_flow_matching = True
        self.is_transformer = True
        self.target_lora_modules = ["Ideogram4Transformer2DModel"]

        self.patch_size = 2
        self.vae_scale_factor = 8
        # Safety cap on caption token length (truncation only). Captions are stored
        # per-sample at their natural length and padded to the batch max at the
        # model call, so this is just an upper bound for very long JSON prompts.
        self.max_text_length = int(
            self.model_config.model_kwargs.get("max_text_length", 3072)
        )
        self.mask_token_strip = bool(
            self.model_config.model_kwargs.get("mask_token_strip", False)
        )
        self.mask_token_loss = bool(
            self.model_config.model_kwargs.get("mask_token_loss", False)
        )
        self.token_strip_threshold = float(
            self.model_config.model_kwargs.get("mask_token_threshold", 0.5)
        )
        self.token_strip_cache_id = (
            f"{self.arch}_strip_v1".replace(".", "_")
            if self.mask_token_strip else None
        )

        # Optional LoRA that is only switched on during the unconditional (negative)
        # CFG pass. Loaded from model_config.unconditional_lora_path if set; stays
        # inactive everywhere else (training, conditional pass).
        self.unconditional_lora: Optional[LoRASpecialNetwork] = None
        # the sampler is asymmetric CFG (image-only uncond): negative prompt
        # embeds are ignored at generation, so phase 2 must not cache them
        self.uses_negative_prompt_embeds = False

    @property
    def text_embedding_space_version(self):
        # we changed the embeddings. invalidate cache.
        return self.arch + "_te_v2"

    @staticmethod
    def get_train_scheduler():
        return CustomFlowMatchEulerDiscreteScheduler(**scheduler_config)

    def get_bucket_divisibility(self):
        # 8 for the VAE downsample, 2 for the patch size.
        return self.vae_scale_factor * self.patch_size

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_text_encoder(self):
        dtype = self.torch_dtype
        # The text encoder is frozen, stock Qwen3-VL-8B-Instruct. The ideogram repo
        # only ships an fp8 copy of it, so load the public bf16 model directly --
        # faster and higher precision than dequantizing the fp8 weights.
        te_path = self.model_config.model_kwargs.get("text_encoder_path", QWEN3_VL_PATH)
        self.print_and_status_update(f"Loading Qwen3-VL text encoder from {te_path}")

        tokenizer = AutoTokenizer.from_pretrained(te_path, token=HF_TOKEN)
        text_encoder = Qwen3VLModelEncoder.load_model(
            te_path, dtype=dtype, subfolder="", token=HF_TOKEN
        )
        flush()

        text_encoder.eval()
        text_encoder.requires_grad_(False)
        return tokenizer, text_encoder, {}

    def _load_transformer(self):
        base = self.model_config.name_or_path
        dtype = self.torch_dtype
        self.print_and_status_update("Loading transformer")

        transformer_config = Ideogram4Config()
        self.print_and_status_update("  - fetching transformer weights")
        state_dict = _load_component_state_dict(
            base, "transformer", "diffusion_pytorch_model"
        )
        self.print_and_status_update("  - dequantizing transformer weights")
        state_dict = _dequantize_fp8_state_dict(
            state_dict, dtype, self.device_torch, self.model_config.low_vram
        )
        self.print_and_status_update("  - loading transformer state dict")
        transformer = Ideogram4Transformer2DModel.load_from_state_dict(
            state_dict, dtype, config=transformer_config
        )
        del state_dict
        flush()

        # inv_freq is a non-persistent buffer absent from the checkpoint; rebuild
        # it now that the module is off the meta device.
        head_dim = transformer_config.emb_dim // transformer_config.num_heads
        inv_freq = 1.0 / (
            transformer_config.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        transformer.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
        return transformer

    def load_unconditional_lora(self, transformer: Ideogram4Transformer2DModel):
        """Load the unconditional-pass LoRA and leave it applied but inactive.

        The adapter is wired into the transformer via ``apply_to`` (no merge) so
        the pipeline can flip ``is_active`` on for the unconditional CFG pass only.
        It never affects the conditional pass or training, where it stays inactive.
        """
        lora_path = self.model_config.unconditional_lora_path
        self.print_and_status_update(f"Loading unconditional LoRA from {lora_path}")

        if not os.path.exists(lora_path):
            # assume it is a "repo/owner/filename.safetensors" hub path
            lora_splits = lora_path.split("/")
            if len(lora_splits) != 3:
                raise ValueError(
                    f"Unconditional LoRA path {lora_path} is not a valid local path "
                    "or hub path."
                )
            repo_id = "/".join(lora_splits[:2])
            filename = lora_splits[2]
            try:
                lora_path = huggingface_hub.hf_hub_download(
                    repo_id=repo_id, filename=filename, token=HF_TOKEN
                )
                self.model_config.unconditional_lora_path = lora_path
            except Exception as e:
                raise ValueError(
                    f"Failed to download unconditional LoRA from {lora_path}: {e}"
                )

        # Detect the LoRA rank from the first down-projection weight in the file.
        lora_state_dict = load_file(lora_path)
        lora_dim = None
        for key, value in lora_state_dict.items():
            if key.endswith("lora_A.weight") or key.endswith("lora_down.weight"):
                lora_dim = int(value.shape[0])
                break
        if lora_dim is None:
            raise ValueError(
                f"Could not determine LoRA rank from {lora_path}: no lora_A/lora_down "
                "weights found."
            )

        # transformer_only=False so every nn.Linear in the model is targeted (not
        # just the transformer blocks) -- the extraction script factors all linears,
        # so the adapter must wrap all of them to load every key.
        network_config = NetworkConfig(
            type="lora",
            linear=lora_dim,
            linear_alpha=lora_dim,
            transformer_only=False,
        )
        network = LoRASpecialNetwork(
            text_encoder=None,
            unet=transformer,
            lora_dim=lora_dim,
            multiplier=1.0,
            alpha=lora_dim,
            # train_unet just gates module creation here; the network is applied,
            # kept inactive, and never trained (the pipeline only toggles is_active).
            train_unet=True,
            train_text_encoder=False,
            network_config=network_config,
            network_type="lora",
            transformer_only=False,
            is_transformer=True,
            target_lin_modules=self.target_lora_modules,
            # base_model_ref lets load_weights run convert_lora_weights_before_load
            # so saved "diffusion_model." keys map back to "transformer.".
            base_model=self,
        )
        network.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
        network.force_to(self.device_torch, dtype=self.torch_dtype)
        network._update_torch_multiplier()
        network.load_weights(lora_path)
        network.eval()

        # Inactive by default; the pipeline flips this on only for the uncond pass.
        network.is_active = False
        self.unconditional_lora = network
        self.print_and_status_update("Unconditional LoRA loaded (inactive)")

    def _build_pipeline(self):
        return Ideogram4Pipeline(self)

    def _post_model_load(self):
        # Behavior note: this adapter is loaded here (the all-at-once load
        # used by inference/generation) and NOT during the phased training
        # startup. Training configs that set unconditional_lora_path
        # previously attached it during training, where it sat inactive,
        # cost wrapper memory, and its tensors appeared in the transformer
        # state dict (leak risk in fine-tune saves); under the phased load
        # they now train without it.
        # TODO: confirm this adapter is inference-only by design. If
        # training is meant to use it, it should load at the end of
        # load_transformer() with the same guard, and save_model() must
        # exclude its keys.
        if self.model_config.unconditional_lora_path is not None:
            self.load_unconditional_lora(self.model)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return Ideogram4Pipeline(self)

    def generate_single_image(
        self,
        pipeline: Ideogram4Pipeline,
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

        img = pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
        )[0]
        return img

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    def build_stripped_token_artifact(self, latent, mask_tensor, threshold):
        """latent: (128, gh, gw) cache layout; mask_tensor: (1, H, W) soft
        mask in the same bucket geometry. Returns the kept tokens in cache
        layout, their row-major grid indices and their soft mask weights."""
        if latent.ndim != 3:
            raise ValueError(f"expected 3-D cached latent, got {tuple(latent.shape)}")
        channels, gh, gw = latent.shape
        mask = mask_tensor.float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        pooled_max = torch.nn.functional.adaptive_max_pool2d(mask, (gh, gw))[0, 0]
        pooled_avg = torch.nn.functional.adaptive_avg_pool2d(mask, (gh, gw))[0, 0]
        keep = pooled_max > float(threshold)
        if not keep.any():
            keep.reshape(-1)[int(pooled_max.reshape(-1).argmax())] = True
        indices = keep.reshape(-1).nonzero(as_tuple=False).reshape(-1).long()
        tokens = latent.permute(1, 2, 0).reshape(gh * gw, channels)[indices].contiguous()
        weights = pooled_avg.reshape(-1)[indices].float()
        return {
            "tokens": tokens.cpu(),
            "indices": indices.cpu(),
            "weights": weights.cpu(),
            "grid": (int(gh), int(gw)),
        }

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 128, gh, gw)
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: AdvancedPromptEmbeds,
        batch=None,
        **kwargs,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)

        t01 = timestep.to(self.device_torch, dtype=torch.float32) / 1000.0
        if t01.dim() == 0:
            t01 = t01.unsqueeze(0)
        if t01.shape[0] != latent_model_input.shape[0]:
            t01 = t01.expand(latent_model_input.shape[0])

        # Pad the per-sample caption features to the batch max here.
        llm_features, text_mask = pad_text_features(
            text_embeddings.text_embeds, self.device_torch, self.torch_dtype
        )

        pred = predict_velocity(
            self.transformer,
            latent_model_input.to(self.device_torch),
            t01,
            llm_features,
            text_mask,
            image_token_indices=(
                getattr(batch, "stripped_token_indices", None)
                if batch is not None else None
            ),
            image_token_grid=(
                getattr(batch, "stripped_token_grid", None)
                if batch is not None else None
            ),
        )
        return pred

    def get_prompt_embeds(self, prompt) -> AdvancedPromptEmbeds:
        if isinstance(prompt, str):
            prompt = [prompt]

        if self.text_encoder.device == torch.device("cpu"):
            self.text_encoder.to(self.device_torch)
        device = self.text_encoder.device

        # Encode each caption at its natural length (no cross-sample padding) and
        # store one feature tensor per batch item. Padding to a common length is
        # deferred to the model call, so caching a prompt only stores its real
        # length -- important for the long structured (JSON) captions.
        features_list = []
        for p in prompt:
            # Digest the prompt: migrate any old-format Ideogram caption into the
            # current schema and serialize it compact (the form the renderer wants).
            # Plain-text prompts pass straight through unchanged.
            p = digest_caption_string(p)
            messages = [{"role": "user", "content": [{"type": "text", "text": p}]}]
            text = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            ids = self.tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_text_length,
            )["input_ids"]
            if len(ids) == 0:
                ids = [self.tokenizer.eos_token_id or 0]

            token_ids = torch.tensor([ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(token_ids)
            pos_2d = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0).to(torch.long)

            features = get_qwen3_vl_features(
                self.text_encoder, token_ids, attention_mask, pos_2d
            )  # (1, Lt, D)
            features_list.append(features[0].to(self.torch_dtype))

        return AdvancedPromptEmbeds(text_embeds=features_list)

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    # ------------------------------------------------------------------
    # latent layout: the shared flux2 cache vs the DiT's packing
    # ------------------------------------------------------------------

    def _latent_layout(self):
        """The exact affine between the cache form and the DiT's, derived
        once from the vae's own running stats: the resident module's
        buffers when it is loaded (parked counts -- buffers are readable
        wherever it sits), otherwise a header read of the resolved file,
        which is the warm-run path where the vae never loads."""
        layout = self.__dict__.get("_latent_layout_obj")
        if layout is None:
            if self.vae is not None and hasattr(self.vae, "bn"):
                layout = layout_from_vae(self.vae, self.device_torch)
            else:
                layout = layout_from_file(
                    resolve_vae_file(self), self.device_torch
                )
            self._latent_layout_obj = layout
        return layout

    def _to_train_layout(self, z):
        if is_ragged(z):
            return RaggedBatch([self._latent_layout().to_train(item) for item in z])
        return self._latent_layout().to_train(z)

    def _from_train_layout(self, z):
        if is_ragged(z):
            return RaggedBatch([self._latent_layout().to_cache(item) for item in z])
        return self._latent_layout().to_cache(z)

    def add_noise(self, original_samples, noise, timesteps, **kwargs):
        """The cache holds the canonical flux2 form; noising must happen in
        the DiT's layout with the caller's N(0, I) noise -- an affine-mapped
        noise component is not N(0, I), and that is a distribution the DiT
        never saw. The noise itself passes through untouched: iid is
        layout-agnostic, and get_loss_target below uses the same tensor."""
        return super().add_noise(
            self._to_train_layout(original_samples), noise, timesteps, **kwargs
        )

    def get_loss_target(self, *args, **kwargs):
        noise = kwargs.get("noise")
        batch = kwargs.get("batch")
        # the prediction lives in the DiT's layout; the target's latent term
        # must be converted to match. The noise term is already iid.
        return (noise - self._to_train_layout(batch.latents)).detach()

    def decode_latents(self, latents: torch.Tensor, device=None, dtype=None):
        """Sampling and validation hand back DiT-layout latents; the vae
        decodes the canonical form."""
        return super().decode_latents(
            self._from_train_layout(latents), device=device, dtype=dtype
        )

    # ------------------------------------------------------------------
    # Saving / misc
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        if not output_path.endswith(".safetensors"):
            output_path = output_path + ".safetensors"
        transformer: Ideogram4Transformer2DModel = unwrap_model(self.model)
        state_dict = transformer.state_dict()
        save_dict = {}
        for k, v in state_dict.items():
            if isinstance(v, QTensor):
                v = v.dequantize()
            save_dict[k] = v.clone().to("cpu", dtype=save_dtype)
        meta = get_meta_for_safetensors(meta, name=self.get_base_model_version())
        save_file(save_dict, output_path, metadata=meta)

    def get_base_model_version(self):
        return "ideogram4"

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["layers"]

    lora_keys_use_comfy_prefix = True

