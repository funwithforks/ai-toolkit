"""Ideogram 4.6: the Ideogram 4 backbone plus reference-image conditioning.

One model for text to image and editing: it edits when the dataset (or the
sample) has control images and is plain text to image when it does not.

Every load runs through the phased-loading contract (PhasedLoadMixin hooks +
the comfy-candidates door + the component loaders' WeightSource streaming);
no upstream fetch code is used. The text projection (llm_cond_norm +
llm_cond_proj) lives in the transformer checkpoint but is consumed only at
embed-cache build time in phase 2 -- the DiT trains and samples on its
projected output, cached through the standard embed caches (the model-owned
phase-2 component pattern, see docs/guide/phased-loading--component-phases.md
"Model-owned phase components"). Reference images ride the phase-1 control
reference sidecar under this model's own cache identity.
"""

import math
import os
from typing import TYPE_CHECKING, List

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.models.v2.text_encoders.qwen3_vl import Qwen3VLModelEncoder
from toolkit.print import print_acc

from .ideogram4 import HF_TOKEN, QWEN3_VL_PATH, Ideogram4Model
from .src.pipeline import pad_text_features, predict_velocity
from .src.pipeline46 import (
    MAX_REFERENCE_TOKENS,
    REFERENCE_PIXELS,
    Ideogram46Pipeline,
    patchify_reference_latents,
    prepare_reference_image,
)
from .src.transformer import (
    Ideogram4RMSNorm,
    Ideogram4Transformer2DModel,
    SOL3_MIN_TOKENS,
)

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO


class Ideogram46Model(Ideogram4Model):
    arch = "ideogram4.6"
    display_name = "Ideogram 4.6"

    # target latents ride the shared flux2 cache (inherited vae_id = "flux2").
    # References are cached PAST the vae (encode + patchify into 512-dim
    # tokens), so their sidecars carry this model's own cache identity --
    # never the flux2 id (second-identity pattern of audio_vae_id).
    control_reference_cache_id = "ideogram4.6_refs"
    supports_control_latent_cache = True

    # the sampler consumes negative prompt embeds when a sample runs
    # guidance_scale > 1 (unlike ideogram4, whose sampler is image-only uncond)
    uses_negative_prompt_embeds = True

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
        self.max_text_length = int(
            self.model_config.model_kwargs.get("max_text_length", 2048)
        )
        # references keep their own size/aspect and arrive as a list per sample
        self.has_multiple_control_images = True
        self.use_raw_control_images = True
        # trailing generation-prompt token count; derived from the tokenizer
        # at TE load (never a literal), this many features are trimmed for
        # samples that carry references
        self.generation_prompt_length = 3
        # model-owned phase-2 component: the transformer's text projection,
        # streamed from the checkpoint only while embeds are produced
        self._llm_cond = None

    # ------------------------------------------------------------------
    # Loading -- all three legs run through PhasedLoadMixin; the door
    # resolves files, the component loaders stream weights.
    # ------------------------------------------------------------------
    def _rank_qtype(self, te: bool = False):
        # the shipped-variant preference the door ranks by: mirrors
        # component_load_kwargs' policy (qtype only when the matching
        # quantize flag is set; otherwise the precision-agnostic ranking)
        mc = self.model_config
        if te:
            return mc.qtype_te if mc.quantize_te else None
        return mc.qtype if mc.quantize else None

    def load_training_adapter(self, transformer: Ideogram4Transformer2DModel):
        """Attach the assistant LoRA (V4_6_TURBO_12 training adapter) as a
        LIVE network: active during training, deactivated by the sampler,
        never merged -- the shipped transformer weights are pre-quantized
        int8 and a merge would resample every scale. H3's rail: resolved
        local -> MODELS_PATH/loras recursive -> 3-part hub path; attached
        with is_ara so the MemoryManager can move it under quantization."""
        from safetensors.torch import load_file

        from toolkit.config_modules import NetworkConfig
        from toolkit.lora_special import LoRASpecialNetwork
        from toolkit.models.v2.resolver import find_file_recursive
        from toolkit.paths import MODELS_PATH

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

        lora_state_dict = load_file(lora_path)
        dim_key = next(
            k
            for k in lora_state_dict
            if k.endswith("lora_A.weight") or k.endswith("lora_down.weight")
        )
        dim = int(lora_state_dict[dim_key].shape[0])
        print(f"Assistant LoRA: {lora_path} (rank {dim})")
        # comfy diffusion_model.* keys -> transformer.* (inherited converter)
        lora_state_dict = self.convert_lora_weights_before_load(lora_state_dict)
        # blocks only, unless the file also adapts layers outside them
        transformer_only = all(
            key.startswith("transformer.layers.") for key in lora_state_dict
        )

        network_config = NetworkConfig(
            type="lora",
            linear=dim,
            linear_alpha=dim,
            transformer_only=transformer_only,
        )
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

        self.assistant_lora = network
        self.assistant_lora.multiplier = 1.0
        self.assistant_lora.is_active = True
        self.invert_assistant_lora = False

    def _load_transformer(self) -> Ideogram4Transformer2DModel:
        self.print_and_status_update("Loading transformer")
        dit_path = self._resolve_comfy_file(
            "transformer", Ideogram4Transformer2DModel, qtype=self._rank_qtype()
        )
        # the mixin loader derives depth/widths/ref path from the checkpoint
        # (aitk_config_from_state_dict), folds the diffusers qkv layout, and
        # drops llm_cond_norm/llm_cond_proj for a reference-path checkpoint:
        # this rail consumes only projected features (embed caches carry the
        # projection output). quantize/offload/placement run afterwards in
        # PhasedLoadMixin.load_transformer per model_config (assistant LoRA
        # rides the standard accuracy_recovery_adapter qtype|path policy).
        transformer = Ideogram4Transformer2DModel.load_model(
            dit_path,
            dtype=self.torch_dtype,
            aitk_device=None if self.model_config.low_vram else self.device_torch,
        )
        # inv_freq is a non-persistent buffer absent from the checkpoint;
        # rebuild it now that the module is off the meta device.
        cfg = transformer.config
        head_dim = cfg.emb_dim // cfg.num_heads
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        transformer.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
        if self.model_config.assistant_lora_path is not None:
            # live assistant on the loaded (pre-quantized) DiT, before the
            # standard post-load policy touches it -- H3's call point
            self.load_training_adapter(transformer)
        # Blackwell training policy on the shipped convrot linears, the
        # krea2/H3 per-model block: dequant-free int8 STE input-gradient
        # backward (the dx GEMM rides the int8 tensor cores instead of
        # materializing a bf16 dequantized weight). Default ON: paired
        # 60-step runs at the production bucket measured 2045.6 vs 1833.3
        # ms/step (+11.6%) with matching loss. The tl.dot lora-fold epilogue
        # stays default OFF here: with it enabled the run died at step 18
        # with SIGBUS inside the kernel and it showed no speed gain, so the
        # H3 verdict does not transfer to this model's shapes.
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
        if self.model_config.model_kwargs.get("int8_epi_dot", False):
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
        # attention rail: the packed flash varlen kernels carry the
        # block-diagonal segment structure through cu_seqlens; the masked
        # SDPA path lands on sm80 mem-efficient kernels at this model's
        # head shape. model_kwargs attention_backend selects; "native"
        # restores the masked path.
        backend = str(
            self.model_config.model_kwargs.get("attention_backend", "varlen")
        ).lower()
        transformer.set_attention_backend(backend)
        # sol3 sampling overlay: no-grad forwards above the measured token
        # gate route through the sparse joint walk; training keeps the rail
        # above. The gate and launch policy are the ideogram bench table
        # (probe_i46_sol3/bench_fwd.py: 1.97x at 4k, 3.3x+ at 16k+).
        if self.model_config.model_kwargs.get("sol3_attn", False):
            transformer.sol3_sampling = True
            transformer.sol3_fp8 = bool(
                self.model_config.model_kwargs.get("sol3_fp8", False)
            )
            self.print_and_status_update(
                "  - sol3 sparse sampling overlay enabled (no-grad forwards "
                f"with T >= {SOL3_MIN_TOKENS}; every other context raises; "
                "set model_kwargs sol3_attn=false for the dense varlen rail)"
            )
            if transformer.sol3_fp8:
                self.print_and_status_update(
                    "  - sol3 walk keys/values in fp8e4nv (per-channel; "
                    "model_kwargs sol3_fp8=false keeps bf16)"
                )
        return transformer

    def _load_text_encoder(self):
        # door-resolved comfy repack; the tokenizer/processor side comes from
        # the hub repo (the single file carries weights only) -- the krea2 rail
        te_path = self.model_config.model_kwargs.get("text_encoder_path") or (
            self._resolve_comfy_file(
                "text_encoder", Qwen3VLModelEncoder, qtype=self._rank_qtype(te=True)
            )
        )
        self.print_and_status_update(f"Loading Qwen3-VL text encoder from {te_path}")
        tokenizer_src = te_path if os.path.isdir(te_path) else QWEN3_VL_PATH
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_src, max_length=self.max_text_length, token=HF_TOKEN
        )
        text_encoder = Qwen3VLModelEncoder.load_model(
            te_path,
            dtype=self.torch_dtype,
            subfolder="",
            token=HF_TOKEN,
            config_path=QWEN3_VL_PATH,
        )
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        # generation-prompt trim length, derived: the tokens
        # add_generation_prompt appends to an otherwise identical render
        probe = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]
        without = tokenizer(
            tokenizer.apply_chat_template(
                probe, add_generation_prompt=False, tokenize=False
            ),
            add_special_tokens=False,
        )["input_ids"]
        with_gp = tokenizer(
            tokenizer.apply_chat_template(
                probe, add_generation_prompt=True, tokenize=False
            ),
            add_special_tokens=False,
        )["input_ids"]
        self.generation_prompt_length = max(0, len(with_gp) - len(without))
        return tokenizer, text_encoder, {}

    def _build_pipeline(self):
        return Ideogram46Pipeline(self)

    # ------------------------------------------------------------------
    # model-owned phase-2 component: the text projection (A2 rail).
    # Loaded on first use with a printed reason, freed at the phase
    # boundary; the transformer itself never builds or loads these tensors.
    # ------------------------------------------------------------------
    def _ensure_llm_cond(self, reason: str):
        if self._llm_cond is not None:
            return self._llm_cond
        from torch import nn

        from toolkit.util.weight_source import WeightSource

        self.print_and_status_update(f"Loading text projection - {reason}")
        dit_path = self._resolve_comfy_file(
            "transformer", Ideogram4Transformer2DModel, qtype=self._rank_qtype()
        )
        src = WeightSource.open(dit_path)
        out_dim, in_dim = src.tensor_meta("llm_cond_proj.weight").shape
        norm = Ideogram4RMSNorm(in_dim, eps=1e-6)
        proj = nn.Linear(in_dim, out_dim, bias=True)
        norm.weight.data.copy_(src.get("llm_cond_norm.weight", "cpu").float())
        w = src.get("llm_cond_proj.weight", "cpu")
        scale_key = "llm_cond_proj.weight_scale"
        if scale_key in src.keys():
            # shipped int8 (comfy convrot): fold the per-row scale exactly as
            # the component loader would; the projection runs at load dtype
            scale = src.get(scale_key, "cpu").float()
            w = (w.to(torch.float32) * scale.unsqueeze(1)).to(self.torch_dtype)
        else:
            w = w.to(self.torch_dtype)
        proj.weight.data.copy_(w)
        if "llm_cond_proj.bias" in src.keys():
            proj.bias.data.copy_(src.get("llm_cond_proj.bias", "cpu").to(self.torch_dtype))
        norm = norm.to(self.device_torch, self.torch_dtype).eval()
        proj = proj.to(self.device_torch, self.torch_dtype).eval()
        for p in norm.parameters():
            p.requires_grad_(False)
        for p in proj.parameters():
            p.requires_grad_(False)
        self._llm_cond = (norm, proj)
        return self._llm_cond

    def release_encode_phase_components(self):
        # end of the embedding phase: the DiT consumes only the projected
        # caches; the projection module is done until the next cold cache.
        if self._llm_cond is None:
            return super().release_encode_phase_components()
        print_acc("Text projection released - embed caches carry its output")
        self._llm_cond = None
        from toolkit.basic import flush

        flush()
        return super().release_encode_phase_components()

    def get_prompt_embeds(self, prompt) -> AdvancedPromptEmbeds:
        pe = super().get_prompt_embeds(prompt)  # raw tap features
        norm, proj = self._ensure_llm_cond("embedding conversion")
        with torch.no_grad():
            projected = [
                proj(norm(f.to(self.device_torch, self.torch_dtype))).detach().cpu()
                for f in pe.text_embeds
            ]
        return AdvancedPromptEmbeds(text_embeds=projected)

    def embed_file_valid(self, path: str) -> bool:
        # the 4.6 embed caches hold projected AdvancedPromptEmbeds -- the
        # container saves its per-key tensors under the store key names
        # (text_embeds). Only damaged or unreadable files are invalid;
        # anything else must propagate (a swallowed code bug would silently
        # re-encode every cache forever). Format cross-generation collisions
        # are impossible: the cache path keys the arch-derived
        # text_embedding_space_version.
        from safetensors import safe_open

        try:
            with safe_open(path, framework="pt") as f:
                meta = f.metadata() or {}
                if meta.get("class_name") != "AdvancedPromptEmbeds":
                    return False
                return any(k.startswith("text_embeds") for k in f.keys())
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Reference images -- phase-1 sidecar (cached past the vae) with the
    # H3 borrow-and-return fallback for a missing/invalid sidecar.
    # ------------------------------------------------------------------
    @property
    def match_target_res(self) -> bool:
        """Opt-in knob; the supported regime is the fixed
        control_image_max_pixels budget (model_kwargs.match_target_res)."""
        return bool(self.model_config.model_kwargs.get("match_target_res", False))

    @property
    def control_image_max_pixels(self) -> int:
        return int(
            self.model_config.model_kwargs.get("control_image_max_pixels", 1024 * 1024)
        )

    def get_control_reference_size(
        self, ref_width: int, ref_height: int, target_height: int, target_width: int
    ):
        # the sidecar encoder contract: reference pixels land on the 32 px
        # token grid at the fixed budget (own aspect kept), independent of the
        # target bucket -- which is why the sidecar is keyed per control file
        if self.match_target_res:
            budget = target_height * target_width
        else:
            budget = self.control_image_max_pixels
        scale = math.sqrt(budget / float(ref_height * ref_width))
        if not self.match_target_res:
            scale = min(1.0, scale)
        ph = max(REFERENCE_PIXELS, int(ref_height * scale) // REFERENCE_PIXELS * REFERENCE_PIXELS)
        pw = max(REFERENCE_PIXELS, int(ref_width * scale) // REFERENCE_PIXELS * REFERENCE_PIXELS)
        return ph, pw

    def _encode_sized_reference(self, frames: torch.Tensor):
        """(1, 3, 1, ph, pw) in [-1, 1] -> token stack (1, 512, 1, gh, gw)
        (the sidecar contract is the (1, C, T, h, w) form; the dataloader
        squeezes the leading dim).
        Residency only here; the flux2 encode and the layout bridge run their
        registry/model paths. A missing vae is borrowed for the call with a
        printed reason (phase 1 owns caching; this is the exception path)."""
        loaded_here = self.vae is None
        if loaded_here:
            print_acc(
                "Control reference latent not cached - borrowing the vae "
                "for this encode (run phase 1 to cache reference latents)"
            )
            self.load_vae()
        latent = self.encode_images([frames[0, :, 0]])  # canonical cache form
        z, (gh, gw) = patchify_reference_latents(self._to_train_layout(latent).float())
        if z.shape[0] > MAX_REFERENCE_TOKENS:
            raise ValueError(
                f"one reference needs {z.shape[0]} tokens, more than the "
                f"model's {MAX_REFERENCE_TOKENS}; lower "
                "model_kwargs.control_image_max_pixels"
            )
        if loaded_here:
            self.vae = None
            from toolkit.basic import flush

            flush()
        # (N, 512) -> (1, 512, 1, gh, gw): the (C, T, h, w) sidecar slot.
        # contiguous: the permute leaves strides safetensors save rejects
        return z.view(gh, gw, -1).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).contiguous()

    def encode_control_reference(self, pixel_frames: torch.Tensor) -> torch.Tensor:
        # dataloader already lanczos-sized the frames via
        # get_control_reference_size; the sidecar stores the token stack in
        # the (1, C, T, h, w) form the pass squeezes per item
        return self._encode_sized_reference(pixel_frames)

    def _reference_inputs(self, batch: "DataLoaderBatchDTO"):
        """Per-sample reference token lists (N_i, 512) + grids, from the
        phase-1 sidecars when present, else raw control pixels."""
        if batch is None:
            return None, None
        cached = getattr(batch, "control_latent_list", None)
        if cached is not None:
            ref_tokens, ref_grids = [], []
            for sample_refs in cached:
                sample_refs = (
                    sample_refs if isinstance(sample_refs, (list, tuple))
                    else [sample_refs]
                )
                tokens, grids = [], []
                for z in sample_refs:
                    # sidecar form: (512, 1, gh, gw)
                    _, _, gh, gw = z.shape
                    tokens.append(
                        z[:, 0].permute(1, 2, 0).reshape(gh * gw, z.shape[0])
                    )
                    grids.append((gh, gw))
                ref_tokens.append(torch.cat(tokens, dim=0))
                ref_grids.append(grids)
            return ref_tokens, ref_grids
        control = batch.control_tensor_list
        if control is None and batch.control_tensor is not None:
            control = [
                [batch.control_tensor[b]] for b in range(batch.control_tensor.shape[0])
            ]
        if not control:
            return None, None
        ref_tokens, ref_grids = [], []
        for sample in control:
            sample = sample if isinstance(sample, (list, tuple)) else [sample]
            stacks = [
                self._encode_sized_reference(
                    prepare_reference_image(
                        (img[None, :3] if img.dim() == 3 else img[:, :3]).to(
                            self.vae_device_torch, torch.float32
                        ),
                        self.control_image_max_pixels,
                        match=self.match_target_res,
                    ).unsqueeze(2)
                    * 2.0
                    - 1.0
                ).squeeze(0)
                for img in sample
            ]
            tokens, grids = [], []
            for z in stacks:
                _, _, gh, gw = z.shape
                tokens.append(z[:, 0].permute(1, 2, 0).reshape(gh * gw, z.shape[0]))
                grids.append((gh, gw))
            total = sum(t.shape[0] for t in tokens)
            if total > MAX_REFERENCE_TOKENS:
                raise ValueError(
                    f"reference images need {total} tokens, more than the "
                    f"model's {MAX_REFERENCE_TOKENS}; lower "
                    "model_kwargs.control_image_max_pixels or use fewer references"
                )
            ref_tokens.append(torch.cat(tokens, dim=0) if tokens else None)
            ref_grids.append(grids)
        if not any(ref_grids):
            return None, None
        return ref_tokens, ref_grids

    def text_features_for_references(
        self, embeds: AdvancedPromptEmbeds, ref_tokens
    ) -> List[torch.Tensor]:
        """Prompts are encoded with the generation prompt, which the model only
        sees without references. The language model is causal, so dropping
        those trailing tokens gives exactly the features of a prompt encoded
        without it."""
        features = list(embeds.text_embeds)
        if ref_tokens is None:
            return features
        drop = self.generation_prompt_length
        return [
            f[:-drop] if r is not None and f.shape[0] > drop else f
            for f, r in zip(features, ref_tokens)
        ]

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    def condition_noisy_latents(
        self, latents: torch.Tensor, batch: "DataLoaderBatchDTO"
    ):
        # reference latents join the sequence in get_noise_prediction, clean
        return latents.detach()

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 128, gh, gw)
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)
        batch_size, _, gh, gw = latent_model_input.shape

        t01 = timestep.to(self.device_torch, dtype=torch.float32) / 1000.0
        if t01.dim() == 0:
            t01 = t01.unsqueeze(0)
        if t01.shape[0] != batch_size:
            t01 = t01.expand(batch_size)

        ref_tokens, ref_grids = self._reference_inputs(batch)

        # Pad the per-sample caption features (projected width emb_dim) to the
        # batch max here. Natural lengths ride host-side: the reference
        # positions derive from them, no device->host sync.
        features = self.text_features_for_references(text_embeddings, ref_tokens)
        llm_features, text_mask = pad_text_features(
            features,
            self.device_torch,
            self.torch_dtype,
        )

        return predict_velocity(
            self.transformer,
            latent_model_input.to(self.device_torch),
            t01,
            llm_features,
            text_mask,
            ref_tokens=ref_tokens,
            ref_grids=ref_grids,
            text_lengths=[f.shape[0] for f in features],
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return Ideogram46Pipeline(self)

    def generate_single_image(
        self,
        pipeline: Ideogram46Pipeline,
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

        # ctrl_img_1 defaults to ctrl_img, so the same path can show up twice
        paths = []
        for path in (
            gen_config.ctrl_img,
            gen_config.ctrl_img_1,
            gen_config.ctrl_img_2,
            gen_config.ctrl_img_3,
        ):
            if path is not None and path not in paths:
                paths.append(path)

        ref_tokens, ref_grids = None, None
        if paths:
            images = [
                torch.from_numpy(
                    np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                for path in paths
            ]
            stacks = [
                self._encode_sized_reference(
                    prepare_reference_image(
                        img.unsqueeze(0).to(self.device_torch, torch.float32),
                        gen_config.width * gen_config.height
                        if self.match_target_res
                        else self.control_image_max_pixels,
                        match=self.match_target_res,
                    ).unsqueeze(2)
                    * 2.0
                    - 1.0
                ).squeeze(0)
                for img in images
            ]
            ref_tokens, ref_grids = [], []
            for z in stacks:
                _, _, gh, gw = z.shape
                ref_tokens.append(z[:, 0].permute(1, 2, 0).reshape(gh * gw, z.shape[0]))
                ref_grids.append([(gh, gw)])
            total = sum(t.shape[0] for t in ref_tokens)
            if total > MAX_REFERENCE_TOKENS:
                raise ValueError(
                    f"reference images need {total} tokens, more than the "
                    f"model's {MAX_REFERENCE_TOKENS}; lower "
                    "model_kwargs.control_image_max_pixels or use fewer "
                    "references"
                )

        return pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            ref_tokens=ref_tokens,
            ref_grids=ref_grids,
        )[0]

    # ------------------------------------------------------------------
    # Saving / misc
    # ------------------------------------------------------------------
    def get_base_model_version(self):
        return "ideogram4.6"
