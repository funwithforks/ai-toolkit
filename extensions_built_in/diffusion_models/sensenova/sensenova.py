"""SenseNova-U1.6-8B-MoT (NEO-unify) -- phased training holder.

Pixel space, no VAE: 32x32 RGB pixels per latent token. One checkpoint
carries two Qwen3-8B-class stacks: the understanding half
(``SenseNovaPrefixEncoder``) runs prompt + reference images once and its
per-layer K/V is the conditioning; the generation half
(``SenseNovaTransformer``) attends to that prefix and predicts clean
pixels (x0). LoRA trains the generation half only; the prefix is frozen.

Editing is not a separate model: control images ride in the prefix;
without them it is text-to-image.

Phase contract: the vae leg is the registered identity entry
(``sensenova_vae_id.py`` -- pixel caches store raw fp32 pixels, no weights
are resolved for it), the phase-2 text encoder is the prefix encoder
itself (one conditioning pass whose K/V outputs are cached, freed at the
encode-phase boundary), and phase 3 streams the transformer through the
comfy door. A warm training job holds nothing on the GPU but the
transformer.
"""

import os
from typing import TYPE_CHECKING

import torch

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.unloader import FakeTextEncoder, unload_text_encoder

from .src.loader import load_component, load_tokenizer
from .src.model import (
    SenseNovaParams,
    batch_prefix,
    resolution_noise_scale,
)
from .src.pipeline import SenseNovaPipeline
from .src.prefix_encoder import SenseNovaPrefixEncoder
from .src.prompt import prefix_layout, prepare_references, tokenize_prompt
from .src.transformer import SenseNovaTransformer

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

# vendor flow-schedule and loss-weight numerics; every one is config-
# settable through model_kwargs and read once here (the instance value
# feeds the train scheduler and the sampler alike)
DEFAULT_SHIFT = 3.0
DEFAULT_LOSS_T_EPS = 0.05
DEFAULT_SAMPLE_T_EPS = 0.02
NUM_TRAIN_TIMESTEPS = 1000


class SenseNovaModel(PhasedLoadMixin, BaseModel):
    arch = "sensenova_u16"
    display_name = "SenseNova U1.6"
    consumes_sample_settings = True
    # pixel-space identity vae (sensenova_vae_id.py): the latent caches are
    # raw fp32 pixels stored under this id
    vae_id = "sensenova_u16"
    # turbo (few-step distill) LoRA applied live during sample rounds when
    # model.inference_lora is enabled; resolved through the lora file resolver
    # (found under MODELS_PATH/loras, else downloaded from the hub)
    inference_lora_spec = (
        "Comfy-Org/SenseNova-U1/loras/"
        "sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors"
    )
    # K/V is baked into the embed cache; per-epoch random control modes
    # (same-folder re-pairing, spatial aug replay) would serve stale
    # conditioning, so the dataloader plan-time gate refuses them
    supports_stochastic_controls = False

    # train scheduler shift; class value is the arch default, the instance
    # value comes from model_kwargs (read once). Sampling schedules are
    # config-owned in the sample block (sample.scheduler / sample.shift)
    shift = DEFAULT_SHIFT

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
        self.x0_pred = True
        # LoRA trains the generation half only, matched by class name
        self.target_lora_modules = ["SenseNovaTransformer"]
        self.supports_model_paths = True
        self.use_old_lokr_format = False
        self.lora_keys_use_comfy_prefix = True
        # references are resized from the raw images in prepare_references
        self.use_raw_control_images = True
        self.has_multiple_control_images = True
        # references ride the prefix, so the caption-cache key carries the
        # control paths/content signatures (dataloader_mixins content keying)
        self.encode_control_in_text_embeddings = True
        self._loss_sigmas: torch.Tensor | None = None
        self._noise_scale_logged = False
        self._scale_loss_logged = False
        mc = self.model_config
        self.shift = float(mc.model_kwargs.get("shift", DEFAULT_SHIFT))
        self.loss_t_eps = float(mc.model_kwargs.get("loss_t_eps", DEFAULT_LOSS_T_EPS))
        self.sample_t_eps = float(
            mc.model_kwargs.get("sample_t_eps", DEFAULT_SAMPLE_T_EPS)
        )

    def get_bucket_divisibility(self):
        # 16 px patches, 2x2 merge -> 32 px per latent token
        return 32

    def get_train_scheduler(self=None):
        # dual call site: BaseSDTrainProcess/GenerateProcess call this on the
        # class before the holder exists (arch default), while
        # PhasedLoadMixin.load_transformer calls it on the instance -- the
        # instance call carries the config-read shift, the one source
        shift = self.shift if self is not None else DEFAULT_SHIFT
        return CustomFlowMatchEulerDiscreteScheduler(
            num_train_timesteps=NUM_TRAIN_TIMESTEPS,
            shift=shift,
            use_dynamic_shifting=False,
        )

    # ------------------------------------------------------------------
    # Loading (phased contract: one resident component per phase)
    # ------------------------------------------------------------------
    def _load_transformer(self):
        path = self._resolve_comfy_file("transformer", SenseNovaTransformer)
        self.print_and_status_update(
            f"Streaming transformer from {os.path.basename(path)}"
        )
        # stream straight onto the placement device config dictates;
        # quantize/offload/final placement are aitk_post_load's per
        # component_load_kwargs("transformer")
        device = self.component_load_kwargs("transformer")["device"]
        transformer = load_component(
            "transformer", path, device, orig_dtype=self.torch_dtype
        )
        # per-module convrot kernel flags from model_kwargs; class defaults
        # keep the eager STE backward and the elementwise fold epilogue
        if self.model_config.model_kwargs.get("int8_bwd", False):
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
        if self.model_config.model_kwargs.get("rot_share", True):
            n = 0
            for m in transformer.modules():
                if getattr(m, "cr8_qdata", None) is not None:
                    m.cr8_rot_share = True
                    n += 1
            if n:
                self.print_and_status_update(
                    f"  - sibling-rotation sharing (_rotate_shared) enabled on "
                    f"{n} quantized linears (one rotate + one act-quant per "
                    f"activation group per pass)"
                )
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
                        f"  - training act-quant via the fused rotate+quant "
                        f"kernel on {n} quantized linears (rows wider than "
                        f"the shared-memory budget run the gemm chain "
                        f"instead)"
                    )
            else:
                self.print_and_status_update(
                    "  - int8_fused_rotate requested but the extension is "
                    "unavailable; staying on the gemm rotate + act-quant chain"
                )
        transformer.eval()
        transformer.requires_grad_(False)
        flush()
        return transformer

    def _load_text_encoder(self):
        # the prefix encoder is the phase-2 text encoder: a real
        # OstrisModelMixin module, so the mixin applies
        # component_load_kwargs("te") (quantize_te/qtype_te/placement) and
        # the encode-phase boundary frees it like any other TE
        path = self._resolve_comfy_file("text_encoder", SenseNovaPrefixEncoder)
        self.print_and_status_update(
            f"Streaming prefix encoder (text encoder) from {os.path.basename(path)}"
        )
        device = self.component_load_kwargs("te")["device"]
        prefix_encoder = load_component(
            "text_encoder", path, device, orig_dtype=self.torch_dtype
        )
        prefix_encoder.eval()
        prefix_encoder.requires_grad_(False)
        tokenizer = load_tokenizer()
        flush()
        return tokenizer, prefix_encoder, {}

    def _build_pipeline(self):
        return SenseNovaPipeline(self)

    def get_generation_pipeline(self):
        # sample rounds fetch the pipeline here; the inference/save channel
        # (_build_pipeline) carries the same eager sampler
        return SenseNovaPipeline(self)

    def generate_single_image(
        self,
        pipeline: SenseNovaPipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        sc = self.get_bucket_divisibility()
        gen_config.width = int(gen_config.width // sc * sc)
        gen_config.height = int(gen_config.height // sc * sc)
        return pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
        )[0]

    # ------------------------------------------------------------------
    # phase 2: prompt embeds (the prefix encoder is the text encoder)
    # ------------------------------------------------------------------
    def _ensure_prefix(self):
        # connectors contract: the prefix loads on first use with a printed
        # reason and never crosses the phase-2 boundary. The mixin's
        # load_text_encoder already ran it when the gate loaded the TE; this
        # covers a live get_prompt_embeds call after the gate skipped it.
        te = getattr(self, "text_encoder", None)
        if te is not None and not isinstance(te, FakeTextEncoder):
            return
        self.print_and_status_update(
            "Loading prefix encoder - producing prompt embeddings"
        )
        self.load_text_encoder()

    def get_prompt_embeds(self, prompt, control_images=None, target_size=None):
        # the cache entry is the conditioning the transformer consumes:
        # (1, L) token ids + every layer's post-RoPE K/V (42x2 bf16 tensors)
        # + the prefix's time/lengths bookkeeping, one tensor per key.
        # Training reads these off disk and batches them as they are.
        if isinstance(prompt, str):
            prompt = [prompt]
        self._ensure_prefix()
        references = prepare_references(control_images) if control_images else []
        items = []
        ids_list = []
        for text in prompt:
            ids = tokenize_prompt(self.tokenizer, text)
            layout_ids, indexes, mask, slots = prefix_layout(ids, references)
            items.append((layout_ids, indexes, mask, slots, references))
            ids_list.append(layout_ids[None])
        keys, values, time, lengths = self.text_encoder.encode(
            items, dtype=self.text_encoder.dtype
        )
        pe = AdvancedPromptEmbeds(
            text_embeds=[t.detach().cpu() for t in ids_list]
        )
        for i, (k, v) in enumerate(zip(keys, values)):
            # layer K/V are transposed views; safetensors requires dense
            pe.update(**{
                f"prefix_k_{i:02d}": k.detach().cpu().contiguous(),
                f"prefix_v_{i:02d}": v.detach().cpu().contiguous(),
            })
        pe.update(prefix_time=time.detach().cpu(),
                  prefix_lengths=torch.tensor(lengths, dtype=torch.long))
        # every non-float key is declared frozen: fixed/validation writers
        # .to(dtype) embeds in-memory before saving, and an undeclared int
        # key is silently recast to the float dtype on those paths
        pe.frozen_dtype_keys = [
            "text_embeds", "prefix_time", "prefix_lengths"
        ] + [
            f"prefix_{s}_{i:02d}" for i in range(len(keys)) for s in ("k", "v")
        ]
        del keys, values, time, lengths
        return pe

    def embed_file_valid(self, path: str) -> bool:
        # a SenseNova embed cache is an AdvancedPromptEmbeds holding the
        # layout ids plus the complete num_layers x 2 post-RoPE K/V set and
        # the time/lengths bookkeeping. The expected key set comes from the
        # arch layer count, never the file's own tally: a truncated but
        # self-consistent cache must not pass. K/V must be bf16 and the id/
        # bookkeeping int64, and frozen_dtype_keys must declare them -- a
        # file missing that metadata trains on `.to(dtype)`-recast
        # conditioning tensors. Anything not the current layout fails here
        # and is re-encoded in phase 2. Only damaged/unreadable files count
        # as invalid; both callers check existence first, so anything other
        # than a real file error must propagate (a swallowed code bug here
        # would silently re-encode every cache, forever).
        from safetensors import _safetensors_rust, safe_open

        n_layers = SenseNovaParams().num_layers
        kv_keys = [
            f"prefix_{s}_{i:02d}" for i in range(n_layers) for s in ("k", "v")
        ]
        int_keys = ["text_embeds", "prefix_time", "prefix_lengths"]
        expected = set(kv_keys) | set(int_keys)
        try:
            with safe_open(path, framework="pt") as f:
                meta = f.metadata() or {}
                if meta.get("class_name", "") != "AdvancedPromptEmbeds":
                    return False
                if set(f.keys()) != expected:
                    return False
                frozen = set((meta.get("frozen_dtype_keys") or "").split(","))
                if not set(kv_keys + ["text_embeds"]) <= frozen:
                    return False
                for k in kv_keys:
                    if f.get_slice(k).get_dtype() != "BF16":
                        return False
                for k in int_keys:
                    if f.get_slice(k).get_dtype() != "I64":
                        return False
        except (_safetensors_rust.SafetensorError, OSError):
            return False
        return True

    def release_encode_phase_components(self):
        # end of the embedding phase: the per-item K/V caches carry the
        # prefix's outputs, so the encoder frees here, not in phase 3.
        te = getattr(self, "text_encoder", None)
        if te is not None and not isinstance(te, FakeTextEncoder):
            print("Prefix encoder released - K/V caches carry the embeddings")
            unload_text_encoder(self)
            flush()

    # ------------------------------------------------------------------
    # phase 3: training hooks -- a step reads the cached K/V, never the encoder
    # ------------------------------------------------------------------
    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 3, H, W) noisy pixels
        timestep: torch.Tensor,  # 0..1000, 1000 = pure noise
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        # conditioning is the cached K/V or nothing: the prefix encoder is a
        # phase-2 connector and never loads for a step
        batch_size = latent_model_input.shape[0]
        want = ["text_embeds", "prefix_time", "prefix_lengths"] + [
            f"prefix_{s}_{i:02d}"
            for i in range(SenseNovaParams().num_layers)
            for s in ("k", "v")
        ]
        missing = (
            want
            if text_embeddings is None or not hasattr(text_embeddings, "__contains__")
            else [k for k in want if k not in text_embeddings]
        )
        if missing:
            self.print_and_status_update(
                "SenseNova step invoked without cached prefix K/V - refusing"
            )
            raise ValueError(
                "SenseNova training steps read the prefix K/V from the phase-2 "
                f"embed caches; this call is missing {len(missing)} conditioning "
                f"key(s) ({missing[:3]}{'...' if len(missing) > 3 else ''}). "
                "Run phases [1, 2] to populate the caches; the prefix encoder "
                "never loads during phase 3."
            )
        transformer = unwrap_model(self.model)
        keys, values, time, lengths = batch_prefix(text_embeddings, batch_size)
        t = 1.0 - timestep.to(self.device_torch, torch.float32).reshape(-1) / 1000.0
        if t.shape[0] != batch_size:
            t = t.expand(batch_size)
        self._loss_sigmas = (1.0 - t).detach()
        return transformer(latent_model_input, t, keys, values, time, lengths)

    def add_noise(self, original_samples, noise, timesteps, **kwargs):
        # vendor noise law: std = min(sqrt(tokens/64) * noise_scale, 16) on
        # the unit noise, applied before the flow-match interpolation; the
        # sampler start (src/pipeline.py) is its consistency twin
        height, width = original_samples.shape[-2:]
        p = unwrap_model(self.model).params
        scale = resolution_noise_scale(height, width, p)
        if not self._noise_scale_logged:
            self._noise_scale_logged = True
            th = (height + p.token_px - 1) // p.token_px
            tw = (width + p.token_px - 1) // p.token_px
            print(
                f"SenseNova add_noise: {height}x{width} -> {th * tw} tokens, "
                f"noise scale = min(sqrt(tokens/{p.noise_base_tokens}) * "
                f"{p.noise_scale}, {p.noise_scale_max}) = {scale:.6f}"
            )
        return super().add_noise(original_samples, noise * scale, timesteps, **kwargs)

    def scale_loss(self, loss):
        # the vendor loss: MSE between velocities derived from the x0
        # prediction and the clean image, i.e. per-sample x0 error weighted
        # by 1/max(sigma, loss_t_eps)^2. The vendor's per-image
        # 1/sqrt(tokens) weight is a plain mean for same-size images (one
        # bucket per batch), so it is not applied.
        sigmas = self._loss_sigmas
        self._loss_sigmas = None  # one loss per forward
        if sigmas is None:
            print(
                "SenseNova scale_loss: no stored sigmas - the loss ran "
                "without get_noise_prediction this step; returning unscaled"
            )
            return loss
        if loss.dim() < 1 or loss.shape[0] != sigmas.shape[0]:
            return loss
        weight = sigmas.to(loss.device).clamp_min(self.loss_t_eps).pow(-2).to(loss.dtype)
        if not self._scale_loss_logged:
            self._scale_loss_logged = True
            print(
                f"SenseNova scale_loss: sigma={sigmas.detach().cpu().tolist()} "
                f"weight=1/max(sigma,{self.loss_t_eps})^2="
                f"{weight.detach().cpu().tolist()}"
            )
        return loss * weight.view(-1, *([1] * (loss.dim() - 1)))

    def get_loss_target(self, *args, **kwargs):
        # x0 target: the clean pixels (this model trains in pixel space, the
        # latent cache holds raw fp32 pixels)
        return kwargs.get("batch").latents.detach()

    # ------------------------------------------------------------------
    # Saving / bookkeeping
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        if not output_path.endswith(".safetensors"):
            output_path = output_path + ".safetensors"
        transformer: SenseNovaTransformer = unwrap_model(self.model)
        transformer.save_model(
            output_path,
            dtype=save_dtype,
            metadata=get_meta_for_safetensors(meta, name=self.arch),
        )

    def get_base_model_version(self):
        return self.arch

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    def get_text_embedding_space_version(self) -> str:
        # the cache layout is (1, L) token ids plus per-layer K/V; the
        # version string is the validity contract baked into cache keys
        return f"{self.arch}_ids2d"
