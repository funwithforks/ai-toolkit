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

import torch

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.basic import flush
from toolkit.config_modules import ModelConfig
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.unloader import FakeTextEncoder, unload_text_encoder

from .src.loader import load_component, load_tokenizer
from .src.model import SenseNovaParams
from .src.prefix_encoder import SenseNovaPrefixEncoder
from .src.prompt import prefix_layout, prepare_references, tokenize_prompt
from .src.transformer import SenseNovaTransformer

# vendor flow-schedule and loss-weight numerics; every one is config-
# settable through model_kwargs and read once here (the instance value
# feeds the train scheduler and the sampler alike)
DEFAULT_SHIFT = 3.0
DEFAULT_LOSS_T_EPS = 0.05
DEFAULT_SAMPLE_T_EPS = 0.02
NUM_TRAIN_TIMESTEPS = 1000


class _SamplerNotWired:
    """Pipeline placeholder: holding it keeps load and caching jobs working
    until the eager sampler (src/pipeline.py) lands; any sample attempt
    raises rather than running a wrong loop."""

    def __init__(self, holder: "SenseNovaModel"):
        self.holder = holder

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(
            "SenseNova in-process sampling is provided by the eager pipeline "
            "in src/pipeline.py (T7); until it lands, sample rounds fail "
            "here rather than run a wrong loop (training and cache jobs are "
            "unaffected)"
        )


class SenseNovaModel(PhasedLoadMixin, BaseModel):
    arch = "sensenova_u16"
    display_name = "SenseNova U1.6"
    # pixel-space identity vae (sensenova_vae_id.py): the latent caches are
    # raw fp32 pixels stored under this id
    vae_id = "sensenova_u16"
    # K/V is baked into the embed cache; per-epoch random control modes
    # (same-folder re-pairing, spatial aug replay) would serve stale
    # conditioning, so the dataloader plan-time gate refuses them
    supports_stochastic_controls = False

    # sampling-grid shift; class value is the arch default, the instance
    # value comes from model_kwargs (read once -- single source)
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
        return _SamplerNotWired(self)

    def get_generation_pipeline(self):
        # training sample rounds fetch the pipeline here, not via
        # _build_pipeline; same loud placeholder until the eager sampler in
        # src/pipeline.py (T7) provides the real one. A pre-T7 job sets
        # train.disable_sampling (or skip_first_sample) to skip the round.
        return _SamplerNotWired(self)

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
        # per-item cache entry: (1, L) token ids + every layer's post-RoPE
        # K/V (42x2 bf16 tensors) + the prefix's time/lengths bookkeeping.
        # Training reads these off disk; the prefix never loads for a step.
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
        prefix = self.text_encoder.encode(items, dtype=self.text_encoder.dtype)
        pe = AdvancedPromptEmbeds(
            text_embeds=[t.detach().cpu() for t in ids_list]
        )
        for i, (k, v) in enumerate(zip(prefix.keys, prefix.values)):
            # layer K/V are transposed views; safetensors requires dense
            pe.update(**{
                f"prefix_k_{i:02d}": k.detach().cpu().contiguous(),
                f"prefix_v_{i:02d}": v.detach().cpu().contiguous(),
            })
        pe.update(prefix_time=prefix.time.detach().cpu(),
                  prefix_lengths=torch.tensor(prefix.lengths, dtype=torch.long))
        # every non-float key is declared frozen: fixed/validation writers
        # .to(dtype) embeds in-memory before saving, and an undeclared int
        # key is silently recast to the float dtype on those paths
        pe.frozen_dtype_keys = [
            "text_embeds", "prefix_time", "prefix_lengths"
        ] + [
            f"prefix_{s}_{i:02d}" for i in range(len(prefix.keys)) for s in ("k", "v")
        ]
        del prefix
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
