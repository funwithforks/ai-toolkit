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
from toolkit.basic import flush
from toolkit.config_modules import ModelConfig
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)

from .src.loader import load_component, load_tokenizer
from .src.prefix_encoder import SenseNovaPrefixEncoder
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
