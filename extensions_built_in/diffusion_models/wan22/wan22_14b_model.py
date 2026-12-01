"""Wan 2.2 A14B (14B) holder on the phased-loading contract.

One physical DiT is shared by the high-noise and low-noise experts; this holder
composes two ``WanTransformer3DModel`` instances into a ``DualWanTransformer3DModel``
and trains them as a multistage model. The trainer's multistage rotation owns
which expert is active (``set_active_boundary_index``); the wrapper never infers
the expert from timestep values. The vae, text encoder and transformer load one
at a time through ``PhasedLoadMixin`` (see toolkit/models/phased_load.py); the
all-at-once ``load_model`` is the sanctioned inference regime.

The shared Wan 2.1/2.2 VAE is owned by the ``wan_2.1_vae`` vae_id entry
(``toolkit/models/v2/vae/wan.py``); importing that module registers the id and
the phased loader resolves construction through it.
"""

import json
import os
from functools import partial
from typing import Any, ClassVar, Self

import torch
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from diffusers.utils.torch_utils import randn_tensor
from safetensors.torch import load_file, save_file

from toolkit.accelerator import unwrap_model
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.memory_management import MemoryManager
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin
from toolkit.models.v2.diffusion_models.wan import WanTransformer3DModel
from toolkit.models.v2.text_encoders.umt5 import UMT5TextEncoder
from toolkit.models.v2.vae.wan import (
    # the class is named (not the module) so comfy_probe's discovery sees the
    # wan_2.1_vae table referenced by a phased package and probes it
    WanVAE,  # noqa: F401 - importing registers the wan_2.1_vae vae_id entry
)
from toolkit.models.wan21.wan_lora_convert import (
    convert_to_diffusers,
    convert_to_original,
)
from toolkit.prompt_utils import PromptEmbeds
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)

from .wan22_5b_model import scheduler_config, time_text_monkeypatch
from .wan22_pipeline import Wan22Pipeline

# Default expert-rotation boundary per arch, used only when the config does not
# declare model_kwargs.boundary_ratio. The config always wins; the model never
# overrides an explicit value (see __init__).
boundary_ratio_t2v = 0.875
boundary_ratio_i2v = 0.9


class Wan22UMT5TextEncoder(UMT5TextEncoder):
    """The wan22 text-encoder identity: the int8 convrot umt5 repack, the
    trained identity for the int8 training path.

    This subclass lives here (the wan22 package) rather than on the shared
    ``UMT5TextEncoder``: the shared class keeps its original fp16/fp8 comfy
    candidates and config semantics for the legacy wan2.1 holders, which
    load through it unchanged. Under qtype=None the fp16/fp8 rows rank ahead
    of convrot (resolver.comfy_precision_rank) and would be streamed instead
    of the int8 TE, so this class declares the int8 row alone. It is hosted
    by the Wan 2.2 repack repo (the class default is the Wan 2.1 repo), so
    the candidate pins its download repo."""

    aitk_comfy_weight_names = {
        "ai-toolkit/umt5_xxl_encoder": [
            (
                "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "split_files/text_encoders/umt5_xxl_int8_convrot.safetensors",
            ),
        ],
    }

    @classmethod
    def aitk_load_config(cls, path, subfolder=None):
        # The int8 weight candidate is a flat single file, so the comfy rail
        # hands the config source (aitk_config_repo) with no subfolder; this
        # class's config lives under aitk_subfolder inside that repo
        # (text_encoder/config.json, a transformers-style UMT5 config).
        # Re-attach the class subfolder for that declared source. Any other
        # config_path (local dir, flat hub repo) and every explicit subfolder
        # keep their existing semantics; a source that lacks the subfolder
        # config raises with the transformers reason.
        if (
            subfolder is None
            and path == cls.aitk_config_repo
            and cls.aitk_subfolder is not None
        ):
            subfolder = cls.aitk_subfolder
        return super().aitk_load_config(path, subfolder=subfolder)


def snap_wan_frame_count(num_frames: int) -> int:
    """Snap a frame count onto the VAE's 4n+1 grid with the rule the vendored
    pipeline applies (Wan22Pipeline.__call__: num_frames // 4 * 4 + 1 when
    num_frames % 4 != 1), so the holder and the pipeline agree on one grid.
    The causal Wan VAE encodes F pixel frames to (F-1)//4 + 1 latent frames,
    so the pixel count must be 4n+1: a count that is a multiple of 4 rounds
    up to 4k+1, one with remainder 2 or 3 rounds down, and a 4n+1 count is
    returned unchanged. Module-level (picklable by reference) so it survives
    dataloader workers."""
    num_frames = int(num_frames)
    if num_frames % 4 != 1:
        num_frames = num_frames // 4 * 4 + 1
    return max(num_frames, 1)


def wan_save_image_mp4(self, frames, count=0, max_count=0, **kwargs):
    """Replacement for GenerateImageConfig.save_image for a staged wan video
    round (the shape of minimax_h3.new_save_image_function): encodes the
    decoded PIL frames through diffusers' encode_video into the (temp) output
    folder save_image_atomic points at, so the atomic move and the cv2 mp4
    thumbnail it generates afterward both apply to the video file. The
    playback rate is gen_config.fps, which the gen/sample config always
    carries (sample fps, default 16)."""
    try:
        from diffusers.utils import encode_video
    except ImportError:
        from diffusers.pipelines.ltx2.export_utils import encode_video
    frames = frames if isinstance(frames, list) else [frames]
    output_path = self.get_image_path(count, max_count)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    encode_video(video=frames, fps=int(self.fps), output_path=output_path)
    flush()


def blank_log_image(self, *args, **kwargs):
    # no-op logger for staged video rounds: the wandb image logger takes PIL
    # stills, and a multi-frame mp4 has no still-image log form here.
    return


class DualWanTransformer3DModel(torch.nn.Module):
    """Two WanTransformer3DModel experts (high noise / low noise) behind one
    trainable module.

    The active expert is chosen EXPLICITLY by the trainer's multistage rotation
    via :meth:`set_active_boundary_index`; the wrapper never inspects the
    timestep to decide which expert runs. Whole-model device moves are also not
    this wrapper's job -- each DiT is memory-managed independently
    (``MemoryManager.attach`` per DiT for layer offloading), so the forward just
    dispatches to the active expert."""

    def __init__(
        self,
        transformer_1: WanTransformer3DModel,
        transformer_2: WanTransformer3DModel,
        torch_dtype: str | torch.dtype | None = None,
        device: str | torch.device | None = None,
        boundary_ratio: float = boundary_ratio_t2v,
        low_vram: bool = False,
    ) -> None:
        super().__init__()
        self.transformer_1: WanTransformer3DModel = transformer_1
        self.transformer_2: WanTransformer3DModel = transformer_2
        self.torch_dtype: torch.dtype = torch_dtype
        self.device_torch: torch.device = device
        # reference only: the expert choice comes from the rotation identity,
        # never from comparing timestep against this boundary.
        self.boundary_ratio: float = boundary_ratio
        self.low_vram: bool = low_vram
        # boundary index -> expert. multistage_boundaries[0] is the high-noise
        # boundary (transformer_1 runs on the high-noise band) and index 1 is
        # the low-noise band (transformer_2). Default to the high-noise expert.
        self._active_transformer_name = "transformer_1"

    @property
    def device(self) -> torch.device:
        return self.device_torch

    @property
    def dtype(self) -> torch.dtype:
        return self.torch_dtype

    @property
    def config(self):
        return self.transformer_1.config

    @property
    def transformer(self) -> WanTransformer3DModel:
        return getattr(self, self._active_transformer_name)

    def get_offload_ignore_modules(self):
        # both DiTs' fp32 modulation tables stay resident on the compute device
        return (
            self.transformer_1.get_offload_ignore_modules()
            + self.transformer_2.get_offload_ignore_modules()
        )

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for both transformers."""
        self.transformer_1.enable_gradient_checkpointing()
        self.transformer_2.enable_gradient_checkpointing()

    def aitk_post_load(self, **kwargs):
        # The phased loader calls this on the wrapper after _load_transformer
        # returns, but the load policy is already applied per DiT inside
        # _load_transformer (each WanTransformer3DModel.load() ran quantize/
        # offload/placement, and layer offloading is attached per DiT). A second
        # pass here would re-quantize / re-place already-placed DiTs, so it is a
        # deliberate no-op that just returns the composed wrapper.
        return self

    def set_active_boundary_index(self, index: int):
        """Map the trainer's active multistage boundary index to an expert.

        ``index`` indexes ``multistage_boundaries``: 0 = the high-noise band
        (boundary >= ratio) -> transformer_1, 1 = the low-noise band ->
        transformer_2. This is the only route to expert selection; the wrapper
        never reads timestep values to choose."""
        if index == 0:
            self._active_transformer_name = "transformer_1"
        elif index == 1:
            self._active_transformer_name = "transformer_2"
        else:
            raise ValueError(
                f"unknown multistage boundary index {index!r}; Wan 2.2 A14B has "
                "two experts (index 0 = high noise, index 1 = low noise)"
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        # The active expert is set by the trainer's multistage rotation
        # (set_active_boundary_index); the wrapper never infers it from the
        # timestep, and never hauls a whole DiT across devices either (each DiT
        # is memory-managed independently).
        # The named parameters above are exactly the active DiT's forward
        # inputs; a leftover kwarg means the caller passed something this
        # wrapper would otherwise drop on the floor, so refuse rather than
        # silently ignore it.
        if kwargs:
            raise ValueError(
                "DualWanTransformer3DModel.forward got unexpected keyword "
                f"argument(s) {sorted(kwargs)}; the active DiT takes only "
                "hidden_states, timestep, encoder_hidden_states, "
                "encoder_hidden_states_image, return_dict, attention_kwargs"
            )
        return self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_image=encoder_hidden_states_image,
            return_dict=return_dict,
            attention_kwargs=attention_kwargs,
        )

    def to(self, *args, **kwargs) -> Self:
        # placement is owned per DiT (the load policy + MemoryManager); a
        # blanket .to() on the wrapper would drag both 14B experts at once,
        # so the move is a deliberate no-op. Print once per instance so a
        # dropped placement request stays visible in the log without the
        # per-call spam.
        if not getattr(self, "_to_noop_printed", False):
            self._to_noop_printed = True
            print(
                "DualWanTransformer3DModel.to(): no blanket move applied; "
                "per-DiT placement is owned by the load policy and the "
                "memory rail."
            )
        return self


class Wan2214bModel(PhasedLoadMixin, BaseModel):
    arch = "wan22_14b"
    display_name = "Wan 2.2 14B"
    # the shared Wan 2.1/2.2 causal video VAE; load/encode/decode owned by the
    # wan_2.1_vae registry entry (toolkit/models/v2/vae/wan.py).
    vae_id = "wan_2.1_vae"
    # staged sampling: the denoise round runs with only the transformer
    # resident (the vae stays freed); decode_staged_samples streams the vae in
    # to decode latents to mp4 and frees it (see the staged-sampling contract).
    staged_sampling = True

    _wan_expand_timesteps = False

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
            device=device,
            model_config=model_config,
            dtype=dtype,
            custom_pipeline=custom_pipeline,
            noise_scheduler=noise_scheduler,
            **kwargs,
        )
        if model_config.low_vram:
            raise ValueError(
                "low_vram is not supported on the phased wan22 14B holders. "
                "Dual-expert residency is managed by the multistage park/swap "
                "and layer offloading, and sampling runs staged. (low_vram and "
                "its aggressive-offload sampler are not maintained.)"
            )

        # the accuracy recovery adapter is a quantization-recovery LoRA, out of
        # scope on these holders (they are not LoRA training). The shared load
        # channel still composes qtype|ara whenever a config declares it, so
        # refuse here on either spelling -- the model_config attribute (set from
        # the accuracy_recovery_adapter key and from a qtype 'qtype|ara' split)
        # or a model_kwargs override -- rather than let the composition load it.
        if model_config.accuracy_recovery_adapter or model_config.model_kwargs.get(
            "accuracy_recovery_adapter"
        ):
            raise ValueError(
                "accuracy_recovery_adapter is not supported on the phased "
                "wan22 14B holders. It recovers accuracy from load-time "
                "quantization, and these holders ship pre-quantized int8 "
                "checkpoints loaded as-is, so it is refused at construction "
                "instead of being composed into the load qtype and loaded."
            )

        self.is_flow_matching = True
        self.is_transformer = True
        # umt5 pads prompts to this window; config-selected (the convention the
        # Wan cross-attention was trained against is 512)
        self.max_text_length = int(
            model_config.model_kwargs.get("max_text_length", 512)
        )
        # target it so we can target both transformers (retargeted below for a
        # single-expert run)
        self.target_lora_modules = ["DualWanTransformer3DModel"]

        # expert-rotation boundary: a config value (model_kwargs.boundary_ratio)
        # with a per-arch default. The config always wins; the model never
        # overrides it. multistage_boundaries derive from it.
        default_boundary = getattr(self, "_default_boundary_ratio", boundary_ratio_t2v)
        self.boundary_ratio = float(
            self.model_config.model_kwargs.get("boundary_ratio", default_boundary)
        )

        self.is_multistage = True
        # boundaries split the timestep range between the experts: index 0 is
        # the high-noise band (boundary_ratio..1.0 -> transformer_1), index 1 is
        # the low-noise band (0..boundary_ratio -> transformer_2).
        self.multistage_boundaries: list[float] = [self.boundary_ratio, 0.0]

        self.train_high_noise = model_config.model_kwargs.get("train_high_noise", True)
        self.train_low_noise = model_config.model_kwargs.get("train_low_noise", True)

        # dual-expert residency policy (config-owned): with expert_swap on, only
        # the active band's expert stays on the compute device; the idle one is
        # parked to its checkpoint file (MemoryManager.park/.refill) and swapped
        # at the rotation boundary. expert_swap=False keeps both experts
        # resident (large-VRAM systems). Only meaningful when both experts are
        # trained; single-expert runs load one file and park nothing.
        self.expert_swap = bool(
            model_config.model_kwargs.get("expert_swap", True)
        )

        self.trainable_multistage_boundaries: list[int] = []
        if self.train_high_noise:
            self.trainable_multistage_boundaries.append(0)
        if self.train_low_noise:
            self.trainable_multistage_boundaries.append(1)

        if len(self.trainable_multistage_boundaries) == 0:
            raise ValueError(
                "At least one of train_high_noise or train_low_noise must be True in model.model_kwargs"
            )

        # if we are only training one or the other, the target LoRA modules will
        # be the wan transformer class
        if not self.train_high_noise or not self.train_low_noise:
            self.target_lora_modules = ["WanTransformer3DModel"]

        # dual-mode park/swap bookkeeping (populated in _load_transformer):
        # each expert's resolved checkpoint file as the park/refill source,
        # and which multistage boundary index is currently active (None until
        # the load parks the first idle expert).
        self._expert_file_paths: dict[str, str | None] = {}
        self._active_expert_index: int | None = None

    def get_bucket_divisibility(self):
        # 8x compression and 2x2 patch size
        return 16

    def get_frame_count_snapper(self):
        # the causal Wan VAE encodes on the 4n+1 grid; snap auto-detected clip
        # lengths onto it with the pipeline's own rule (snap_wan_frame_count).
        return snap_wan_frame_count

    def get_quantization_exclude_modules(self):
        # the timestep/text conditioning embedders and the final projection feed
        # every downstream modulation; keep them in full precision when
        # quantizing. Names are relative to each individual transformer (they
        # quantize separately).
        return ["condition_embedder*", "proj_out*"]

    @property
    def max_step_saves_to_keep_multiplier(self):
        # the cleanup mechanism checks this to see how many saves to keep. A
        # split-multistage LoRA needs both the high- and low-noise files kept.
        if (
            self.network is not None
            and self.network.network_config.split_multistage_loras
        ):
            return 2
        return 1

    @staticmethod
    def get_train_scheduler():
        return CustomFlowMatchEulerDiscreteScheduler(**scheduler_config)

    def _resolve_expert_file(self, subfolder: str, qtype: str | None):
        # The resolved safetensors file for one expert, as MemoryManager.park
        # needs it: the checkpoint file is the weight copy refill() re-streams,
        # and the loading machinery records no originating file itself
        # (toolkit/memory_management/manager.py park docstring). This mirrors
        # the door call WanTransformer3DModel.load_model itself makes --
        # resolve_comfy_weights(name_or_path, subfolder=..., qtype=...)
        # (toolkit/models/v2/_mixin.py) -- so the same inputs rank the
        # same candidates and return the same file .load() consumes.
        # PhasedLoadMixin._resolve_comfy_file cannot serve here: it hardcodes
        # subfolder="" (toolkit/models/phased_load.py) and so never reaches
        # the (repo, "transformer")/(repo, "transformer_2") table keys.
        # Returns None when the comfy door has no file for the expert (a
        # diffusers-directory source; nothing to park a copy against).
        return WanTransformer3DModel.resolve_comfy_weights(
            self.model_config.name_or_path,
            subfolder=subfolder,
            qtype=qtype,
            hf_token=os.getenv("HF_TOKEN"),
            status_fn=self.print_and_status_update,
        )

    def _pipeline_expert_refs(self):
        # the (transformer, transformer_2) slot contents the Wan pipeline takes:
        # the wrapper's two DiTs in dual mode; in a single-expert run the slot
        # holds the one trained DiT directly (it fills the main transformer
        # slot; the second slot is None).
        if self.train_high_noise and self.train_low_noise:
            return self.model.transformer_1, self.model.transformer_2
        return self.model, None

    # ------------------------------------------------------------------
    # Loading (phased -- see toolkit/models/phased_load.py)
    # ------------------------------------------------------------------
    def _load_transformer(self):
        # Build the experts through the v2 loader. Dual mode (both experts
        # trained) composes them into a DualWanTransformer3DModel. Single-
        # expert mode (exactly one of train_high_noise/train_low_noise) loads
        # ONLY the trained expert's file -- table subfolder "transformer" for
        # high noise, "transformer_2" for low -- and the plain
        # WanTransformer3DModel goes directly into the slot; the wrapper is
        # dual-only. The load policy (quantize/offload-attach/place) runs per
        # DiT inside each .load()'s own aitk_post_load, driven by
        # component_load_kwargs("transformer"); the dual wrapper's
        # aitk_post_load is a no-op, so that per-DiT pass is the single policy
        # pass for both experts. In single mode the phased loader's
        # aitk_post_load step (toolkit/models/phased_load.py) re-applies
        # the same policy to the bare DiT and is a no-op on the placed module
        # (MemoryManager.attach returns early on an attached module; a
        # matching shipped quantization is kept). The all-at-once inference
        # regime reaches this same builder through PhasedLoadMixin.load_model.
        if self.model_config.split_model_over_gpus:
            raise ValueError(
                "Splitting model over gpus is not supported for Wan2.2 models"
            )

        if (
            self.model_config.assistant_lora_path is not None
            or self.model_config.inference_lora_path is not None
        ):
            raise ValueError(
                "Assistant LoRA is not supported for Wan2.2 models currently"
            )

        if self.model_config.lora_path is not None:
            raise ValueError(
                "Loading LoRA is not supported for Wan2.2 models currently"
            )

        name_or_path = self.model_config.name_or_path

        # per-transformer load kwargs: the full policy (quantize, layer-offload
        # attach, placement) rides each DiT's own load() -> aitk_post_load pass.
        # The holder's quantization-exclude list is forwarded through the load
        # channel's exclude_quant_modules because WanTransformer3DModel declares
        # no list of its own -- the conditioning embedders and proj_out stay in
        # full precision under a requantize (patterns are relative to each
        # individual transformer, which is how they are quantized). On a
        # pre-quantized checkpoint (quantize: none) no quantization code runs
        # and the list is inert.
        per_kwargs = self.component_load_kwargs("transformer")
        per_kwargs["exclude_quant_modules"] = self.get_quantization_exclude_modules()
        load_qtype = per_kwargs.get("qtype", None)

        only_high_noise = self.train_high_noise and not self.train_low_noise
        only_low_noise = self.train_low_noise and not self.train_high_noise

        if only_high_noise or only_low_noise:
            # single-expert run: one file, one DiT, no wrapper. The park/swap
            # is a dual-mode mechanism -- with one expert loaded there is
            # nothing idle to park.
            expert_key = "transformer_1" if only_high_noise else "transformer_2"
            expert_subfolder = "transformer" if only_high_noise else "transformer_2"
            band = "high" if only_high_noise else "low"
            self.print_and_status_update(
                f"Loading {band}-noise expert only (single-expert run, "
                f"subfolder {expert_subfolder!r})"
            )
            expert_file = self._resolve_expert_file(expert_subfolder, load_qtype)
            self._expert_file_paths = {expert_key: expert_file}
            expert = WanTransformer3DModel.load(
                name_or_path, subfolder=expert_subfolder, **per_kwargs
            )
            flush()

            # patch the condition embedder (batch>1 time-text fix)
            expert.condition_embedder.forward = partial(
                time_text_monkeypatch, expert.condition_embedder
            )

            return expert

        self.print_and_status_update("Loading transformer 1 (high noise)")
        high_noise_file = self._resolve_expert_file("transformer", load_qtype)
        transformer_1 = WanTransformer3DModel.load(
            name_or_path, subfolder="transformer", **per_kwargs
        )
        flush()

        # the rotation starts at boundary index 0 (the high-noise band), so the
        # low-noise expert is the one parked at end of load. With expert_swap
        # on, it is placed host-side from the start through the same
        # component_load_kwargs "device" channel the load policy uses
        # (value "cpu"), so its bytes are never VRAM-resident: loading both
        # 14B experts to the compute device first would hold both on VRAM at
        # once and break the one-expert-on-VRAM contract before the end-of-load
        # park ever runs. expert_swap off (large-VRAM systems) keeps the
        # standard compute-device placement for both experts.
        low_kwargs = dict(per_kwargs)
        if self.expert_swap:
            low_kwargs["device"] = "cpu"
            self.print_and_status_update(
                "expert_swap: low-noise expert (transformer_2) loads "
                "host-side; the high-noise band (boundary index 0) is active "
                "first, so it is parked at end of load and never occupies VRAM"
            )
        else:
            self.print_and_status_update(
                "expert_swap off: both experts load onto the compute device "
                "and stay resident"
            )

        self.print_and_status_update("Loading transformer 2 (low noise)")
        low_noise_file = self._resolve_expert_file("transformer_2", load_qtype)
        transformer_2 = WanTransformer3DModel.load(
            name_or_path, subfolder="transformer_2", **low_kwargs
        )
        flush()
        self._expert_file_paths = {
            "transformer_1": high_noise_file,
            "transformer_2": low_noise_file,
        }

        self.print_and_status_update("Creating DualWanTransformer3DModel")
        transformer = DualWanTransformer3DModel(
            transformer_1=transformer_1,
            transformer_2=transformer_2,
            torch_dtype=self.torch_dtype,
            device=self.device_torch,
            boundary_ratio=self.boundary_ratio,
            low_vram=self.model_config.low_vram,
        )

        # patch the condition embedder on both experts (batch>1 time-text fix)
        for t in (transformer_1, transformer_2):
            t.condition_embedder.forward = partial(
                time_text_monkeypatch, t.condition_embedder
            )

        if self.expert_swap:
            # one expert on VRAM at a time: park the idle low-noise expert to
            # its checkpoint file now (it was placed host-side above, so this
            # meta-outs the host copy and the compute device is untouched) and
            # swap at the rotation boundary in set_active_boundary_index.
            # park() prints its reason.
            if low_noise_file is None:
                raise ValueError(
                    "model_kwargs expert_swap is on but the comfy door resolved "
                    "no safetensors file for the low-noise expert (subfolder "
                    "'transformer_2'); parked weights need the checkpoint file "
                    "as the copy. Set expert_swap=False in model_kwargs to keep "
                    "both experts resident."
                )
            # park()'s contract is frozen checkpoint-backed weights and it
            # raises on trainable params in the tree. At load time the trainer
            # has not built the LoRA network yet (that is what freezes base
            # weights); the LoRA layers themselves attach at the network
            # level, outside this tree, so the parked expert's base params
            # must never train -- freeze them before handing it to park().
            transformer_2.requires_grad_(False)
            MemoryManager.park(
                transformer_2,
                "wan22 14b dual-expert swap: parked low-noise expert "
                "(transformer_2) at end of load; high-noise band (boundary "
                "index 0) is active first",
                source=low_noise_file,
            )
            self._active_expert_index = 0

        return transformer

    def _load_text_encoder(self):
        # resolver chain only: the per-component ``text_encoder_path`` model_kwargs
        # override wins, then model_config.te_name_or_path, then the wan22 umt5
        # identity (Wan22UMT5TextEncoder) resolves its own file/config/tokenizer
        # through the comfy door
        # (MODELS_PATH first, hub fallback). No holder-side hub name is pinned.
        te_source = (
            self.model_config.model_kwargs.get("text_encoder_path", None)
            or self.model_config.te_name_or_path
        )
        te_subfolder = ""
        if te_source is None and self.model_config.name_or_path and os.path.isdir(
            self.model_config.name_or_path
        ) and os.path.exists(
            os.path.join(self.model_config.name_or_path, "text_encoder")
        ):
            # a local checkpoint folder carrying its own text_encoder/tokenizer
            te_source = self.model_config.name_or_path
            # the config and weights live under the folder we probed, so the
            # load reads them from there; a flat subfolder would hit the folder
            # root, which has no config.json (AutoConfig then raises with the
            # transformers reason -- a genuinely broken dir stays loud). The
            # tokenizer keeps its own rail default (the layout's tokenizer/ dir).
            te_subfolder = "text_encoder"
        if te_source is None:
            # the wan22 umt5 identity (Wan22UMT5TextEncoder's comfy table +
            # config repo), resolved through the door, not a literal
            te_source = Wan22UMT5TextEncoder.aitk_config_repo

        self.print_and_status_update(f"Loading UMT5 text encoder from {te_source}")
        tokenizer = Wan22UMT5TextEncoder.load_tokenizer(te_source)
        # load_model builds/streams the module only; the quantize/offload/place
        # policy is applied once by PhasedLoadMixin.load_text_encoder through
        # aitk_post_load(component_load_kwargs("te")) -- no holder-side second pass
        text_encoder = Wan22UMT5TextEncoder.load_model(
            te_source,
            dtype=self.torch_dtype,
            subfolder=te_subfolder,
            aitk_device=self.te_device_torch,
        )
        text_encoder.eval()
        text_encoder.requires_grad_(False)
        flush()
        return tokenizer, text_encoder, {}

    def _build_pipeline(self):
        # The phased mixin builds this after the transformer loads (training
        # phase 3, or all at once for inference). The pipeline captures
        # component references at build: valid in the all-at-once inference
        # regime; during training the vae/text encoder are freed at their
        # phase boundaries, so sampling must go through
        # get_generation_pipeline (fresh references per round) -- the staged
        # sampling rework (T7) makes that the only sampling route.
        transformer, transformer_2 = self._pipeline_expert_refs()
        return Wan22Pipeline(
            vae=self.vae,
            transformer=transformer,
            transformer_2=transformer_2,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            scheduler=self.get_train_scheduler(),
            expand_timesteps=self._wan_expand_timesteps,
            device=self.device_torch,
            aggressive_offload=False,
            boundary_ratio=self.boundary_ratio,
        )

    def get_generation_pipeline(self):
        # a fresh pipeline per sampling round; the components are resident
        # during a (non-staged) sample round. For a staged round the pipeline
        # is built without a vae (base_model) and _staged_denoise ignores
        # this argument -- the vae streams in only in decode_staged_samples,
        # which prints its own reason there.
        transformer, transformer_2 = self._pipeline_expert_refs()
        return Wan22Pipeline(
            vae=self.vae,
            transformer=transformer,
            transformer_2=transformer_2,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            scheduler=self.get_train_scheduler(),
            expand_timesteps=self._wan_expand_timesteps,
            device=self.device_torch,
            aggressive_offload=False,
            boundary_ratio=self.boundary_ratio,
        )

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    # multistage boundary index -> (expert module attr, park source key, name)
    _EXPERT_BY_INDEX: ClassVar[dict] = {
        0: ("transformer_1", "transformer", "high-noise"),
        1: ("transformer_2", "transformer_2", "low-noise"),
    }

    def set_active_boundary_index(self, index: int):
        # the trainer's multistage rotation drives this. Validate the identity
        # first: an index whose expert this job does not train (single-expert
        # runs load only the trained expert's file) is illegal here, at the
        # holder. Then forward it to the wrapper so routing follows, and swap
        # residency: with expert_swap on, the outgoing band's expert is parked
        # to its checkpoint file and the incoming band's expert is refilled
        # from the source park() recorded. park/refill print their reasons.
        if index not in self._EXPERT_BY_INDEX:
            raise ValueError(
                f"unknown multistage boundary index {index!r}; Wan 2.2 A14B has "
                "two experts (index 0 = high noise, index 1 = low noise)"
            )
        module_key, _subfolder, band = self._EXPERT_BY_INDEX[index]
        trained = self.train_high_noise if index == 0 else self.train_low_noise
        if not trained:
            raise ValueError(
                f"multistage boundary index {index} targets the {band} "
                "expert, but this job does not train it "
                f"(train_{'high' if index == 0 else 'low'}_noise=False in "
                "model.model_kwargs); that expert's file was never loaded"
            )
        # rotation only runs during training, but hold the identity even before
        # the transformer has loaded so the first switch sees the right state.
        if self.model is None:
            self._active_expert_index = index
            return
        if hasattr(self.model, "set_active_boundary_index"):
            self.model.set_active_boundary_index(index)
        prev_index = self._active_expert_index
        if (
            self.expert_swap
            and self.train_high_noise
            and self.train_low_noise
            and prev_index in self._EXPERT_BY_INDEX
            and prev_index != index
        ):
            prev_module_key, prev_subfolder, prev_band = self._EXPERT_BY_INDEX[
                prev_index
            ]
            wrapper = self.model
            outgoing = getattr(wrapper, prev_module_key)
            incoming = getattr(wrapper, module_key)
            source = self._expert_file_paths.get(prev_module_key)
            if source is None:
                raise ValueError(
                    f"cannot park the {prev_band} expert on the swap to "
                    f"boundary index {index}: no resolved checkpoint file was "
                    f"recorded for subfolder {prev_subfolder!r} during the load"
                )
            # park first so the outgoing expert's bytes leave the compute
            # device before the incoming one streams back onto it.
            MemoryManager.park(
                outgoing,
                f"wan22 14b expert swap to boundary index {index} "
                f"({band} expert): parked {prev_band} expert "
                f"({prev_module_key}, boundary index {prev_index} band idle)",
                source=source,
            )
            # device is explicit: the low-noise expert was placed host-side at
            # load and parked from there, so its surviving (non-parked)
            # tensors live on the host, and refill's device inference reads
            # those live tensors (park.py _infer_device) -- without an explicit
            # target it would stream the weights back onto the host.
            MemoryManager.refill(
                incoming,
                f"wan22 14b expert swap to boundary index {index} "
                f"({band} expert): refilled {band} expert "
                f"({module_key}) from its parked checkpoint file",
                device=self.device_torch,
            )
        self._active_expert_index = index

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: PromptEmbeds,
        batch=None,
        **kwargs,
    ):
        # the active expert (high/low noise) is chosen by the rotation through
        # set_active_boundary_index; the wrapper dispatches to it.
        return self.model(
            hidden_states=latent_model_input,
            timestep=timestep,
            encoder_hidden_states=text_embeddings.text_embeds,
            return_dict=False,
            **kwargs,
        )[0]

    def get_prompt_embeds(self, prompt) -> PromptEmbeds:
        # UMT5 encoding (diffusers Wan _get_t5_prompt_embeds math, replicated
        # here so it runs in phase 2 with only the text encoder resident -- the
        # pipeline is built later). Prompts pad to a fixed max_sequence_length,
        # the convention the Wan cross-attention was trained against.
        if isinstance(prompt, str):
            prompt = [prompt]
        max_sequence_length = self.max_text_length

        # No holder-side device move here. TE placement is policy-owned: the
        # phased loader places it via component_load_kwargs("te") te_device_torch
        # and MemoryManager owns layer offloading. ModuleDevice.device reports
        # cpu while layers are pinned host-side, so a blanket .to() here would
        # drag the whole encoder onto the compute device on every call and
        # defeat offloading. The forward below already moves the token id/mask
        # tensors to device_torch.

        prompt = [prompt_clean(u) for u in prompt]
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        with torch.no_grad():
            prompt_embeds = self.text_encoder(
                text_input_ids.to(self.device_torch), mask.to(self.device_torch)
            ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=self.torch_dtype, device=self.device_torch)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat(
                    [u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]
                )
                for u in prompt_embeds
            ],
            dim=0,
        )
        return PromptEmbeds(prompt_embeds)

    def get_loss_target(self, *args, **kwargs):
        noise = kwargs.get("noise")
        batch = kwargs.get("batch")
        if batch is None:
            raise ValueError("Batch is not provided")
        if noise is None:
            raise ValueError("Noise is not provided")
        # flow matching velocity target
        return (noise - batch.latents).detach()

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    @property
    def use_vae_tiling(self):
        # tile the vae decode when sampling if in low vram or explicitly enabled
        return self.model_config.low_vram or self.model_config.model_kwargs.get(
            "vae_tiling", False
        )

    def get_model_to_train(self):
        # called when setting up the LoRA. In dual mode the wrapper owns both
        # experts. In a single-expert run _load_transformer already put the one
        # trained expert directly in the slot (no wrapper), and the LoRA
        # targeting was retargeted to WanTransformer3DModel in __init__, so the
        # slot module itself is what trains.
        if not self.train_high_noise and not self.train_low_noise:
            raise ValueError(
                "At least one of train_high_noise or train_low_noise must be True in model.model_kwargs"
            )
        return self.model

    def get_base_model_version(self):
        return "wan_2.2_14b"

    def get_transformer_block_names(self) -> list[str] | None:
        return ["blocks"]

    # the comfy/original key layout used for the LoRA on disk (wan convention)
    def convert_lora_weights_before_save(self, state_dict):
        return convert_to_original(state_dict)

    def convert_lora_weights_before_load(self, state_dict):
        return convert_to_diffusers(state_dict)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        # comfy-format single-file saves, one per DiT (comfy convention:
        # separate high/low noise files). The rotation boundary used for this
        # run is persisted into the metadata so a reload knows the expert split.
        base = output_path
        base = base.removesuffix(".safetensors")
        meta = dict(meta) if meta else {}
        meta["boundary_ratio"] = self.boundary_ratio
        metadata = get_meta_for_safetensors(meta, name=self.arch)

        model = unwrap_model(self.model)
        if self.train_high_noise and self.train_low_noise:
            # dual mode: the slot is the DualWanTransformer3DModel wrapper
            model.transformer_1.save_model(
                f"{base}_high_noise.safetensors", dtype=save_dtype, metadata=metadata
            )
            model.transformer_2.save_model(
                f"{base}_low_noise.safetensors", dtype=save_dtype, metadata=metadata
            )
            return

        # single-expert run: _load_transformer put the one trained DiT (a plain
        # WanTransformer3DModel) directly in the slot. Save it to the file its
        # band maps to in the comfy layout -- high noise -> the "transformer"
        # expert file, low noise -> the "transformer_2" expert file (the same
        # _high_noise/_low_noise naming the dual path and save_lora use).
        suffix = "_high_noise.safetensors" if self.train_high_noise else "_low_noise.safetensors"
        model.save_model(
            f"{base}{suffix}", dtype=save_dtype, metadata=metadata
        )

    def save_lora(
        self,
        state_dict: dict[str, torch.Tensor],
        output_path: str,
        metadata: dict[str, Any] | None = None,
    ):
        # persist the boundary used so a reload knows the expert split
        if metadata is not None:
            metadata = dict(metadata)
            metadata["boundary_ratio"] = self.boundary_ratio

        if not self.network.network_config.split_multistage_loras:
            # just save as a combo lora
            save_file(state_dict, output_path, metadata=metadata)
            return

        # safetensors metadata must be all strings; trainer metadata carries
        # numbers and dicts, so json-dump everything non-str (same rule as
        # toolkit/metadata.py's get_meta_for_safetensors)
        if metadata:
            metadata = {
                k: v if isinstance(v, str) else json.dumps(v)
                for k, v in metadata.items()
            }

        # build out both dictionaries for high and low noise LoRAs
        high_noise_lora = {}
        low_noise_lora = {}

        only_train_high_noise = self.train_high_noise and not self.train_low_noise
        only_train_low_noise = self.train_low_noise and not self.train_high_noise

        for key, value in state_dict.items():
            if ".transformer_1." in key or only_train_high_noise:
                new_key = key.replace(".transformer_1.", ".")
                high_noise_lora[new_key] = value
            elif ".transformer_2." in key or only_train_low_noise:
                new_key = key.replace(".transformer_2.", ".")
                low_noise_lora[new_key] = value

        if len(high_noise_lora.keys()) > 0:
            high_noise_lora_path = output_path.replace(
                ".safetensors", "_high_noise.safetensors"
            )
            save_file(high_noise_lora, high_noise_lora_path, metadata=metadata)

        if len(low_noise_lora.keys()) > 0:
            low_noise_lora_path = output_path.replace(
                ".safetensors", "_low_noise.safetensors"
            )
            save_file(low_noise_lora, low_noise_lora_path, metadata=metadata)

    def load_lora(self, file: str):
        # if it doesn't have high_noise or low_noise, it is a combo LoRA
        if (
            "_high_noise.safetensors" not in file
            and "_low_noise.safetensors" not in file
        ):
            sd = load_file(file)
            return sd

        # we may have been passed the high_noise or the low_noise LoRA path, but
        # we need to load both
        high_noise_lora_path = file.replace(
            "_low_noise.safetensors", "_high_noise.safetensors"
        )
        low_noise_lora_path = file.replace(
            "_high_noise.safetensors", "_low_noise.safetensors"
        )

        combined_dict = {}

        if os.path.exists(high_noise_lora_path) and self.train_high_noise:
            high_noise_lora = load_file(high_noise_lora_path)
            for key in high_noise_lora:
                new_key = key.replace(
                    "diffusion_model.", "diffusion_model.transformer_1."
                )
                combined_dict[new_key] = high_noise_lora[key]
        if os.path.exists(low_noise_lora_path) and self.train_low_noise:
            low_noise_lora = load_file(low_noise_lora_path)
            for key in low_noise_lora:
                new_key = key.replace(
                    "diffusion_model.", "diffusion_model.transformer_2."
                )
                combined_dict[new_key] = low_noise_lora[key]

        # if we are not training both stages, we won't have transformer
        # designations in the keys
        if not self.train_high_noise or not self.train_low_noise:
            new_dict = {}
            for key, value in combined_dict.items():
                if ".transformer_1." in key:
                    new_key = key.replace(".transformer_1.", ".")
                elif ".transformer_2." in key:
                    new_key = key.replace(".transformer_2.", ".")
                else:
                    new_key = key
                new_dict[new_key] = value
            combined_dict = new_dict

        return combined_dict

    # ------------------------------------------------------------------
    # Generation (steps:0 / sample-only jobs -- staged; never an in-training round)
    # ------------------------------------------------------------------
    def _staged_denoise(
        self,
        pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: PromptEmbeds,
        unconditional_embeds: PromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        """Run the full denoise loop with only the transformer resident, then
        return the latents payload for the decode phase (staged contract: the
        vae is never touched here; the loop mirrors the denoise portion of
        Wan22Pipeline.__call__, the repo's pinned transcription, minus the vae
        reads and the decode tail). The expert split (high -> low band) drives
        the holder's own park/refill swap through set_active_boundary_index.

        TRANSCRIBED-FROM: wan22_pipeline.__call__  (Wan22Pipeline.__call__);
        if that pipeline's denoise changes, diff this loop against it -- do not
        simplify it (staged-sampling vendoring rule)."""
        # Round start: the first denoise of a sample round owns no vae yet.
        # A vae resident at this point belongs to its prior owner
        # (vae_training_mode 'keep' holds it for training's live encode);
        # only a load_vae that actually loads, from here until
        # decode_staged_samples, makes the vae the round's to free. The
        # round stays active across every gen_config of the sample() call
        # (decode consumes the flag once at its boundary).
        if not getattr(self, "_staged_round_active", False):
            self._staged_round_active = True
            self._staged_round_owns_vae = False
        if getattr(self.model, "device", None) == torch.device("cpu"):
            # the print-reason rule covers placement too: this safety net
            # fires when the transformer was moved off-card by something
            # outside the staged flow, which is worth seeing in the log.
            print(
                f"[wan22_14b] staged denoise: the transformer was on cpu; "
                f"moving it to {self.device_torch} for this round's denoise "
                f"(a staged round cannot run without the transformer "
                f"resident)"
            )
            self.model.to(self.device_torch)

        # spatial snap to the vae's bucket grid; temporal snap to the 4n+1 grid.
        # The pipeline reads these off the vae config; under staged sampling the
        # vae is absent, so the holder's own grid constants (spatial *2 = 16,
        # temporal 4) supply the same numbers.
        sc = self.get_bucket_divisibility()
        height = max(sc, int(gen_config.height // sc * sc))
        width = max(sc, int(gen_config.width // sc * sc))
        num_frames = snap_wan_frame_count(gen_config.num_frames)
        gen_config.num_frames = num_frames

        device = self.device_torch
        dtype = self.torch_dtype

        scheduler = self.get_train_scheduler()
        scheduler.set_timesteps(gen_config.num_inference_steps, device=device)
        timesteps = scheduler.timesteps

        # the wan latent space is z_dim=16 for t2v and i2v alike (the i2v DiT's
        # extra 20 channels are the conditioning block, carried separately).
        num_channels_latents = 16
        num_latent_frames = (num_frames - 1) // 4 + 1
        shape = (1, num_channels_latents, num_latent_frames, height // 8, width // 8)
        # An explicit starting latent must carry the 16 noise channels this
        # round denoises (the wan_2.1_vae z_dim). The 36-channel i2v DiT layout
        # (16 noisy + 4 conditioning mask + 16 first-frame latents) is not a
        # starting latent: the staged round builds its conditioning block per
        # step through _staged_conditioning, so a 36-channel override has no
        # valid reading here and the round refuses rather than silently
        # dropping it and regenerating fresh noise.
        if gen_config.latents is not None:
            if gen_config.latents.shape[1] != num_channels_latents:
                raise ValueError(
                    f"gen_config.latents has {gen_config.latents.shape[1]} "
                    f"channels, expected {num_channels_latents} (the "
                    "wan_2.1_vae z_dim noise latents the staged round "
                    "denoises); the i2v conditioning block is built per step "
                    "by _staged_conditioning and is not part of the starting "
                    "latent. Provide 16-channel latents, or omit latents to "
                    "start from fresh noise."
                )
            latents = gen_config.latents.to(device=device, dtype=torch.float32)
        else:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)

        # i2v adds a fixed 20-channel conditioning block (4 y_mask + 16 first
        # frame latents); t2v adds none. The sampling mask is all-ones for both
        # bands (every latent frame is denoised from noise; i2v conditioning
        # reaches the model through the conditioning channels, not a keep-mask).
        conditioning, _ = self._staged_conditioning(gen_config, extra, shape)
        mask = torch.ones(latents.shape, dtype=torch.float32, device=device)

        if conditioning is not None:
            conditioning = conditioning.to(device, torch.float32)

        boundary_timestep = self.boundary_ratio * scheduler.config.num_train_timesteps

        prompt_embeds = conditional_embeds.text_embeds.to(device, dtype)
        negative_prompt_embeds = None
        guidance_scale = gen_config.guidance_scale
        if unconditional_embeds is not None and guidance_scale > 1.0:
            negative_prompt_embeds = unconditional_embeds.text_embeds.to(device, dtype)

        is_dual = self.train_high_noise and self.train_low_noise
        prev_band = None
        orig_active_index = self._active_expert_index
        try:
            with torch.no_grad():
                for i, t in enumerate(timesteps):
                    band = 0 if t >= boundary_timestep else 1
                    if is_dual and band != prev_band:
                        # route + (with expert_swap) park the outgoing expert /
                        # refill the incoming one. set_active_boundary_index
                        # prints the park/refill reasons.
                        self.set_active_boundary_index(band)
                        prev_band = band

                    latent_model_input = latents.to(device, dtype)
                    timestep = t.expand(latents.shape[0])
                    pre_condition = latent_model_input.clone()
                    if conditioning is not None:
                        latent_model_input = torch.cat(
                            [latent_model_input, conditioning.to(dtype)], dim=1
                        )

                    # the dual wrapper dispatches to the active expert; the
                    # single-expert slot is the one DiT itself.
                    noise_pred = self.model(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]

                    if negative_prompt_embeds is not None:
                        noise_uncond = self.model(
                            hidden_states=latent_model_input,
                            timestep=timestep,
                            encoder_hidden_states=negative_prompt_embeds,
                            return_dict=False,
                        )[0]
                        noise_pred = noise_uncond + guidance_scale * (
                            noise_pred - noise_uncond
                        )

                    latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    latents = (pre_condition * (1 - mask)) + (latents * mask)
        finally:
            if is_dual and orig_active_index is not None:
                # leave the expert state as training (if any follows) expects it;
                # for a steps:0 job this just re-parks the idle expert and refills
                # the first-band one -- both print their reasons.
                self.set_active_boundary_index(orig_active_index)

        return {
            "latents": latents,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "is_video": num_frames > 1,
        }

    def _staged_conditioning(self, gen_config, extra, latent_shape):
        """Return the (conditioning_block, loss_mask) the staged denoise feeds the
        DiT, or (None, None) for an unconditioned round. On the t2v holder there
        is no conditioning; the i2v holder overrides this."""
        return None, None

    def generate_single_image(
        self,
        pipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: PromptEmbeds,
        unconditional_embeds: PromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        # staged round: return the latents payload, not a decoded image. The
        # base sample loop collects payloads and calls decode_staged_samples once
        # the round's denoising is done.
        return self._staged_denoise(
            pipeline, gen_config, conditional_embeds, unconditional_embeds, generator, extra
        )

    def load_vae(self):
        # Ownership marker for staged rounds: a vae this call brings up is
        # the staged round's to free at its decode boundary
        # (decode_staged_samples); a vae already resident when the call
        # arrives stays with its current owner (e.g. vae_training_mode
        # 'keep'). Every staged-round load -- conditioning borrow or decode
        # -- passes through here, so this is the single marking point.
        was_resident = self.vae is not None
        super().load_vae()
        if not was_resident and self.vae is not None:
            self._staged_round_owns_vae = True

    def decode_staged_samples(self, staged_samples):
        """Model-owned staged decode phase (the staged contract): the vae is
        streamed onto the card through the wan_2.1_vae route, every payload
        decodes to frames (moved to CPU as PIL), the vae is freed through the
        memory machinery at the decode boundary, and only then are the mp4s (or
        stills) written. Freeing is ownership-gated: the round frees only a
        vae its own loads brought up (see _staged_round_owns_vae); a vae the
        process holds resident for training (vae_training_mode 'keep') is
        left with its owner."""
        if not staged_samples:
            self._staged_round_active = False
            self._staged_round_owns_vae = False
            return

        # ownership is recorded by load_vae itself: the round frees only a
        # vae its own load_vae brought up (conditioning borrow or decode
        # load -- the one-load contract), never one that was already
        # resident when the round began. A vae held by vae_training_mode
        # 'keep' belongs to training's live batch encode; freeing it at this
        # boundary starves the next batch (the loaded_here borrow-pair
        # ownership discipline the staged holders share).
        if self.vae is None:
            self.print_and_status_update(
                "Loading VAE to decode staged wan22 samples: the vae is not "
                "resident during training or the staged denoise, so it "
                "streams in here to turn the round's latents into frames, "
                "then frees."
            )
        else:
            self.print_and_status_update(
                "Decoding staged wan22 samples with the resident VAE: this "
                "round frees it at its boundary only if its own loads "
                "brought it up; a vae resident from before the round "
                "(vae_training_mode keep) stays where it is."
            )
        self.load_vae()
        if self.vae is not None and hasattr(self.vae, "decode_tiled"):
            self.vae.decode_tiled = self.use_vae_tiling

        from diffusers.video_processor import VideoProcessor

        video_processor = VideoProcessor(vae_scale_factor=8)

        decoded = []
        try:
            with torch.no_grad():
                for _gen_config, _idx, payload in staged_samples:
                    # the vae's own decode: the round's latents are in the
                    # normalized space encode_images produced ((x - mean)/std,
                    # v2/vae/wan.py), so denormalization must use the vae's
                    # latents_mean/std inverse (v2/vae/wan.py decode_latents,
                    # the pinned pipeline's decode tail). BaseModel
                    # .decode_latents scales by config scaling_factor/
                    # shift_factor, which the wan vae config does not carry --
                    # a silent no-op that decoded normalized latents raw.
                    video = self.vae.decode_latents(payload["latents"])
                    # -> list[PIL] for batch 0 (pixels land on the CPU as PIL)
                    decoded.append(video_processor.postprocess_video(video, output_type="pil")[0])
        finally:
            if self.vae is not None and getattr(self, '_staged_round_owns_vae', False):
                # this round's own load_vae brought the vae up: it is the
                # round's to free at its boundary. A vae that was already
                # resident when the round began (vae_training_mode keep) is
                # left with its owner.
                MemoryManager.free(self.vae)
                self.vae = None
                self._staged_round_owns_vae = False
            self._staged_round_active = False
            MemoryManager.release_cached_memory()
            flush()

        # both vae passes are gone; write the outputs.
        for (gen_config, idx, payload), frames in zip(staged_samples, decoded):
            if payload["is_video"]:
                gen_config.output_ext = "mp4"
                gen_config.save_image = partial(wan_save_image_mp4, gen_config)
                gen_config.log_image = partial(blank_log_image, gen_config)
                gen_config.save_image_atomic(frames, idx)
            else:
                gen_config.save_image_atomic(frames[0], idx)
            gen_config.log_image(frames[0] if not payload["is_video"] else frames, idx)
            self._after_sample_image(idx, len(staged_samples))
            flush()

