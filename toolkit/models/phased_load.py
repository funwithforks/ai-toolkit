import os
import torch
from toolkit.basic import flush

from .vae_registry import get_vae_entry


class PhasedLoadMixin:
    """Phased loading contract shared by training-capable models.

    Each phase loads one resident component. Components place themselves, and
    model_config drives quantization/offload/placement per component role
    (see BaseModel.component_load_kwargs). The training process calls the
    three phases one at a time -- vae, text encoder, transformer -- running
    dataset preparation between phases, and may free the vae after the text
    encoder phase (see BaseSDTrainProcess.vae_training_mode). load_model()
    composes all three at once for inference/generation; it loads the big
    component first so progress reads well, which is fine because every
    component pulls the others it needs at use time.

    Model-side requirements:
        _load_transformer() -> transformer module
        _load_text_encoder() -> (tokenizer, text_encoder, extras) where extras
            is a dict of extra attributes (processors etc.) assigned to self
        _load_vae() -> vae module
        get_train_scheduler() -> the training noise scheduler
        _build_pipeline() -> a pipeline bound to this holder
        display_name: short model name used in status updates

    Optional hooks:
        _transformer_pre_post_load(transformer)
        _text_encoder_pre_post_load(text_encoder)
        _post_model_load() -- runs at the end of the all-at-once load
    """

    display_name = "model"
    # set to a registered vae_id (toolkit/models/vae_registry.py) to route
    # the vae load through the registry; None keeps the model's own _load_vae
    vae_id = None
    # second vae identity for models with a separate audio encoder (e.g. a
    # video vae shared through the registry plus a clip-tied audio sidecar
    # pass). Registered in the same vae_registry; loaded and freed by the
    # phase-1 audio pass through load_audio_vae/release_audio_vae. None =
    # no audio leg, and every audio branch in the dataloader stays inert.
    audio_vae_id = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # fail at construction, not at first encode: a declared id that
        # was never registered is a wiring bug, not a runtime condition.
        # Cache identity needs no setup here: latents key on vae_id itself.
        if self.vae_id is not None:
            get_vae_entry(self.vae_id)
        if self.audio_vae_id is not None:
            get_vae_entry(self.audio_vae_id)

    @staticmethod
    def select_comfy_candidates(component, candidates, model_kwargs):
        """Default candidate filter: none. Archs with variant families
        (H3 partitions, krea2 checkpoints) override to return the filtered
        list; returning None keeps the qtype ranking."""
        return None

    def _resolve_comfy_file(self, component: str, component_cls, qtype=None):
        """Resolve a component file through the generic comfy-candidates
        door. ``component_cls`` declares its candidates and comfy repo;
        the holder contributes name_or_path (the source repo or local
        dir), the per-component ``<component>_path`` override, its
        model_kwargs to the candidate filter, and this method's caller
        decides where the bytes go (the reader primitive materializes
        them wherever the phase wants them). ``qtype`` (None = the
        precision-agnostic ranking) forwards the shipped-variant
        preference to the door so a quantized checkpoint request ranks
        its file first."""
        path = component_cls.resolve_comfy_weights(
            self.model_config.name_or_path,
            subfolder="",
            hf_token=os.getenv("HF_TOKEN"),
            status_fn=self.print_and_status_update,
            component=component,
            qtype=qtype,
            model_kwargs=self.model_config.model_kwargs,
            override_path=self.model_config.model_kwargs.get(f"{component}_path", None),
            candidate_filter=self.select_comfy_candidates,
            # a local checkpoint dir is a search root for component files
            extra_roots=(
                [self.model_config.name_or_path]
                if self.model_config.name_or_path
                and os.path.isdir(self.model_config.name_or_path)
                else None
            ),
        )
        if path is None:
            raise FileNotFoundError(
                f"No comfy candidates registered for {component} on "
                f"{component_cls.__name__}"
            )
        return path

    def load_transformer(self):
        """Load the denoiser, then quantize/offload/place per model_config.

        This is the final load step of the phased training startup, so the
        holder wiring (noise scheduler + pipeline) is completed here. The
        pipeline stores only the holder reference, so building it before the
        other components (as load_model does) is equivalent."""
        transformer = self._load_transformer()
        self._transformer_pre_post_load(transformer)

        # quantize + offload + placement, all driven by model_config
        transformer.aitk_post_load(**self.component_load_kwargs("transformer"))
        self.model = transformer

        self.noise_scheduler = self.get_train_scheduler()
        self.pipeline = self._build_pipeline()
        flush()

    def _transformer_pre_post_load(self, transformer):
        pass

    def load_text_encoder(self):
        """Load the text encoder (with tokenizer and any processors), then
        quantize/offload/place per model_config."""
        tokenizer, text_encoder, extras = self._load_text_encoder()
        self._text_encoder_pre_post_load(text_encoder)

        # quantize + offload + placement, all driven by model_config
        text_encoder.aitk_post_load(**self.component_load_kwargs("te"))
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        for attr, value in extras.items():
            setattr(self, attr, value)
        flush()

    def _text_encoder_pre_post_load(self, text_encoder):
        pass

    def load_vae(self):
        """Load the vae and place it per model_config.

        A class that declares ``vae_id`` resolves through the registry: the
        id's module owns candidate resolution and streams the checkpoint to
        ``vae_device`` at the precision it ships in, so the placement here
        only moves it. Classes without an id are untouched."""
        vae_id = getattr(self, "vae_id", None)
        if vae_id is not None:
            vae = get_vae_entry(vae_id).load(self)
            # never a cast: a vae keeps its shipped precision
            vae.to(self.vae_device_torch)
            self.vae = vae
            return
        vae = self._load_vae()
        vae.to(self.vae_device_torch, dtype=self.vae_torch_dtype)
        self.vae = vae

    def load_audio_vae(self):
        """Bring up the audio-side vae through the registry for the phase-1
        audio sidecar pass. Same no-cast rule as load_vae: the entry's loader
        streams the checkpoint at its shipped precision and placement only
        moves it."""
        if self.audio_vae_id is None:
            raise ValueError(
                f"{type(self).__name__} declares no audio_vae_id: the audio "
                "vae load has nothing to resolve"
            )
        audio_vae = get_vae_entry(self.audio_vae_id).load(self)
        audio_vae.to(self.vae_device_torch)
        self.audio_vae = audio_vae
        return audio_vae

    def release_audio_vae(self):
        """Free the audio vae at its phase boundary through the memory
        machinery -- an attribute drop alone frees nothing if a reference
        survives."""
        audio_vae = getattr(self, "audio_vae", None)
        if audio_vae is None:
            return
        from toolkit.memory_management import MemoryManager

        MemoryManager.free(audio_vae)
        self.audio_vae = None
        MemoryManager.release_cached_memory()
        flush()

    def encode_images(self, image_list, device=None, dtype=None):
        """A registry vae encodes its own images: the vae object answers for the
        math, its own precision included, so every model on the id encodes
        identically and one cached latent is valid for all of them. The holder
        contributes only residency (where the vae has to be to run)."""
        if getattr(self, "vae_id", None) is not None:
            vae = self.vae
            if vae.device == torch.device("cpu"):
                vae.to(self.vae_device_torch)
            return vae.encode_images(image_list, device=device, dtype=dtype)
        return super().encode_images(image_list, device=device, dtype=dtype)

    def decode_latents(self, latents, device=None, dtype=None):
        if getattr(self, "vae_id", None) is not None:
            vae = self.vae
            if vae.device == torch.device("cpu"):
                vae.to(self.vae_device_torch)
            return vae.decode_latents(latents, device=device, dtype=dtype)
        return super().decode_latents(latents, device=device, dtype=dtype)

    def _post_model_load(self):
        pass

    def load_model(self):
        self.print_and_status_update(f"Loading {self.display_name} model")
        # all-at-once load used by inference/generation. The training process
        # loads these steps one at a time instead, so that dataset prep can
        # run while only the small helper components are resident.
        self.load_transformer()
        self.load_text_encoder()
        self.load_vae()
        self._post_model_load()
        self.print_and_status_update("Model Loaded")
