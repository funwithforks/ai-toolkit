"""Wan 2.2 A14B i2v holder.

Same dual-expert training core as the t2v holder; the only differences are the
arch id, the i2v expert-rotation boundary default, and the first-frame i2v
conditioning. Train-time first-frame conditioning goes through the
cached-first-frame route: phase 1 writes the per-clip first-frame latents next
to the latent cache (video items only), and get_noise_prediction
channel-concats them into the 36-channel i2v DiT layout (16 noisy + 4
conditioning-mask + 16 first-frame latents) per item through
toolkit/models/wan21/wan_utils.add_first_frame_conditioning_cached (the no-VAE
cached entry for the 36-channel v1 layout), so no VAE is loaded during
training. Blank conditioning frames past the cached first frame carry the
vae component class's gray-padding fill (``ENCODED_GRAY`` /
``blank_latent``, the encoder's own output on ComfyUI's
``[first_frame, 0.5-gray, ...]`` conditioning clip), resolved through the
vae registry: vae_id -> component class -> its constants, never zeros --
the same content one VAE encode of the padded clip puts there. Conditioning is per item: only items that actually carry a
first-frame sidecar are conditioned, and image items in a do_i2v dataset take
the ordinary t2i route -- unconditioned 36-channel input, full loss (5B
parity: images do normal t2i). A pure-image do_i2v batch trains on that t2i
route; the missing-sidecar raise is reserved for video items genuinely
missing their sidecar. The do_i2v-off variant (t2v-on-i2v) feeds zeroed
conditioning channels, conditioning nothing. Staged sampling rounds run
VAE-free during the denoise; a control-image round brings the vae up inside
_staged_conditioning with a printed reason (the registry load_vae route),
encodes the control image there, and holds the vae for the round's decode
step, where decode_staged_samples frees it at the round boundary.
"""

import os

import torch
import torch.nn.functional as F

from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.models.vae_registry import get_vae_entry
from toolkit.models.wan21.wan_utils import add_first_frame_conditioning_cached
from toolkit.prompt_utils import PromptEmbeds

from .wan22_14b_model import Wan2214bModel, boundary_ratio_i2v


class Wan2214bI2VModel(Wan2214bModel):
    arch = "wan22_14b_i2v"
    # the i2v expert boundary default; overridden by model_kwargs.boundary_ratio
    _default_boundary_ratio = boundary_ratio_i2v

    # control-file extensions the staged round cannot condition from: the
    # DiT conditions on a first-frame latent, so a control video must arrive
    # as its first frame's image file (or as a dataset item with a cached
    # first-frame sidecar). Same extension list the base sample loop uses to
    # spot control videos (toolkit/models/base_model.py, sample loop).
    _CONTROL_VIDEO_EXTS = (
        ".mp4", ".avi", ".mov", ".webm", ".mkv", ".wmv", ".m4v", ".flv",
    )

    def load_vae(self):
        """Residency-aware vae load for the staged i2v round.

        ``decode_staged_samples`` asks for the vae unconditionally at the
        decode boundary. On a control-image round this holder already
        streamed the vae in for the conditioning encode, and the round's
        contract is ONE load covering conditioning + decode, freed at the
        round boundary. Re-loading would re-stream the checkpoint and break
        that contract, so a request satisfied by the still-resident vae
        returns with its reason printed (never silently). An actual load
        falls through to the base holder's load_vae, which marks the vae as
        owned by the staged round (``_staged_round_owns_vae``); only an
        owned vae is freed at the round boundary, so a vae resident from
        another owner (``vae_training_mode == 'keep'``) is never yanked out
        from under training."""
        if self.vae is not None:
            print(
                "[wan22_14b_i2v] load_vae: VAE already resident when this "
                "staged round asked for it; the staged decode reuses it. It "
                "is freed at the round boundary only if a load of this round "
                "brought it up -- a vae resident from before the round "
                "(vae_training_mode keep) stays with its owner"
            )
            return
        super().load_vae()

    # capability flag for the dataset-target cached route: the sd_trainer
    # sample hook (post_process_generate_image_config_list) calls
    # attach_dataset_first_frame_latents on models that declare it, the same
    # getattr-guarded consult pattern as supports_control_latent_cache --
    # models without the flag pass through that hook byte-for-byte unchanged.
    supports_dataset_first_frame_conditioning = True

    def attach_dataset_first_frame_latents(self, generate_image_config_list, datasets):
        """Sample-round producer for the cached staged-conditioning route.

        A sample whose ctrl_img names a dataset media file is a
        dataset-target sample. When that item's phase-1 latent cache carries
        a first-frame sidecar (is_first_frame_cached), the sidecar becomes
        the conditioning: it rides to the round on
        gen_config.first_frame_latent and the control fields are cleared,
        because the cached latents ARE the conditioning and the holder
        refuses cached + ctrl_img together (_staged_conditioning raises).
        This is the only route a control video can take -- the ctrl_img
        encode refuses video files outright.

        Samples naming no dataset item keep their ctrl_img for the live
        encode route; samples with no control field at all name no dataset
        target and stay on the loud null route. Every attach prints one line
        with its reason, the item path, and the latent shape: a round
        conditioning from a tensor nobody announced is a silent forced
        conditioning, forbidden by the load-gate contract."""
        if not datasets:
            return generate_image_config_list
        for gen_config in generate_image_config_list:
            ctrl_img = getattr(gen_config, "ctrl_img", None)
            if ctrl_img is None:
                # no control field: the sample names no dataset item
                continue
            ctrl_path = os.path.realpath(str(ctrl_img))
            file_item = None
            for dataset in datasets:
                for candidate in getattr(dataset, "file_list", None) or []:
                    item_path = getattr(candidate, "path", None)
                    if (
                            item_path is not None
                            and os.path.realpath(str(item_path)) == ctrl_path
                    ):
                        file_item = candidate
                        break
                if file_item is not None:
                    break
            if file_item is None:
                # not a dataset target: the holder's live ctrl_img encode
                # route owns this sample
                continue
            if not file_item.is_first_frame_cached and getattr(
                    file_item, "is_latent_cached", False
            ):
                # the sidecar lives in the item's phase-1 latent cache file;
                # get_latent() is the DTO's public loader for it (it stores
                # the file's 'first_frame_latent' key on the item)
                file_item.get_latent()
            if not file_item.is_first_frame_cached:
                # dataset item with no first-frame sidecar (an image item, or
                # a do_i2v-off cache): the live ctrl_img route owns it
                continue
            # the DTO gates the sidecar behind the public is_first_frame_cached
            # predicate; the tensor itself has no public accessor (the batch
            # collation reads this same field), so read it here and keep the
            # reference -- a later cleanup_latent rebinds the attribute and
            # cannot pull the tensor out from under this round.
            latent = file_item._cached_first_frame_latent
            gen_config.first_frame_latent = latent
            # cached and ctrl_img are mutually exclusive in the holder; the
            # sidecar is now the conditioning, so the control fields must go
            # or the round raises (and the numbered-fields-only guard would
            # see a half-conditioned config).
            gen_config.ctrl_img = None
            gen_config.ctrl_img_1 = None
            gen_config.ctrl_img_2 = None
            gen_config.ctrl_img_3 = None
            print(
                f"[wan22_14b_i2v] staged cached conditioning: sample targets "
                f"dataset item '{file_item.path}'; attached its phase-1 "
                f"first-frame sidecar {tuple(latent.shape)} to "
                f"gen_config.first_frame_latent and cleared ctrl_img "
                f"(cached latents are the conditioning; this round takes "
                f"the no-VAE cached route)"
            )
        return generate_image_config_list

    def _staged_conditioning(self, gen_config, extra, latent_shape):
        """i2v staged conditioning: a fixed 20-channel block [y_mask(4),
        first_frame_latents(16)] appended to the 16-channel noise each denoise
        step, exactly the conditioning the Wan22Pipeline splits out of a 36-channel
        i2v latent. Both conditioning routes share the training fold,
        ``wan_utils.add_first_frame_conditioning_cached`` (the no-VAE cached
        entry for the 36-channel v1 layout): an already-encoded, already-
        normalized (bs, 16, n, h, w) first-frame tensor enters that entry and
        the y_mask/condition fold is written once.

        Routes, decided in this order:
          * cached -- ``extra['first_frame_latents']`` carries the DTO
            first-frame sidecar for a sample that targets a dataset item
            (the sample-round producer puts it on gen_config.first_frame_latent
            and the bridge below hands it to this dict).
            Source of truth is the sidecar: no re-encode, no VAE.
          * ctrl_img -- the sample carries a control-image path. Encoding it
            needs the VAE, which the staged denoise does not keep resident;
            this route loads it through the sanctioned registry route with a
            printed reason and HOLDS it for the round's decode step (one
            load: conditioning + decode; ``decode_staged_samples`` frees it
            through MemoryManager at the round boundary, exactly as it frees
            a vae it loaded itself).
          * null -- neither: a t2v-equivalent round through the i2v weights,
            printed so a round conditioning nothing is never silent.

        A control image paired with cached latents is refused as mutually
        exclusive (cached latents ARE the conditioning; a control image
        would re-encode over it)."""
        bs, channels, t, h, w = latent_shape
        device = self.device_torch

        # holder bridge: the dataset-target producer rode the phase-1 sidecar
        # in on gen_config.first_frame_latent; hand it to the cached route
        # through the model-writable extra dict (the key this method reads),
        # so the existing guards below see exactly one conditioning route.
        carrier = getattr(gen_config, "first_frame_latent", None)
        if carrier is not None:
            if extra is None:
                raise ValueError(
                    "wan22_14b_i2v staged conditioning: gen_config carries a "
                    "first_frame_latent but generate_single_image passed no "
                    "extra dict to hand it to the cached route"
                )
            extra["first_frame_latents"] = carrier

        cached = (extra or {}).get("first_frame_latents", None)
        ctrl_img = getattr(gen_config, "ctrl_img", None)
        if cached is not None and ctrl_img is not None:
            # mutually exclusive: cached latents ARE the conditioning; a
            # control image would encode a second conditioning over them
            raise ValueError(
                "wan22_14b_i2v staged conditioning received both cached "
                "first_frame_latents and a ctrl_img: they are mutually "
                "exclusive (cached latents are the pre-encoded conditioning; "
                "ctrl_img encodes its own first-frame latent). Provide one "
                "or the other, or neither for an unconditioned round."
            )
        if ctrl_img is None:
            # the sample loop reads gen_config.ctrl_img; GenerateImageConfig
            # folds ctrl_img INTO ctrl_img_1, never back. A sample that set
            # only the numbered control fields would otherwise take the null
            # route while the config looks conditioned.
            numbered = [
                name for name in ("ctrl_img_1", "ctrl_img_2", "ctrl_img_3")
                if getattr(gen_config, name, None) is not None
            ]
            if numbered:
                raise ValueError(
                    f"wan22_14b_i2v staged conditioning: the sample set "
                    f"{'/'.join(numbered)} but not ctrl_img, and this model "
                    "reads gen_config.ctrl_img -- set ctrl_img to the control "
                    "image (it folds into ctrl_img_1 by itself), or omit all "
                    "control fields for an unconditioned round."
                )
        if cached is not None:
            encoded = cached.to(device, torch.float32)
            if encoded.ndim == 4:
                # one sidecar row (channels, n, h, w) as phase 1 stores it
                encoded = encoded.unsqueeze(0)
            if encoded.ndim != 5:
                raise ValueError(
                    "wan22_14b_i2v staged conditioning: cached "
                    "first_frame_latents must be (bs, 16, n, h, w) or one "
                    f"row (16, n, h, w), got {encoded.ndim} dims "
                    f"{tuple(encoded.shape)}"
                )
            if encoded.shape[0] != bs:
                encoded = encoded.expand(bs, -1, -1, -1, -1)
            if encoded.shape[1] != channels:
                raise ValueError(
                    f"cached first_frame_latents have {encoded.shape[1]} channels, "
                    f"expected {channels} (the wan_2.1_vae z_dim) for the i2v "
                    "staged conditioning layout"
                )
            if encoded.shape[3] != h or encoded.shape[4] != w:
                raise ValueError(
                    f"cached first_frame_latents cover a {tuple(encoded.shape[3:])} "
                    f"latent grid, this round denoises {(h, w)} (sample "
                    f"{gen_config.width}x{gen_config.height}); the sidecar was "
                    "cached at a different resolution bucket -- match the "
                    "sample width/height to the dataset bucket it was cached at."
                )
            conditioning = self._staged_conditioning_from_latents(
                encoded, bs, channels, t, route="cached"
            )
            return conditioning, None

        if ctrl_img is not None:
            encoded = self._encode_ctrl_img_first_frame(
                ctrl_img, h, w, device=device
            )
            conditioning = self._staged_conditioning_from_latents(
                encoded, bs, channels, t, route="ctrl_img"
            )
            return conditioning, None

        # null conditioning: y_mask 0 (nothing conditioned) and zero latent
        # channels, a t2v-equivalent round through the i2v weights. The route is
        # named and reasoned so an i2v sample round is never silent about
        # conditioning nothing.
        print(
            "[wan22_14b_i2v] staged null conditioning: unconditioned staged "
            "round through i2v weights (no cached first_frame_latents and no "
            "ctrl_img); y_mask 0 and zero conditioning channels; the VAE stays "
            "freed (it streams in only in decode_staged_samples)"
        )
        conditioning = torch.zeros(bs, 20, t, h, w, device=device, dtype=torch.float32)
        return conditioning, None

    def _i2v_blank_fill(self, channels, frames, device, dtype):
        """The blank conditioning-frame fill for this model's latents.

        The fill is the encoder's own output on the ComfyUI gray-padded
        conditioning clip, declared by the vae component class
        (``ENCODED_GRAY`` / ``blank_latent`` in
        toolkit/models/v2/vae/wan.py) and resolved through the vae registry:
        vae_id -> component class -> its constants. One mechanism, no latent
        format table detour. A vae class without measured rows raises --
        zeros are out of distribution for i2v conditioning, so there is no
        silent fallback; the first build per (vae_id, channels, frames)
        prints its source and checksum so the constants behind any sample are
        traceable from the run log."""
        entry = get_vae_entry(type(self).vae_id)
        vae_cls = entry.components["vae"]
        fill = vae_cls.blank_latent(channels, frames, device=device, dtype=dtype)
        key = (type(self).vae_id, int(channels), int(frames), str(dtype))
        logged = getattr(self, "_blank_fill_logged", None)
        if logged is None:
            logged = self._blank_fill_logged = set()
        if key not in logged:
            logged.add(key)
            print(
                f"[wan22_14b_i2v] blank conditioning fill: {vae_cls.__name__}"
                f".ENCODED_GRAY, channels={channels}, frames={frames}, "
                f"checksum={fill.abs().sum().item():.2f} (ComfyUI "
                "gray-padding rows, one per latent-frame index)"
            )
        return fill

    def _staged_conditioning_from_latents(self, encoded, bs, channels, t, route):
        """Fold already-encoded, already-normalized first-frame latents into
        the staged round's 20-channel conditioning block through
        ``add_first_frame_conditioning_cached`` -- the same 36-channel entry
        training uses (16 noisy + 4 y_mask + 16 first-frame). The staged
        denoise owns the noise tensor separately (it concatenates this block
        onto the live latents every step), so the fold runs against a zero
        stand-in for the noisy channels and the block is sliced back out; the
        fold math is written once, here and in get_noise_prediction.

        The per-item temporal guard mirrors training's (1 <= n < t): a row
        that conditions every latent frame leaves the round nothing to
        generate, and no conditioned frame means an empty sidecar. The loss
        mask the cached entry returns is training-side; the staged denoise
        mask is all-ones by design (the conditioning reaches the DiT through
        the channels, not a keep-mask)."""
        n_conditioned = encoded.shape[2]
        if not (1 <= n_conditioned < t):
            raise ValueError(
                f"wan22_14b_i2v staged conditioning ({route} route): the "
                f"first-frame latents span {n_conditioned} latent frames, "
                f"which must be >= 1 and < the round's temporal extent {t}; "
                "conditioning every frame leaves nothing to generate, and "
                "zero conditioned frames conditions nothing."
            )
        if encoded.ndim != 5 or encoded.shape[0] != bs or encoded.shape[1] != channels:
            # checked before the cached entry so the failure names the staged
            # round's expectations (its (h, w) check lives at the route that
            # can name the sample's resolution: the cached branch).
            raise ValueError(
                f"wan22_14b_i2v staged conditioning ({route} route): first-"
                f"frame latents must be (bs={bs}, {channels}, n_frames, h, w) "
                f"on the round's channel count, got shape {tuple(encoded.shape)}."
            )
        noisy_stand_in = torch.zeros(
            bs, channels, t, encoded.shape[3], encoded.shape[4],
            device=encoded.device, dtype=torch.float32,
        )
        conditioned_latent, _loss_mask = add_first_frame_conditioning_cached(
            noisy_stand_in, encoded, [True] * bs,
            blank_fill=self._i2v_blank_fill(
                channels, t, encoded.device, torch.float32
            ),
        )
        conditioning = conditioned_latent[:, channels:]
        print(
            f"[wan22_14b_i2v] staged conditioning: {n_conditioned}/{t} latent "
            f"frames conditioned from {route} first-frame latents (36-ch i2v "
            "layout via add_first_frame_conditioning_cached; y_mask 4 + "
            "first-frame 16 channels)"
        )
        return conditioning

    def _encode_ctrl_img_first_frame(self, ctrl_img, latent_h, latent_w, device):
        """Encode a sample's control image into the normalized first-frame
        latent (1, 16, 1, h, w) the staged fold consumes.

        The encode is ``self.encode_images`` on the wan_2.1_vae registry
        route -- the same call and normalization the phase-1 sidecar writer
        used (toolkit/dataloader_mixins.py writes 'first_frame_latent' as
        ``sd.encode_images(first_frames)``), so a control image and a cached
        sidecar reach the DiT through one contract. The VAE load goes through
        the sanctioned registry route with a printed reason and the vae
        STAYS resident: the round's decode step reuses it (one load:
        conditioning + decode) and ``decode_staged_samples`` frees it through
        MemoryManager at the round boundary."""
        path = str(ctrl_img)
        if os.path.splitext(path)[1].lower() in self._CONTROL_VIDEO_EXTS:
            raise ValueError(
                f"wan22_14b_i2v staged ctrl_img conditioning: '{path}' is a "
                "control video and the i2v DiT conditions on a first-frame "
                "latent. Point ctrl_img at the first frame's image file, or "
                "sample a dataset item that carries a cached first-frame "
                "sidecar (the cached route)."
            )
        print(
            "[wan22_14b_i2v] staged ctrl_img conditioning: loading the VAE "
            "through the wan_2.1_vae registry route to encode the control "
            "image -- the staged denoise phase runs with the VAE freed, so "
            "this is a forced load with a reason. The VAE is held for this "
            "round's decode step (one load: conditioning + decode) and freed "
            "at the round boundary by decode_staged_samples."
        )
        self.load_vae()

        from PIL import Image
        from PIL.ImageOps import exif_transpose
        from torchvision.transforms import functional as TF

        img = Image.open(path)
        img = exif_transpose(img).convert("RGB")
        # dataset pixels enter the encoder as fp32 [-1, 1] (the phase-1
        # sidecar route); TF.to_tensor lands at [0, 1], so rebase.
        pixels = TF.to_tensor(img).to(device, dtype=torch.float32) * 2.0 - 1.0
        scale = self.vae.config.scale_factor_spatial
        target = (latent_h * scale, latent_w * scale)
        if tuple(pixels.shape[-2:]) != target:
            # size the control image to the round's pixel grid, the same
            # bilinear resize the legacy VAE-encode route of
            # add_first_frame_conditioning applies before encoding
            pixels = F.interpolate(
                pixels.unsqueeze(0), size=target, mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        with torch.no_grad():
            first_frame_latents = self.encode_images([pixels])
        # the fold and the staged conditioning run in fp32, matching the
        # cached route's sidecar dtype
        return first_frame_latents.to(torch.float32)

    # i2v train-time conditioning state: reset at the top of every
    # get_noise_prediction call, consumed and cleared by scale_loss (the same
    # mechanism the 5B holder uses).
    _i2v_loss_mask = None

    def _build_i2v_conditioning(
        self,
        latent_model_input: torch.Tensor,
        first_frame_latents: torch.Tensor,
        conditioned_items: list[bool],
        item_names: list[str],
    ):
        """Build the 36-channel i2v DiT input and the token loss mask from the
        cached first-frame latents, per item. The fold math lives in
        ``wan_utils.add_first_frame_conditioning_cached`` (the no-VAE cached
        entry for the 36-channel v1 layout, the cached counterpart of
        add_first_frame_conditioning); this caller validates the conditioned
        sidecars, delegates, and returns ``(conditioned_latent, loss_mask)``.

        Per conditioned item, the sidecar's latent temporal extent
        n_conditioned_frames must satisfy 1 <= n < T (T = the latent temporal
        extent of ``latent_model_input``). A conditioned row masks its sidecar
        frames out of the loss, so:
          * n == 0 conditions nothing (a sidecar that masks no frame is empty);
          * n >= T masks the whole row (that item would contribute zero
            gradient) and is a stale or multi-frame sidecar.
        A fully-masked row cannot arise by construction from a single
        first-frame sidecar (n == 1); equal/over T is rejected here naming the
        item. The batch-level all-zero loss mask is caught in scale_loss.

        Args:
            latent_model_input: (bs, 16, T, H, W) noisy latents
            first_frame_latents: (bs, 16, n, h, w) batched cached sidecars, one
                row per batch item (rows of unconditioned items are collation
                zero-fill and are never read)
            conditioned_items: length-bs bool list, True where the item carries
                a first-frame sidecar
            item_names: length-bs list naming each item (its path) so a bad
                sidecar raises the offending item

        Returns:
            conditioned_latent: (bs, 36, T, H, W) i2v DiT input
            loss_mask: (bs, 1, T, H, W) binary, 0 = conditioned (excluded from
                the loss), 1 = generated token; all-ones rows for unconditioned
                items
        """
        t = latent_model_input.shape[2]
        for item_index, is_conditioned in enumerate(conditioned_items):
            if not is_conditioned:
                continue
            # per-item sidecar slice is (channels, n, h, w); its dim 1 is the
            # conditioned latent temporal extent (the batched tensor's dim 2)
            n_conditioned_frames = first_frame_latents[item_index].shape[1]
            if not (1 <= n_conditioned_frames < t):
                raise ValueError(
                    f"wan22_14b_i2v: conditioned item {item_index} "
                    f"({item_names[item_index]}) has a first-frame sidecar "
                    f"spanning {n_conditioned_frames} latent frames, which must "
                    f"be >= 1 and < the latent temporal extent {t}; a sidecar "
                    "that spans every frame masks the whole row out of the loss "
                    "(zero gradient) and is a stale or multi-frame cache -- "
                    "re-run phase 1 to repopulate the sidecar."
                )
        return add_first_frame_conditioning_cached(
            latent_model_input, first_frame_latents, conditioned_items,
            blank_fill=self._i2v_blank_fill(
                latent_model_input.shape[1],
                t,
                latent_model_input.device,
                latent_model_input.dtype,
            ),
        )

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,
        timestep: torch.Tensor,  # 0 to 1000 scale
        text_embeddings: PromptEmbeds,
        batch: DataLoaderBatchDTO = None,
        **kwargs,
    ):
        # Train-time i2v conditioning goes through the cached-first-frame
        # route (phase 1 writes batch.first_frame_latents next to the latent
        # cache); the VAE stays unloaded during training.
        self._i2v_loss_mask = None
        conditioned_latent = latent_model_input
        if batch is not None:
            latent_model_input = latent_model_input.to(
                self.device_torch, self.torch_dtype
            )
            # The i2v DiT always takes 36 channels. Batches with no
            # conditioned item feed zeroed conditioning channels: y_mask 0
            # marks no latent frame conditioned (v1 convention: 1 =
            # conditioned) and zero latent channels carry no image, so every
            # token is generated -- a t2v-equivalent step through the i2v
            # weights, with nothing excluded from the loss (do_i2v off, or a
            # pure-image do_i2v batch on the t2i route).
            zero_conditioned = True
            if batch.dataset_config.do_i2v:
                # Conditioning is per item: only items that actually carry a
                # cached first-frame sidecar are conditioned. The phase-1
                # sidecar writer is video-gated (the do_i2v latent-cache pass
                # in dataloader_mixins), so image items in a do_i2v dataset
                # never have a sidecar and take the ordinary t2i route --
                # unconditioned input, full loss (5B parity: images do
                # normal t2i). Sidecar presence is read through the public
                # FileItemDTO predicate ``is_first_frame_cached``, the same
                # field the collation uses to stack batch.first_frame_latents
                # and zero-fill the rest.
                file_items = batch.file_items
                if not file_items or len(file_items) != latent_model_input.shape[0]:
                    raise ValueError(
                        "wan22_14b_i2v do_i2v conditioning is decided per item "
                        "and needs one file item per batch item: got "
                        f"{len(file_items) if file_items else 0} file items for "
                        f"a batch of {latent_model_input.shape[0]}"
                    )
                conditioned_items = [
                    file_item.is_first_frame_cached for file_item in file_items
                ]
                item_names = [str(file_item.path) for file_item in file_items]
                for item_index, file_item in enumerate(file_items):
                    if file_item.is_video and not conditioned_items[item_index]:
                        raise ValueError(
                            f"wan22_14b_i2v: video item {item_index} of a do_i2v "
                            "batch has no cached first-frame sidecar, so it cannot "
                            "be conditioned: the phase-1 latent cache wrote no "
                            "first_frame_latent for it. Re-run phase 1 to "
                            "populate the cache -- the VAE is not loaded during "
                            "training."
                        )
                if any(conditioned_items) != (batch.first_frame_latents is not None):
                    # the per-item flags and the stacked sidecar tensor
                    # disagree (file items cleaned up before the step consumed
                    # them, or a ragged batch that never stacks sidecars);
                    # refuse rather than condition the wrong set
                    raise ValueError(
                        "wan22_14b_i2v: per-item first-frame flags disagree with "
                        "the batched sidecar tensor (conditioned items: "
                        f"{sum(conditioned_items)}, first_frame_latents present: "
                        f"{batch.first_frame_latents is not None})"
                    )
                n_conditioned = sum(conditioned_items)
                n_t2i = len(file_items) - n_conditioned
                # Announce once per job, on the first batch that actually
                # conditions: the conditioned/t2i split is a route fact (the
                # loud signal that do_i2v conditioning is live), not a
                # per-step progress line. The text stays what the runtool
                # i2v_conditioned_batch marker regex matches.
                if n_conditioned > 0 and not getattr(
                    self, "_i2v_batch_announced", False
                ):
                    self._i2v_batch_announced = True
                    print(
                        f"[wan22_14b_i2v] do_i2v batch: {n_conditioned}/"
                        f"{len(file_items)} items i2v-conditioned (first-frame "
                        f"sidecar), {n_t2i} unconditioned t2i items (full loss)"
                    )
                if n_conditioned > 0:
                    with torch.no_grad():
                        conditioned_latent, loss_mask = self._build_i2v_conditioning(
                            latent_model_input,
                            batch.first_frame_latents.to(
                                self.device_torch, self.torch_dtype
                            ),
                            conditioned_items,
                            item_names,
                        )
                    # conditioned tokens are clean with timestep 0 and must
                    # not contribute to the loss
                    self._i2v_loss_mask = loss_mask
                    zero_conditioned = False
            if zero_conditioned:
                bs, channels, t, h, w = latent_model_input.shape
                zero_y_mask = torch.zeros(
                    bs, 4, t, h, w,
                    device=self.device_torch, dtype=self.torch_dtype,
                )
                zero_condition = torch.zeros(
                    bs, channels, t, h, w,
                    device=self.device_torch, dtype=self.torch_dtype,
                )
                conditioned_latent = torch.cat(
                    [latent_model_input, zero_y_mask, zero_condition], dim=1
                )

        # The 14B i2v DiT takes a uniform per-batch timestep (the 5B's
        # per-token expanded timesteps belong to its expand_timesteps mode);
        # the conditioning signal is the y_mask channels, not the timestep.
        return super().get_noise_prediction(
            latent_model_input=conditioned_latent,
            timestep=timestep,
            text_embeddings=text_embeddings,
            batch=batch,
            **kwargs,
        )

    def scale_loss(self, loss):
        # zero out the loss on i2v conditioned tokens, renormalized so the loss
        # magnitude matches unconditioned batches (masked mean; ported from the
        # 5B holder). The mask is per item: unconditioned (t2i-route) rows are
        # all ones and contribute every token.
        if self._i2v_loss_mask is not None:
            loss_mask = self._i2v_loss_mask.to(loss.device, dtype=loss.dtype)
            mask_mean = loss_mask.mean()
            if mask_mean == 0:
                # every token in the batch is conditioned: multiplying by the
                # zero mask and dividing by the clamp would yield a silent
                # zero-gradient step. A fully-conditioned batch is a broken
                # first-frame sidecar (n_conditioned_frames >= T), not a valid
                # step, so it raises instead of silently zeroing the loss.
                self._i2v_loss_mask = None
                raise ValueError(
                    "wan22_14b_i2v: the batch's i2v loss mask is all zeros "
                    "(every token conditioned), so this step would contribute "
                    "no gradient -- a fully-conditioned batch is a broken "
                    "first-frame sidecar (n_conditioned_frames >= T); re-run "
                    "phase 1 to repopulate the sidecar cache."
                )
            loss = loss * loss_mask / mask_mean.clamp(min=1e-8)
            self._i2v_loss_mask = None
        return loss
