import torch
import torch.nn.functional as F


def add_first_frame_conditioning(
    latent_model_input,
    first_frame,
    vae
):
    """
    Adds first frame conditioning to a video diffusion model input.

    Args:
        latent_model_input: Original latent input (bs, channels, num_frames, height, width)
        first_frame: Tensor of first frame to condition on (bs, channels, height, width)
        vae: VAE model for encoding the conditioning

    Returns:
        conditioned_latent: The complete conditioned latent input (bs, 36, num_frames, height, width)
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    vae_scale_factor_temporal = 2 ** sum(vae.temperal_downsample)

    # Get number of frames from latent model input
    _, _, num_latent_frames, _, _ = latent_model_input.shape

    # Calculate original number of frames
    # For n original frames, there are (n-1)//4 + 1 latent frames
    # So to get n: n = (num_latent_frames-1)*4 + 1
    num_frames = (num_latent_frames - 1) * 4 + 1
    
    if len(first_frame.shape) == 3:
        # we have a single image
        first_frame = first_frame.unsqueeze(0)
    
    # if it doesnt match the batch size, we need to expand it
    if first_frame.shape[0] != latent_model_input.shape[0]:
        first_frame = first_frame.expand(latent_model_input.shape[0], -1, -1, -1)
        
    # resize first frame to match the latent model input
    vae_scale_factor = vae.config.scale_factor_spatial
    first_frame = F.interpolate(
        first_frame,
        size=(latent_model_input.shape[3] * vae_scale_factor, latent_model_input.shape[4] * vae_scale_factor),
        mode='bilinear',
        align_corners=False
    )

    # Add temporal dimension to first frame
    first_frame = first_frame.unsqueeze(2)

    # Create video condition with first frame and zeros for remaining frames
    zero_frame = torch.zeros_like(first_frame)
    video_condition = torch.cat([
        first_frame,
        *[zero_frame for _ in range(num_frames - 1)]
    ], dim=2)

    # Prepare for VAE encoding (bs, channels, num_frames, height, width)
    # video_condition = video_condition.permute(0, 2, 1, 3, 4)

    # Encode with VAE
    latent_condition = vae.encode(
        video_condition.to(device, dtype)
    ).latent_dist.sample()
    latent_condition = latent_condition.to(device, dtype)
    
    latents_mean = (
        torch.tensor(vae.config.latents_mean)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(device, dtype)
    )
    latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
        device, dtype
    )
    latent_condition = (latent_condition - latents_mean) * latents_std
    

    # Create mask: 1 for conditioning frames, 0 for frames to generate
    batch_size = first_frame.shape[0]
    latent_height = latent_condition.shape[3]
    latent_width = latent_condition.shape[4]

    # Initialize mask for all frames
    mask_lat_size = torch.ones(
        batch_size, 1, num_frames, latent_height, latent_width)

    # Set all non-first frames to 0
    mask_lat_size[:, :, list(range(1, num_frames))] = 0

    # Special handling for first frame
    first_frame_mask = mask_lat_size[:, :, 0:1]
    first_frame_mask = torch.repeat_interleave(
        first_frame_mask, dim=2, repeats=vae_scale_factor_temporal)

    # Combine first frame mask with rest
    mask_lat_size = torch.concat(
        [first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)

    # Reshape and transpose for model input
    mask_lat_size = mask_lat_size.view(
        batch_size, -1, vae_scale_factor_temporal, latent_height, latent_width)
    mask_lat_size = mask_lat_size.transpose(1, 2)
    mask_lat_size = mask_lat_size.to(device, dtype)

    # Combine conditioning with latent input
    first_frame_condition = torch.concat(
        [mask_lat_size, latent_condition], dim=1)
    conditioned_latent = torch.cat(
        [latent_model_input, first_frame_condition], dim=1)

    return conditioned_latent


def add_first_frame_conditioning_v22(
    latent_model_input,
    first_frame=None,
    vae=None,
    last_frame=None,
    first_frame_latents=None,
):
    """
    Overwrites first few time steps in latent_model_input with VAE-encoded first_frame,
    and returns the modified latent + binary mask (0=conditioned, 1=noise).

    Args:
        latent_model_input: torch.Tensor of shape (bs, 48, T, H, W)
        first_frame: torch.Tensor of shape (bs, 3, H*scale, W*scale)
        vae: VAE model with .encode() and .config.latents_mean/std
        first_frame_latents: optional pre-encoded, normalized first frame latents of
            shape (bs, 48, 1, H, W); skips the VAE encode when provided

    Returns:
        latent: (bs, 48, T, H, W) - modified input latent
        mask: (bs, 1, T, H, W) - binary mask
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    bs, _, T, H, W = latent_model_input.shape
    scale = vae.config.scale_factor_spatial
    target_h = H * scale
    target_w = W * scale

    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device, dtype)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device, dtype)

    if first_frame_latents is not None:
        # cached latents are already encoded and normalized
        encoded = first_frame_latents.to(device, dtype)
        if encoded.ndim == 4:
            encoded = encoded.unsqueeze(0)
        if encoded.shape[0] != bs:
            encoded = encoded.expand(bs, -1, -1, -1, -1)
    else:
        # Ensure shape
        if first_frame.ndim == 3:
            first_frame = first_frame.unsqueeze(0)
        if first_frame.shape[0] != bs:
            first_frame = first_frame.expand(bs, -1, -1, -1)

        # Resize and encode
        first_frame_up = F.interpolate(first_frame, size=(target_h, target_w), mode="bilinear", align_corners=False)
        first_frame_up = first_frame_up.unsqueeze(2)  # (bs, 3, 1, H, W)
        encoded = vae.encode(first_frame_up).latent_dist.sample().to(dtype).to(device)

        # Normalize
        encoded = (encoded - mean) * std

    # Replace in latent
    latent = latent_model_input.clone()
    latent[:, :, :encoded.shape[2]] = encoded  # typically first frame: [:, :, 0]

    # Mask: 0 where conditioned, 1 otherwise
    mask = torch.ones(bs, 1, T, H, W, device=device, dtype=dtype)
    mask[:, :, :encoded.shape[2]] = 0.0
    
    if last_frame is not None:
        # If last_frame is provided, encode it similarly
        last_frame_up = F.interpolate(last_frame, size=(target_h, target_w), mode="bilinear", align_corners=False)
        last_frame_up = last_frame_up.unsqueeze(2)
        last_encoded = vae.encode(last_frame_up).latent_dist.sample().to(dtype).to(device)
        last_encoded = (last_encoded - mean) * std
        latent[:, :, -last_encoded.shape[2]:] = last_encoded  # replace last
        mask[:, :, -last_encoded.shape[2]:] = 0.0  #
        # Ensure mask is still binary
        mask = mask.clamp(0.0, 1.0)

    return latent, mask


def add_first_frame_conditioning_cached(
    latent_model_input,
    first_frame_latents,
    conditioned_items,
    blank_fill,
):
    """Channel-concat cached first-frame latents into the 36-channel i2v v1
    DiT layout per item and return the token loss mask -- no VAE.

    This is the cached-latent entry for the 36-channel v1 layout
    (16 noisy + 4 conditioning mask + 16 first-frame latents). It is the
    no-VAE counterpart of :func:`add_first_frame_conditioning` (:54-111):
    instead of encoding a control image with the VAE, it consumes latents the
    phase-1 cache already encoded and normalized, the cached parameter
    convention of :func:`add_first_frame_conditioning_v22` (:121, :148-154) --
    the sidecars arrive already encoded and normalized, so no encode and no
    mean/std normalization run here.

    Blank conditioning frames (every latent frame past the sidecar's rows)
    are filled with ``blank_fill``, the vae's encoded gray-padding content --
    never zeros. A working wan i2v pipeline builds the
    conditioning block as one VAE encode of ``[first_frame, 0.5-gray, ...]``
    (ComfyUI's WanImageToVideo pads the clip with mid-gray), so
    frames 1+ always carry encoded-padding content; the cached route carries
    that content from the vae component class's ``ENCODED_GRAY`` rows
    (toolkit/models/v2/vae/wan.py, ``WanVAE.blank_latent``): the encoder's own
    output on a gray-padded clip, per latent-frame index (the padding encodes
    far from zero raw latent).
    Zero-fill is out-of-distribution for the shipped weights on every frame
    it touches, training included, so the parameter is required.

    The y_mask / loss_mask fold follows :func:`add_first_frame_conditioning`
    :85-111. For first-frame-only conditioning on a 4n+1 frame clip (the frame
    snapper keeps wan clips at 4n+1) that per-original-frame fold -- ones at
    frame 0, repeat_interleave by the temporal scale 4, view/transpose --
    collapses to the complement of the binary latent-frame mask in
    :func:`add_first_frame_conditioning_v22` (:174-176), broadcast over the 4
    temporal sub-slot channels. y_mask marks an item's conditioned latent
    frames (1 = conditioned, 0 = to generate); the token loss mask is its
    complement (0 = conditioned/excluded, 1 = generated token).

    Conditioning is applied per item: only the items flagged True in
    ``conditioned_items`` take a conditioned row. An unconditioned item (an
    image item in a do_i2v dataset, the t2i route) keeps y_mask 0, zero
    latent_condition channels, and an all-ones loss-mask row, so every one of
    its tokens carries loss. Because conditioning is per item, ``first_frame_latents``
    must arrive batched with one distinct row per item (rows of unconditioned
    items are collation zero-fill and are never read); the batch-uniform
    broadcast of :func:`add_first_frame_conditioning_v22` is deliberately not
    used here, since it would give every conditioned item the same sidecar.

    Args:
        latent_model_input: (bs, 16, T, H, W) noisy latents
        first_frame_latents: (bs, 16, n, h, w) batched cached sidecars already
            VAE-encoded and normalized by the phase-1 cache
        conditioned_items: length-bs bool list, True where the item carries a
            first-frame sidecar
        blank_fill: the vae's normalized gray-padding constant for this
            model's latents, (1, 16, 1, 1, 1) or (16,) (see ``blank_latent``
            on the vae component class in toolkit/models/v2/vae/wan.py);
            fills every conditioning frame
            past the sidecar's rows on conditioned items

    Returns:
        conditioned_latent: (bs, 36, T, H, W) i2v DiT input
        loss_mask: (bs, 1, T, H, W) binary, 0 = conditioned (excluded from the
            loss), 1 = generated token; all-ones rows for unconditioned items
    """
    device = latent_model_input.device
    dtype = latent_model_input.dtype
    bs, channels, t, h, w = latent_model_input.shape

    encoded = first_frame_latents
    if encoded.ndim != 5 or encoded.shape[0] != bs:
        raise ValueError(
            "first_frame_latents must be batched one row per item "
            f"(bs, {channels}, n_frames, h, w), got shape "
            f"{tuple(encoded.shape)} for a batch of {bs}; conditioning is "
            "decided per item, so a shared or unbatched sidecar is not valid"
        )
    if encoded.shape[1] != channels:
        raise ValueError(
            f"cached first_frame_latents have {encoded.shape[1]} channels, "
            f"expected {channels} (the wan_2.1_vae z_dim) for the 36-channel "
            "i2v conditioning layout"
        )
    if len(conditioned_items) != bs:
        raise ValueError(
            f"conditioned_items has {len(conditioned_items)} entries, "
            f"expected one per batch item ({bs})"
        )

    # the vae's encoded gray-padding content, broadcastable over (channels, t,
    # h, w) with one row per latent-frame index (WanVAE.blank_latent);
    # validated here so a wrong-model fill dies at the fold, not in the DiT
    blank = blank_fill.to(device, dtype)
    if blank.ndim == 1:
        blank = blank.view(1, -1, 1, 1, 1)
    if blank.ndim != 5 or blank.shape[1] != channels or blank.shape[2] not in (1, t):
        raise ValueError(
            f"blank_fill must be (1, {channels}, {t}, 1, 1) (per-frame, from "
            f"blank_latent), (1, {channels}, 1, 1, 1) (broadcast), or "
            f"({channels},), got {tuple(blank_fill.shape)}"
        )

    # binary latent-frame mask per item, mirrors add_first_frame_conditioning_v22
    # :174-176 (0 = conditioned, 1 = noise); unconditioned items keep all ones,
    # zero y_mask, and zero latent_condition (the full-loss t2i row)
    loss_mask = torch.ones(bs, 1, t, h, w, device=device, dtype=dtype)
    y_mask = torch.zeros(bs, 4, t, h, w, device=device, dtype=dtype)
    latent_condition = torch.zeros(
        bs, channels, t, h, w, device=device, dtype=dtype
    )

    n_conditioned_frames = encoded.shape[2]
    for item_index, is_conditioned in enumerate(conditioned_items):
        if not is_conditioned:
            continue
        loss_mask[item_index, :, :n_conditioned_frames] = 0.0
        y_mask[item_index, :, :n_conditioned_frames] = 1.0
        latent_condition[item_index, :, :n_conditioned_frames] = encoded[item_index]
        # frames past the sidecar carry the encoded-padding content, matching
        # what one encode of [first_frame, 0.5-gray, ...] puts there (per-frame
        # rows index the absolute latent frame; a broadcast row fills them
        # all); the unconditioned rows above stay all-zero (condition nothing)
        if n_conditioned_frames < t:
            if blank.shape[2] == t:
                latent_condition[item_index, :, n_conditioned_frames:] = blank[
                    0, :, n_conditioned_frames:
                ]
            else:
                latent_condition[item_index, :, n_conditioned_frames:] = blank[0, :, :1]

    conditioned_latent = torch.cat(
        [latent_model_input, y_mask, latent_condition], dim=1
    )
    return conditioned_latent, loss_mask