"""MAGI-2 dataset geometry constants, the frame-grid snapper, and the
packed-row forward assembly shared by training and the sample path.

The video side is the Wan2.2 TI2V 48-channel VAE: spatial /16, causal
temporal /4 (1 + (t-1)//4 latent frames), so training frame counts must
land on the 4k+1 grid. The audio side is Stable Audio Open: 44.1 kHz
stereo, 2048 samples per latent row, and the training grid carries two
audio rows per video frame (25 rows/s at the 12.5 fps dataset
convention; the 512/441 waveform stretch that maps 3528 native samples
per frame onto 4096 is producer-side and lives with the model's
``encode_audio``).

``get_coords`` and ``sinusoidal_embedding_1d`` are vendored from the
producer release, ``inference/model/magi2_preview.py`` :869 and :2158
(Apache-2.0, Copyright (c) 2026 SandAI), verbatim. ``build_stream_inputs``
follows the producer packer (``inference/pipeline/preview_data_proxy.py``
SingleData/process_input, patch 1x1x1, preview config defaults
``spatial_rope_interpolation="extra"``, ``time_channel_dim=64``,
``add_time_token=False``): rows video|audio|text into ``[S, 5120]`` fp32
with the raw widths in the leading columns (48/64/5120), coords with
audio at its own time grid and text at negative time, and the per-token
sigma carried in the sinusoidal time channels the model reads.
"""

import math

import torch

# dataset-side video convention of the MAGI-2 preview stack
VIDEO_FPS = 12.5

# Wan2.2 TI2V 48-ch VAE (the fork's wan_2.2_vae registry id)
LATENT_CHANNELS = 48
LATENT_SPATIAL = 16  # H, W divide by this
LATENT_TEMPORAL = 4  # causal: t_latent = 1 + (t-1)//4

# Stable Audio Open encoder
AUDIO_SAMPLE_RATE = 44100
AUDIO_HOP = 2048  # samples per latent row (strides 2*4*4*8*8 product)
AUDIO_LATENT_CHANNELS = 64
AUDIO_ROWS_PER_FRAME = 2  # the DiT audio token grid: L = 2 * num_frames
NATIVE_SAMPLES_PER_FRAME = AUDIO_SAMPLE_RATE // int(VIDEO_FPS)  # 3528

# producer DataProxyConfig.time_channel_dim for the preview release
# (inference/common/magi2_config.py:173); the model reads sigma through
# these leading per-token channels
TIME_CHANNEL_DIM = 64


def align_num_frames_down(num_frames: int) -> int:
    """Largest 4k+1 count <= num_frames (1 -> 1, 5..8 -> 5, 9..12 -> 9).

    Module-level so FileItemDTO can hold it as a picklable snapper; the
    generic compute_auto_frame_count defers to it instead of the
    temporal_compression*n + 1 default math."""
    return max(0, num_frames - 1) // LATENT_TEMPORAL * LATENT_TEMPORAL + 1


def audio_row_count(num_frames: int) -> int:
    """Cached audio rows a clip with ``num_frames`` (4k+1) carries."""
    return num_frames * AUDIO_ROWS_PER_FRAME


Coords = tuple


# ---------------------------------------------------------------------------
# vendored from producer inference/model/magi2_preview.py:869 (Apache-2.0,
# Copyright (c) 2026 SandAI) -- verbatim.
# ---------------------------------------------------------------------------

def get_coords(
    shape: Coords,
    ref_feat_shape: Coords,
    offset_thw: Coords = (0, 0, 0),
    device: "torch.device | None" = None,
    dtype: torch.dtype = torch.float32,
    time_positions: "torch.Tensor | None" = None,
):
    """
    Build the feature-grid coordinates together with their original and reference size metadata.
    Args:
        feat_shape: [T, H, W] original feature-map size
        ref_feat_shape: [T_ref, H_ref, W_ref] reference feature-map size
        device: device the coordinate tensors live on
        time_positions: optional 1D tensor (length == ori_t) used in place of the default arange(ori_t)
                        as the time-dimension coordinates. Together with ref_t == ori_t this bypasses the linear rescale.
    Returns:
        coords: tensor of shape (T*H*W, 9) containing (t, h, w, T, H, W, ref_T, ref_H, ref_W)
    """
    if device is None:
        device = torch.device("cpu")  # producer default, hoisted for the linter
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape

    offset_t, offset_h, offset_w = offset_thw
    # build the index ranges
    if time_positions is None:
        time_rng = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
    else:
        time_rng = time_positions.to(device=device, dtype=dtype) + offset_t
    height_rng = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
    width_rng = torch.arange(ori_w, device=device, dtype=dtype) + offset_w

    # meshgrid to build the 3D grid (T, H, W)
    time_grid, height_grid, width_grid = torch.meshgrid(
        time_rng, height_rng, width_rng, indexing="ij"
    )

    # stack and flatten
    coords_grid = torch.stack([time_grid, height_grid, width_grid], dim=-1)
    coords_flat = coords_grid.reshape(-1, 3)

    # build and stack the size metadata
    meta = torch.tensor(
        [ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], device=device, dtype=dtype
    )
    meta_expanded = meta.expand(coords_flat.size(0), -1)

    return torch.cat([coords_flat, meta_expanded], dim=-1)


# ---------------------------------------------------------------------------
# vendored from producer inference/model/magi2_preview.py:2158 (Apache-2.0,
# Copyright (c) 2026 SandAI) -- verbatim.
# ---------------------------------------------------------------------------

def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=position.device)
        / half
    )
    args = position[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


# ---------------------------------------------------------------------------
# single-sample packed forward assembly (producer packer semantics, see
# module docstring). patch 1x1x1 makes img2tokens an identity rearrange, so
# the rows are the raw latent frames/features with widths in the leading
# columns; the model's own adapters embed them.
# ---------------------------------------------------------------------------

def build_stream_inputs(
    video_t: torch.Tensor,
    audio_t: "torch.Tensor | None",
    txt_feat: torch.Tensor,
    sigma: torch.Tensor,
    *,
    video_channels: int,
    audio_channels: int,
    text_channels: int,
    time_channel_dim: int = 64,
):
    """One sample -> the transformer's five inputs.

    ``video_t`` [48, T, h, w] (already noised), ``audio_t`` [L, 64] or None
    (already noised; None carries no audio rows), ``txt_feat`` [St, 5120]
    (St may be 0 -- the empty-caption true unconditional), ``sigma`` scalar
    tensor (both streams share it; forward ODE x_t=(1-s)x0+s*noise).

    Returns ``(x, coords_mapping, modality_mapping, varlen_handler,
    time_token_sequence)`` matching ``Magi2Transformer.forward``: rows
    video|audio|text into ``[S, text_channels]`` fp32 with the raw widths
    leading, coords from ``get_coords`` (video grid self-ref, audio ref_T
    ``(L-1)//8+1``, text at negative time ``-St..-1``), int32 modality map
    over ``Modality``, single-segment ``VarlenHandler`` ``[0, S]``, and the
    per-token sigma in sinusoidal time channels (video/audio rows at
    ``sigma``, text rows 0 -- producer time_token_sequence recipe). The
    caller splits the output rows back with the returned lengths tuple.
    """
    from .magi2_dit import Modality, VarlenHandler

    _, T, h, w = video_t.shape
    device = video_t.device
    Sv = T * h * w
    Sa = 0 if audio_t is None else int(audio_t.shape[0])
    St = int(txt_feat.shape[0])
    S = Sv + Sa + St

    x = torch.zeros(S, text_channels, dtype=torch.float32, device=device)
    x[:Sv, :video_channels] = video_t.permute(1, 2, 3, 0).reshape(Sv, video_channels)
    if Sa:
        x[Sv:Sv + Sa, :audio_channels] = audio_t
    if St:
        x[Sv + Sa:, :] = txt_feat

    mapping = torch.empty(S, dtype=torch.int32, device=device)
    mapping[:Sv] = int(Modality.VIDEO)
    if Sa:
        mapping[Sv:Sv + Sa] = int(Modality.AUDIO)
    if St:
        mapping[Sv + Sa:] = int(Modality.TEXT)

    coords = [get_coords((T, h, w), (T, h, w), device=device, dtype=torch.float32)]
    if Sa:
        # producer grid (preview_data_proxy time_positions): multi-frame
        # clips put audio rows on the physical 25 Hz axis,
        # arange(L) * 8/25; single-frame images keep the row index
        audio_tp = (torch.arange(Sa, device=device, dtype=torch.float32)
                    * 8.0 / 25.0) if T > 1 else None
        coords.append(get_coords(
            (Sa, 1, 1), ((Sa - 1) // 8 + 1, 1, 1),
            device=device, dtype=torch.float32, time_positions=audio_tp))
    if St:
        coords.append(get_coords(
            (St, 1, 1), (1, 1, 1), offset_thw=(-St, 0, 0),
            device=device, dtype=torch.float32))
    coords_mapping = torch.cat(coords, dim=0)

    cu = torch.tensor([0, S], dtype=torch.int32, device=device)
    vh = VarlenHandler(cu_seqlens_q=cu, cu_seqlens_k=cu,
                       max_seqlen_q=S, max_seqlen_k=S)

    tts = None
    if time_channel_dim > 0:
        s = sigma.reshape(()).to(device, torch.float32)
        parts = [torch.full((Sv,), float(s), device=device, dtype=torch.float32)]
        if Sa:
            parts.append(torch.full((Sa,), float(s), device=device,
                                    dtype=torch.float32))
        if St:
            parts.append(torch.zeros(St, device=device, dtype=torch.float32))
        tts = sinusoidal_embedding_1d(time_channel_dim, torch.cat(parts))

    return (x, coords_mapping, mapping, vh, tts), (Sv, Sa, St)
