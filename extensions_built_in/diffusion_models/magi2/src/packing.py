"""MAGI-2 dataset geometry constants and the frame-grid snapper.

The video side is the Wan2.2 TI2V 48-channel VAE: spatial /16, causal
temporal /4 (1 + (t-1)//4 latent frames), so training frame counts must
land on the 4k+1 grid. The audio side is Stable Audio Open: 44.1 kHz
stereo, 2048 samples per latent row, and the training grid carries two
audio rows per video frame (25 rows/s at the 12.5 fps dataset
convention; the 512/441 waveform stretch that maps 3528 native samples
per frame onto 4096 is producer-side and lives with the model's
``encode_audio``).
"""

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


def align_num_frames_down(num_frames: int) -> int:
    """Largest 4k+1 count <= num_frames (1 -> 1, 5..8 -> 5, 9..12 -> 9).

    Module-level so FileItemDTO can hold it as a picklable snapper; the
    generic compute_auto_frame_count defers to it instead of the
    temporal_compression*n + 1 default math."""
    return max(0, num_frames - 1) // LATENT_TEMPORAL * LATENT_TEMPORAL + 1


def audio_row_count(num_frames: int) -> int:
    """Cached audio rows a clip with ``num_frames`` (4k+1) carries."""
    return num_frames * AUDIO_ROWS_PER_FRAME
