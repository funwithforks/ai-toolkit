"""MAGI-2 phase-1 holder: video+audio flow-matching model on the fork's
phased-loading contract.

Video latents resolve through the registry's existing ``wan_2.2_vae`` id
(the 48-channel Wan2.2 TI2V vae) so every model declaring it shares one
cache namespace; clip audio encodes through the second identity
(``audio_vae_id``) into the clip-tied sidecar. Transformer and text-encoder
loads are not implemented: a job runs with ``train.phases: [1]`` (later
``[1, 2]``) until those phases land, and reaching their stubs refuses loudly.
"""

import torch

from toolkit.models.base_model import BaseModel
from toolkit.models.phased_load import PhasedLoadMixin

from .src import packing


class Magi2Model(PhasedLoadMixin, BaseModel):
    arch = "magi2"
    display_name = "MAGI-2"
    # video side: the fork's registered 48-ch Wan2.2 TI2V vae (shared id)
    vae_id = "wan_2.2_vae"
    # audio side: Stable Audio Open, loaded in its own phase-1 pass
    audio_vae_id = "stable_audio_open"

    def __init__(
        self,
        device,
        model_config,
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
        self.audio_vae = None

    # -- dataset geometry ----------------------------------------------------

    def get_bucket_divisibility(self):
        # Wan2.2 TI2V 48-ch VAE spatial compression (H, W divide by this)
        return packing.LATENT_SPATIAL

    def get_frame_count_snapper(self):
        # auto_frame_count: snap dataset clips down to the VAE's 4n+1 grid
        return packing.align_num_frames_down

    # -- audio side ----------------------------------------------------------

    @torch.no_grad()
    def encode_audio(self, audio_data_list):
        """[{"waveform": (C, samples), "sample_rate": int, "num_frames": int},
        ...] -> packed audio rows (B, 2*frames, 64) fp32.

        The MAGI-2 preview producer's math step by step: resample to
        44.1 kHz, mono -> stereo (extra channels dropped), then
        Fourier-resample the window to ``num_frames * 2 * 2048`` samples --
        the 512/441 encoder-grid alignment (3528 native samples per frame at
        12.5 fps -> 4096 = two latent rows at the encoder's 2048-sample
        hop). Encode through the audio vae (posterior mean) and transpose to
        row-major. What this returns is the bytes the sidecar stores, so no
        rounding happens here."""
        import torchaudio
        from scipy.signal import resample

        audio_vae = self.audio_vae
        if audio_vae is None:
            raise RuntimeError(
                "magi2: encode_audio needs the audio vae resident; the "
                "phase-1 audio gate owns its load and release"
            )
        if audio_vae.device == torch.device("cpu"):
            audio_vae.to(self.device_torch)

        rows_list = []
        for audio_data in audio_data_list:
            num_frames = int(audio_data["num_frames"])
            if num_frames < 1 or (num_frames - 1) % packing.LATENT_TEMPORAL != 0:
                raise ValueError(
                    f"num_frames={num_frames} is not on the 4n+1 grid; the "
                    "frame-count snapper should have produced a valid count"
                )
            waveform = audio_data["waveform"].to(torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.shape[0] == 1:
                waveform = waveform.repeat(2, 1)
            elif waveform.shape[0] > 2:
                waveform = waveform[:2]
            sample_rate = int(audio_data["sample_rate"])
            if sample_rate != packing.AUDIO_SAMPLE_RATE:
                waveform = torchaudio.functional.resample(
                    waveform, sample_rate, packing.AUDIO_SAMPLE_RATE
                )
            target_samples = packing.audio_row_count(num_frames) * packing.AUDIO_HOP
            if waveform.shape[-1] != target_samples:
                # Fourier resample to the encoder grid (identity ratio skips
                # the FFT round trip)
                waveform = torch.from_numpy(
                    resample(waveform.numpy(), target_samples, axis=-1)
                )
            z = audio_vae.encode(waveform.unsqueeze(0).to(audio_vae.device))
            rows = z.squeeze(0).transpose(0, 1)  # (L, 64)
            if rows.shape[0] != packing.audio_row_count(num_frames):
                raise RuntimeError(
                    f"audio rows {rows.shape[0]} != 2*frames "
                    f"{packing.audio_row_count(num_frames)} after encode"
                )
            rows_list.append(rows)

        max_len = max(r.shape[0] for r in rows_list)
        padded = [
            torch.nn.functional.pad(r, (0, 0, 0, max_len - r.shape[0]))
            for r in rows_list
        ]
        return torch.stack(padded).to(self.device_torch)

    # -- phases 2/3 (not implemented) ----------------------------------------

    def _load_text_encoder(self):
        raise NotImplementedError(
            "MAGI-2 text encoder loading is not implemented; run with "
            "train.phases: [1] until phase 2 lands"
        )

    def _load_transformer(self):
        raise NotImplementedError(
            "MAGI-2 transformer loading is not implemented; run with "
            "train.phases: [1] (at most [1, 2]) until phase 3 lands"
        )
