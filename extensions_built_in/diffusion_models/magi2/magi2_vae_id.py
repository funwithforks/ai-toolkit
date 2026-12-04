"""stable_audio_open vae_id: the audio-side encoder behind an id.

Video+audio models on the shared ``wan_2.2_vae`` id declare this id as their
``audio_vae_id`` (toolkit/models/phased_load.py): the phase-1 audio gate
loads it after the video vae has freed, the sidecar pass runs, and it frees
again -- the two encoders are never co-resident. What the clip-tied audio
sidecar stores is exactly what the component's ``encode`` returns: fp32
posterior-mean rows.

The component keeps its shipped precision (fp32): the vendored loader takes
no dtype and placement upstream only moves it.
"""

from toolkit.models.vae_registry import VaeEntry, register_vae_entry

from .src.sa_audio_vae import StableAudioOpenVAE


def _load_stable_audio_open_vae(model):
    """-> StableAudioOpenVAE resident on model.vae_device_torch at fp32."""
    model.print_and_status_update("Loading Stable Audio Open VAE")
    return StableAudioOpenVAE.load_to_device(
        model._resolve_comfy_file("audio_vae", StableAudioOpenVAE),
        model.vae_device_torch,
    )


register_vae_entry(
    VaeEntry(
        vae_id="stable_audio_open",
        components={"audio_vae": StableAudioOpenVAE},
        load=_load_stable_audio_open_vae,
    )
)
