"""MAGI-2 extension: video+audio flow-matching trainer components."""

from .magi2_model import Magi2Model

# registers the "stable_audio_open" vae_id entry (audio side; the video side
# is the fork's registered "wan_2.2_vae")
from . import magi2_vae_id  # noqa: F401
