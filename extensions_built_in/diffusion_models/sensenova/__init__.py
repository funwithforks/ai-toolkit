"""SenseNova-U1.6-8B-MoT diffusion model extension package."""

# registers the "sensenova_u16" vae_id entry (pixel-space identity FakeVAE)
from . import sensenova_vae_id  # noqa: F401
from .sensenova import SenseNovaModel

__all__ = ["SenseNovaModel"]
