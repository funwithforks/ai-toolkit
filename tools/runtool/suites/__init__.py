"""Suite modules are collected here; registry.py imports this once."""

from .h3_train import SUITE as H3_TRAIN
from .attn_micro import SUITE as ATTN_MICRO
from .park_refill import SUITE as PARK_REFILL
from .h3_probe import SUITE as H3_PROBE
from .h3_vae_fixtures import SUITE as H3_VAE_FIXTURES
from .h3_latent_ab import SUITE as H3_LATENT_AB
from .ltx2_train import SUITE as LTX2_TRAIN
from .ltx23_train import SUITE as LTX23_TRAIN
from .flux3_train import SUITE as FLUX3_TRAIN
from .moss_train import SUITE as MOSS_TRAIN
from .qwen38_train import SUITE as QWEN38_TRAIN
from .wan22_train import SUITE as WAN22_TRAIN
from .magi2_phase1 import SUITE as MAGI2_PHASE1
from .sensenova_train import SUITE as SENSENOVA_TRAIN
from .krea2_train import SUITE as KREA2_TRAIN
from .ideogram46_train import SUITE as IDEOGRAM46_TRAIN
from .flux2_vae_probe import SUITE as FLUX2_VAE_PROBE

ALL = (H3_TRAIN, ATTN_MICRO, PARK_REFILL, H3_PROBE, H3_VAE_FIXTURES,
       H3_LATENT_AB,
       LTX2_TRAIN, LTX23_TRAIN, FLUX3_TRAIN, MOSS_TRAIN, QWEN38_TRAIN,
       WAN22_TRAIN, MAGI2_PHASE1, SENSENOVA_TRAIN, KREA2_TRAIN,
       IDEOGRAM46_TRAIN, FLUX2_VAE_PROBE)
