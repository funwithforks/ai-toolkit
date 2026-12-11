"""Door-registered understanding (prefix) half of SenseNova U1.6.

The module math lives in ``model.py`` (shared primitives with the
generation side); this class adds the comfy door identity. ComfyUI
``text_encoders.*`` component: the understanding half rides the same
both-halves file as the transformer, so it registers the same int8
ConvRot candidate under the repack repo and the vendor repo name alike.
Phase 2 loads it (with a printed reason), produces the per-item prompt/
reference K/V, and it is freed at the encode-phase boundary.
"""

from typing import ClassVar

from .loader import COMFY_REPO, INT8_FILE, VENDOR_REPO
from .model import SenseNovaPrefixEncoder as _SenseNovaPrefixEncoderBase


class SenseNovaPrefixEncoder(_SenseNovaPrefixEncoderBase):
    aitk_comfy_repo = COMFY_REPO
    aitk_comfy_weight_names: ClassVar[dict] = {
        # the vendor key names the source repo; the file is the comfy
        # repack, so the entry pins its host repo
        VENDOR_REPO: {"repo": COMFY_REPO, "files": [INT8_FILE]},
        COMFY_REPO: [INT8_FILE],
    }
