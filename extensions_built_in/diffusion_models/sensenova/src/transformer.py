"""Door-registered generation half of SenseNova U1.6.

The module math lives in ``model.py`` (shared primitives with the prefix
side); this class adds the comfy door identity so the both-halves file
resolves through the shared resolver. ComfyUI ``diffusion_model.*``
component: only the int8 ConvRot repack is a registered candidate -- the
shipped trainable identity, reachable under the repack repo and the
vendor repo name alike (the entry pins its host repo).
"""

from typing import ClassVar

from .loader import COMFY_REPO, INT8_FILE, VENDOR_REPO
from .model import SenseNovaTransformer as _SenseNovaTransformerBase


class SenseNovaTransformer(_SenseNovaTransformerBase):
    aitk_comfy_repo = COMFY_REPO
    aitk_comfy_weight_names: ClassVar[dict] = {
        # the vendor key names the source repo; the file is the comfy
        # repack, so the entry pins its host repo
        VENDOR_REPO: {"repo": COMFY_REPO, "files": [INT8_FILE]},
        COMFY_REPO: [INT8_FILE],
    }
