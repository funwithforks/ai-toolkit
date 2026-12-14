"""ideogram46_train suite: Ideogram 4.6 phased-loading acceptance.

Three arms, one pass each (contract lines, not speed):
  cold t2i   -- full run; expect sidecar/embed cache writes, projection
                load+release prints, transformer-only phase 3.
  warm t2i   -- same config; expect vae_skip/te_skip/fixed_cache (warm
                contract) and NO projection load.
  edit cold  -- config_patch datasets[0].control_path="control"; expect
                the control-reference sidecar pass writing
                <stem>.ctrl_ideogram4.6_refs.safetensors and the printed
                caching line.

All generic machinery lives in tools/runtool/trainer_kit.py. Model
switches: quantize/qtype route to the model config (the door ranks the
shipped int8 convrot file when convrot8 is asked, bf16 otherwise). The
projection component prints are declared as markers (the phase-2
model-owned load with reason and the boundary release).

Job naming (kit mechanism): I46_<kind>_<dataset>_bs<N>[_<flags>]_v<N>.
Datasets are tool-owned (rt_-prefixed); the edit arm's dataset carries a
control/ subfolder of the same basenames.
"""

from ..registry import Param
from ..trainer_kit import TrainerKit

_M = "config.process[0].model"

_kit = TrainerKit(
    namespace="I46",
    module="tools.runtool.suites.ideogram46_train",
    extra_params={
        "quantize": Param(
            "bool", default=True,
            desc="model.quantize: with qtype convrot8 the door ranks the "
                 "shipped int8 convrot files (they load as-is, zero "
                 "quantization work); false loads the bf16 files",
        ),
        "qtype": Param(
            "enum", default="convrot8", choices=("convrot8", "auto"),
            desc="model.qtype: convrot8 ranks *convrot* files first; auto "
                 "keeps the precision-agnostic ranking (bf16 first)",
        ),
    },
    switches={
        "quantize": _M + ".quantize",
        "qtype": _M + ".qtype",
    },
    extra_flags=lambda params: [
        *([] if params.get("quantize", True) else ["nofp8"]),
        *([] if params.get("qtype", "convrot8") == "convrot8"
          else ["qtype_" + params["qtype"]]),
    ],
    extra_markers={
        # model-owned phase-2 projection: loaded with a reason, freed at
        # the boundary (never in a warm run, never in phase 3)
        "proj_load": r"Loading text projection - (?P<reason>.+)",
        "proj_release": r"Text projection released - embed caches carry",
        # phase-1 reference sidecar pass (control-reference caching)
        "ctrl_ref_pass": r"Caching control reference latents for",
        # the borrowed-VAE exception must NOT fire when sidecars are healthy
        "ctrl_ref_borrow": r"Control reference latent not cached - borrowing",
        # 4.6 transformer rail: derived config + projection dropped on load
        "dit_46_rail": r"ideogram4\.6",
        # assistant/ARA training adapter attached while quantizing from the
        # full-precision weights (model_config.accuracy_recovery_adapter ->
        # qtype|ara policy; print from OstrisModelMixin.aitk_post_load)
        "ara_quantize": r"Quantizing with accuracy recovery adapter",
    },
)


SUITE = _kit.suite(
    suite_id="ideogram46_train",
    variants=("v1",),
    timeout_s=6 * 3600,
    desc="Ideogram 4.6 phased-loading acceptance (run.py, sqlite metrics): "
         "cold/warm cache contract, reference sidecars, projected embed rail",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
