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
        "int8_bwd": Param(
            "bool", default=True,
            desc="model_kwargs.int8_bwd: dequant-free int8 STE input-gradient "
                 "backward on the convrot linears (the krea2/H3 rail); false "
                 "runs the eager backward (bf16 dequantized weight GEMMs)",
        ),
        "int8_epi_dot": Param(
            "bool", default=False,
            desc="model_kwargs.int8_epi_dot: tensor-core (tl.dot) lora-fold "
                 "epilogue on the convrot linears; default off -- this model "
                 "SIGBUS-faulted inside that kernel in testing",
        ),
        "varlen_attn": Param(
            "enum", default="native", choices=("native", "varlen"),
            desc="model_kwargs.attention_backend: varlen runs the packed "
                 "flash kernels over the segment groups; native keeps the "
                 "masked SDPA path (wired with the ideogram varlen rail)",
        ),
        "sol3_attn": Param(
            "bool", default=False,
            desc="model_kwargs.sol3_attn: sparse sol3 joint-walk overlay for "
                 "no-grad sampling forwards above the measured token gate; "
                 "training steps keep the varlen rail either way",
        ),
        "sol3_fp8": Param(
            "bool", default=False,
            desc="model_kwargs.sol3_fp8: quantize the sol3 walk keys/values "
                 "to fp8e4nv (per-channel); the dense prefix pass stays bf16",
        ),
    },
    switches={
        "quantize": _M + ".quantize",
        "qtype": _M + ".qtype",
        "int8_bwd": _M + ".model_kwargs.int8_bwd",
        "int8_epi_dot": _M + ".model_kwargs.int8_epi_dot",
        "varlen_attn": _M + ".model_kwargs.attention_backend",
        "sol3_attn": _M + ".model_kwargs.sol3_attn",
        "sol3_fp8": _M + ".model_kwargs.sol3_fp8",
    },
    extra_flags=lambda params: [
        *([] if params.get("quantize", True) else ["nofp8"]),
        *([] if params.get("qtype", "convrot8") == "convrot8"
          else ["qtype_" + params["qtype"]]),
        *(["i8bwd"] if params.get("int8_bwd", True) else ["eagerbwd"]),
        *([] if params.get("int8_epi_dot", True) else ["epiold"]),
        *(["varlen"] if params.get("varlen_attn", "native") == "varlen"
          else []),
        *(["sol3"] if params.get("sol3_attn", False) else []),
        *(["sol3fp8"] if params.get("sol3_fp8", False) else []),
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
        # assistant/ARA training adapter attached live on the pre-quantized
        # DiT (model_config.assistant_lora_path; H3 rail print from
        # Ideogram46Model.load_training_adapter)
        "assistant_load": r"Assistant LoRA: .* \(rank \d+\)",
        # the packed flash varlen attention rail is actually in use
        "varlen_active": r"\[ideogram-varlen\] packed flash attention active",
        # the fused Triton RoPE rail is actually in use
        "rope_active": r"\[ideogram-rope\] fused Triton RoPE active",
        # the sol3 sparse sampling overlay routed a no-grad forward
        "sol3_active": r"\[ideogram-sol3\] sparse sampling active",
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
