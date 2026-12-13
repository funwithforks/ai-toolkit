"""sensenova_train suite: SenseNova-U1.6-8B-MoT load/cache/train measurement.

All generic machinery lives in tools/runtool/trainer_kit.py (harness, loud
merge, dataset guards, metrics, watchers, sampling option, phase markers).
This module keeps only what is specific to SenseNova; it follows the
moss_train template -- anything that does not fit here belongs in the kit,
not copied here.

Owner-template rule: the tool changes name/steps/batch/sampling/ckpt/save
only (loud-merged); everything else ships as the owner set it. One suite
serves every arm through the patchable train.phases vocabulary: a
phases:[1] pixel-cache prep job, a phases:[3] warm door-load probe, the
train-step measurement run, and the steps:0 sample-only numerics preview.

Switch channels: shift and sample_t_eps are param-owned model_kwargs
switches (train numerics config); sampler/scheduler/sample_shift are the
sample-contract switches onto the sample block (grid math:
toolkit/samplers/sigma_grids.py -- the pipeline raises on names or fields
the config does not state). The int8 kernel switches (int8_bwd,
int8_epi_dot) ride model_kwargs and default to the eager backward /
elementwise epilogue the model class ships. Other optimization switches
(varlen/frost/etc.) are not exposed yet: one enters this file only once
its model-level env exists and has been measured on THIS model and card.

Markers: the shared trainer markers plus the three model-owned gate prints
-- the identity-vae reason and the two door-stream reasons -- so every
component load/skip is gradable on the record.

Job naming (kit mechanism):
SENSENOVA_<kind>_<dataset>_bs<N>[_<flags>][_purpose]_v<N>. Dataset folder
paths never live in tracked code: they resolve at run time from the
machine-local registry (gitignored).

Marker pairings per regime: a caching-ON run frees the encoder with the
trainer's own unload (te_unloaded present, prefix_released absent); with
cache_text_embeddings and unload_text_encoder both off, the boundary hook is
the sole free (prefix_released present, te_unloaded absent). An expect must
use the pairing that matches the arm's flags.

phases_complete prints at the phases-exit of prep jobs; a full [1,2,3] train
run never prints it, so do not expect it on the steps arm. steps_done is the
last logged step and the train loop does not log iteration 0, so a complete
run of N steps ends at N-1 (expect min N-1).
"""

from toolkit.samplers.sigma_grids import sampler_names, schedule_names

from ..registry import Param
from ..trainer_kit import METRICS, TrainerKit, parse_metrics

_MK = "config.process[0].model.model_kwargs"

_kit = TrainerKit(
    namespace="SENSENOVA",
    module="tools.runtool.suites.sensenova_train",
    extra_params={
        # sampler/train numerics exposed as param-owned switches: values
        # land in artifacts/config.yaml + provenance, never a side channel;
        # 'unset' keeps whatever the template carries
        "shift": Param(
            "float", default="unset", min=0.1, max=20.0,
            desc="model_kwargs.shift override (train scheduler shift)",
        ),
        "sample_t_eps": Param(
            "float", default="unset", min=1e-4, max=1.0,
            desc="model_kwargs.sample_t_eps override (sampler velocity "
                 "denominator floor)",
        ),
        # sampling schedule: the sample contract channels (grid math:
        # toolkit/samplers/sigma_grids.py; the pipeline raises on names or
        # fields the config does not state)
        "sampler": Param(
            "enum", default="euler", choices=tuple(sampler_names()) + ("unset",),
            desc="sample.sampler override; names resolve through the "
                 "shared sampler registry (toolkit/samplers/"
                 "sigma_grids.SAMPLERS); unset keeps the template",
        ),
        "scheduler": Param(
            "enum", default="simple",
            choices=tuple(schedule_names()) + ("unset",),
            desc="sample.scheduler override (simple at shift 3.0 = the "
                 "vendor/ComfyUI data-table grid; written so the record's "
                 "config states what ran)",
        ),
        "sample_shift": Param(
            "float", default="unset", min=0.1, max=20.0,
            desc="sample.shift override (required for simple/shifted; the "
                 "template carries the data-table 3.0)",
        ),
        "int8_bwd": Param(
            "bool", default=False,
            desc="model_kwargs int8_bwd: dequant-free int8 STE input-gradient "
                 "backward on convrot linears (quantizes upstream grads); "
                 "false keeps the eager backward the model class ships",
        ),
        "int8_epi_dot": Param(
            "bool", default=False,
            desc="model_kwargs int8_epi_dot: tensor-core (tl.dot) lora-fold "
                 "epilogue kernel; false keeps the elementwise kernel the "
                 "model class ships",
        ),
        "rot_share": Param(
            "bool", default=True,
            desc="model_kwargs rot_share: _rotate_shared collapses sibling "
                 "linears' rotate + act-quant to one launch per activation "
                 "(bitwise-identical); the shipped default, pass false to "
                 "isolate the per-sibling chain",
        ),
        "int8_fused_rotate": Param(
            "bool", default=False,
            desc="model_kwargs int8_fused_rotate: fused CUDA rotate+quant "
                 "butterfly replaces the gemm chain in the training "
                 "forward; quantization rounding shifts ~1e-2",
        ),
        "rope": Param(
            "bool", default=False,
            desc="SENSENOVA_ROPE_FUSE: fused Triton rope (bitwise vs the "
                 "eager chain); off runs the eager mul/gather/add (the "
                 "measured-best state at bs1 on the 5090)",
        ),
        "swiglu": Param(
            "bool", default=False,
            desc="SENSENOVA_SWIGLU: liger fused swiglu in the MLP; off "
                 "runs the eager silu*mul (the measured-best state at bs1)",
        ),
    },
    switches={
        "shift": _MK + ".shift",
        "sample_t_eps": _MK + ".sample_t_eps",
        "sampler": "config.process[0].sample.sampler",
        "scheduler": "config.process[0].sample.scheduler",
        "sample_shift": "config.process[0].sample.shift",
        "int8_bwd": _MK + ".int8_bwd",
        "int8_epi_dot": _MK + ".int8_epi_dot",
        "rot_share": _MK + ".rot_share",
        "int8_fused_rotate": _MK + ".int8_fused_rotate",
    },
    extra_flags=lambda params: [
        *(["i8bwd"] if params.get("int8_bwd") else []),
        *(["epidot"] if params.get("int8_epi_dot") else []),
        *(["rope"] if params.get("rope") else []),
        *(["swiglu"] if params.get("swiglu") else []),
        *(["rotsh"] if params.get("rot_share") else []),
        *(["frq"] if params.get("int8_fused_rotate") else []),
    ],
    build_env=lambda params, paths: {
        "SENSENOVA_ROPE_FUSE": "1" if params.get("rope") else "0",
        "SENSENOVA_SWIGLU": "1" if params.get("swiglu") else "0",
    },
    parse=lambda paths, params: (
        # a steps:0 job runs no training steps and never opens a loss db
        {k: None for k in METRICS}
        if int(params.get("steps", 1)) == 0
        else parse_metrics(paths, params)
    ),
    extra_markers={
        # model-owned prints (extensions_built_in/diffusion_models/
        # sensenova/sensenova.py, sensenova_vae_id.py): load reasons a
        # warm run must NOT show and a cold run must. Patterns are regex:
        # the prints' parenthetical tails are excluded to stay literals
        "identity_vae": "Preparing pixel-space VAE",
        "transformer_stream": "Streaming transformer from",
        "prefix_stream": "Streaming prefix encoder",
        # boundary free: the trainer's standard unload (unload_text_encoder
        # true) prints this; prefix_released is the hook's own line, fired
        # only when the trainer unload did not run first
        "te_unloaded": "UNLOADING TEXT ENCODER",
        "prefix_released": "Prefix encoder released",
        # one-shot acceptance prints from the phase-3 hooks (add_noise
        # resolution scale, per-sample loss weight)
        "sn_noise_scale": "SenseNova add_noise:",
        "sn_scale_loss": "SenseNova scale_loss:",
        "sn_sampler": "SenseNova sampler:",
        # step-embeds GPU cache build print (sensenova.py
        # prepare_step_embeds): fires once per cached batch; its count is
        # the cache-miss tally
        "sn_embeds_cached": "SenseNova step embeds moved to GPU",
        # STE-path opt-in prints (toolkit/util/convrot_quant.py training
        # branch via sensenova.py _load_transformer)
        "sn_rot_share": "sibling-rotation sharing",
        "sn_fused_rq": "training act-quant via the fused rotate",
        # fused-kernel engagement banners (src/rope_fusion.py; the liger
        # swiglu has no banner -- its presence is graded by step time and
        # the nofuses control arm)
        "sn_rope_fused": "fused rope ACTIVE",
    },
)


SUITE = _kit.suite(
    suite_id="sensenova_train",
    variants=("v1",),
    timeout_s=6 * 3600,  # 300-step bs1 measurement + cold door fetch at mirror speed
    desc="SenseNova-U1.6-8B-MoT load/cache/train measurement (run.py, sqlite-structured metrics)",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
