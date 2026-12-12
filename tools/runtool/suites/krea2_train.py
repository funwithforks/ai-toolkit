"""krea2_train suite: Krea-2 sample-grid contract acceptance and
training-step measurement.

All generic machinery lives in tools/runtool/trainer_kit.py; this module
keeps only what is specific to Krea-2, following the sensenova_train
template (kit-compliant: extra_params + switches + extra_markers + the
steps:0 parse guard).

Owner-template rule: the tool changes name/steps/batch/sampling/ckpt/save
only (loud-merged); everything else ships as the owner set it. Base
template: folder/test/krea2_sample.yaml (machine-local, gitignored). The
steps=0 sample=true arm exercises the shared sigma-grid contract:
sample.scheduler/sample.shift reach the pipeline through
toolkit/samplers/sigma_grids.make_grid and print one
"Krea2 sample grid:" line per distinct (schedule, resolution, steps).

Switch channels: sampler, scheduler, shift, base_shift, max_shift, min_res,
max_res and mu are param-owned sample-config switches (full provenance in
config_resolved; scheduler is written by default so the record states the
schedule that ran); 'unset' keeps whatever the template carries. Krea2
requires the config to state what it runs: sample.scheduler and
sample.sampler must be set (samplers resolve through the shared registry,
toolkit/samplers/sigma_grids.SAMPLERS). Known schedules: normal, shifted,
simple (shared) and flux_shift (ComfyUI ModelSamplingFlux: mu linear in
token count between 256 and 4096) and krea2_mu_shift (the same
interpolation with pixel-configurable endpoints); a name the model does not
implement raises in the run, it is not silently replaced. simple/shifted
arms must pass shift; the base-model default arm is simple at shift 1.15
(ComfyUI's default sampling_settings table for bare krea2).

Job naming (kit mechanism):
KREA2_<kind>_<dataset>_bs<N>[_<flags>][_purpose]_v<N>. Dataset folder
paths never live in tracked code: they resolve at run time from the
machine-local registry (gitignored).

steps_done is the last logged step and the train loop does not log
iteration 0, so a complete run of N steps ends at N-1 (expect min N-1);
a steps:0 job runs no training steps and never opens a loss db.
"""

from ..registry import Param
from ..trainer_kit import METRICS, TrainerKit, parse_metrics
from toolkit.samplers.sigma_grids import sampler_names, schedule_names

_SAMPLE = "config.process[0].sample"

_kit = TrainerKit(
    namespace="KREA2",
    module="tools.runtool.suites.krea2_train",
    extra_params={
        "sampler": Param(
            "enum", default="euler",
            choices=tuple(sampler_names()) + ("unset",),
            desc="sample.sampler override; names resolve through the "
                 "shared sampler registry (toolkit/samplers/"
                 "sigma_grids.SAMPLERS); unset keeps the template",
        ),
        "scheduler": Param(
            "enum", default="simple",
            choices=tuple(schedule_names()) + ("krea2_mu_shift", "unset"),
            desc="sample.scheduler override (grid name through "
                 "toolkit/samplers/sigma_grids.make_grid; written so the "
                 "record's config states what ran; unset keeps the "
                 "template). Default simple = ComfyUI's default ladder "
                 "table for bare krea2",
        ),
        "shift": Param(
            "float", default="unset", min=0.1, max=20.0,
            desc="sample.shift override (required in the config for "
                 "simple/shifted arms; ignored by normal, not consumed by "
                 "flux_shift/krea2_mu_shift)",
        ),
        "base_shift": Param(
            "float", default="unset", min=0.0, max=5.0,
            desc="sample.base_shift (flux_shift / krea2_mu_shift "
                 "mu-interpolation lower endpoint value)",
        ),
        "max_shift": Param(
            "float", default="unset", min=0.0, max=5.0,
            desc="sample.max_shift (flux_shift / krea2_mu_shift "
                 "mu-interpolation upper endpoint value)",
        ),
        "min_res": Param(
            "int", default="unset", min=16, max=4096,
            desc="sample.min_res (krea2_mu_shift pixel->token map lower end)",
        ),
        "max_res": Param(
            "int", default="unset", min=16, max=4096,
            desc="sample.max_res (krea2_mu_shift pixel->token map upper end)",
        ),
        "mu": Param(
            "float", default="unset", min=-5.0, max=10.0,
            desc="sample.mu pins krea2_mu_shift independent of resolution",
        ),
        "skip_first": Param(
            "bool", default=False,
            desc="train.skip_first_sample: true skips the step-0 round, "
                 "leaving one sample round for steps:0 acceptance arms",
        ),
    },
    switches={
        "sampler": _SAMPLE + ".sampler",
        "scheduler": _SAMPLE + ".scheduler",
        "shift": _SAMPLE + ".shift",
        "skip_first": "config.process[0].train.skip_first_sample",
    },
    parse=lambda paths, params: (
        {k: None for k in METRICS}
        if int(params.get("steps", 1)) == 0
        else parse_metrics(paths, params)
    ),
    extra_markers={
        # the grid the sampler walks, printed by the pipeline with its
        # config source (extensions_built_in/diffusion_models/krea2/src/
        # pipeline.py _resolve_sample_grid)
        "krea2_grid": "Krea2 sample grid:",
        # must be ABSENT: Krea2Model sets consumes_sample_settings=True;
        # this is the not-yet-migrated notice from BaseSDModel.generate_images
        "sample_settings_ignored": "does not read sample.sampler/scheduler/shift",
    },
)


SUITE = _kit.suite(
    suite_id="krea2_train",
    variants=("v1",),
    timeout_s=3600,  # local int8 rail load + a short sample round
    desc="Krea-2 sample-grid contract acceptance (steps:0 sample arm) and "
         "training-step measurement (run.py, sqlite-structured metrics)",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
