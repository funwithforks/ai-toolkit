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

No model switches are exposed yet: per the per-model rollout rule a switch
(varlen/frost/etc.) enters this file only once its model-level env exists
and has been measured on THIS model and card.

Markers: the shared trainer markers plus the three model-owned gate prints
-- the identity-vae reason and the two door-stream reasons -- so every
component load/skip is gradable on the record.

Job naming (kit mechanism, approved format):
SENSENOVA_<kind>_<dataset>_bs<N>[_<flags>][_purpose]_v<N>. Dataset folder
paths never live in tracked code: they resolve at run time from the
machine-local registry (gitignored).

Record history note: the first two cold boundary-free arms (tags kvcold2,
t5hook) carry informational FAIL grades from a misconfigured expect -- they
demanded the hook's own print (prefix_released present, te_unloaded absent)
on caching-ON runs, where the trainer frees the encoder first by design and
the hook is correctly silent. The paired expectations are: caching-ON cold
runs -- te_unloaded present, prefix_released absent; caching-OFF +
unload-OFF runs -- prefix_released present, te_unloaded absent. The
hook-regime arm (t5hook2) and the owner-regime cold arm (ownercold) grade
PASS under the correct pairings.
"""

from ..trainer_kit import METRICS, TrainerKit, parse_metrics

_kit = TrainerKit(
    namespace="SENSENOVA",
    module="tools.runtool.suites.sensenova_train",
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
