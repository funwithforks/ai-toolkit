"""wan22_train suite: Wan 2.2 A14B (i2v-first, t2v-via-i2v-experts) training
verification on the phased-loading contract.

All generic machinery lives in tools/runtool/trainer_kit.py (harness, loud
merge, dataset guards, metrics, watchers, sampling option, phase markers,
reservation, placement). This module keeps ONLY what is specific to wan22:
the expert/expert_swap/do_i2v switches, the residency + i2v markers harvested
verbatim from the wan22 holders, and the expect quick reference (a comment --
grading is done by the expect JSON passed at submit time) that makes the
agreed warm-run and residency contract mechanically checkable.

Verification suite, not a measurement suite (AGENTS.md: suites are not
measurement). No speed assertions. The step-time/loss metrics come from the
shared loss_log.db parse; vram_peak_gb is folded from the kit's 1 Hz
nvidia-smi watcher (watch_mem -> events.jsonl mem_summary).

Marker source discipline: every pattern below is copied from a real print
site, never guessed prose --
  * warm-run gates (vae_skip / te_skip / fixed_cache / ...) are the shared
    TRAINER_MARKERS the kit already merges (BaseSDTrainProcess / SDTrainer
    prints);
  * expert-load lines, the staged VAE-load reason, the i2v per-item
    conditioning print, and the staged i2v conditioning routes (conditioned
    round, ctrl_img VAE encode, held-VAE decode reuse, null round) are
    verbatim from extensions_built_in/diffusion_models/wan22/
    wan22_14b_model.py and wan22_14b_i2v_model.py;
  * the [park]/[refill] format lines are copied verbatim from the registered
    park_refill suite (its own real-record patterns).

Dataset folder paths never live in tracked code: they resolve at run time from
the machine-local registry (gitignored). The `variant` param selects the job
naming flag; the `base` param points at the matching
folder/test/wan22_14b_*.yaml template (one template per variant).

Model switches, carried by the loud-merge model_kwargs route (flux3 pattern):
they land at config.process[0].model.model_kwargs.* / datasets[0].* where the
holder and dataloader read them -- PARAM-OWNED, refused on template
disagreement, unreachable to config_patch.
"""

import json

from ..registry import Param
from ..trainer_kit import TrainerKit, parse_metrics

_MK = "config.process[0].model.model_kwargs"
_DS = "config.process[0].datasets[0]"
_TRAIN = "config.process[0].train"
_SAMPLE = "config.process[0].sample"

# variant -> base template, in the order the dispatch names them. Each variant
# has exactly one folder/test template that fixes the arch, expert selection,
# expert_swap and do_i2v for that variant.
VARIANTS = (
    "dual",
    "dual_noswap",
    "high_only",
    "low_only",
    "i2v_dual",
    "i2v_high_only",
    "staged_sample",
)

TEMPLATE_BY_VARIANT = {
    "dual": "folder/test/wan22_14b_dual.yaml",
    "dual_noswap": "folder/test/wan22_14b_i2v_dual_noswap.yaml",
    "high_only": "folder/test/wan22_14b_high_only.yaml",
    "low_only": "folder/test/wan22_14b_low_only.yaml",
    "i2v_dual": "folder/test/wan22_14b_i2v_dual.yaml",
    "i2v_high_only": "folder/test/wan22_14b_i2v_high_only.yaml",
    "staged_sample": "folder/test/wan22_14b_staged_sample.yaml",
}


# --------------------------------------------------------------- markers
# name -> regex, matched by markers.scan over the harness stdout/stderr. The
# [park]/[refill] FORMAT lines are verbatim from park_refill.py MARKERS (the
# registered park/refill suite); the holder lines are verbatim prints.

_EXTRA_MARKERS = {
    # ---- single-expert load discriminator .
    # A single-expert run prints exactly this one line naming the band and
    # subfolder. The untrained expert must never appear.
    "expert_load_single": (
        r"Loading (?P<band>high|low)-noise expert only \(single-expert run, "
        r"subfolder '(?P<subfolder>transformer(?:_2)?)'\)"
    ),
    # ---- dual load prints both experts (wan22_14b_model.py; the print
    # strings in the regexes are the grading authority).
    "expert_load_high": r"Loading transformer 1 \(high noise\)",
    "expert_load_low": r"Loading transformer 2 \(low noise\)",
    "dual_wrapper": r"Creating DualWanTransformer3DModel",
    # ---- resident-expert park at end of load (dual, expert_swap). park.py
    # prints the "[park] <module>: parked N tensors" line; park_refill's
    # registered pattern is the format authority.
    "park_parked": r"\[park\] \S+: parked (?P<count>\d+) tensors",
    "refill_streamed": r"\[refill\] \S+: streamed (?P<count>\d+) parked tensors",
    # ---- rotation swap park/refill reasons constructed verbatim in the
    # holder; park.py prints the reason it is handed.
    "swap_park_reason": (
        r"wan22 14b expert swap to boundary index (?P<index>\d+) "
        r"\((?P<in_band>high-noise|low-noise) expert\): parked "
        r"(?P<out_band>high-noise|low-noise) expert"
    ),
    "swap_refill_reason": (
        r"wan22 14b expert swap to boundary index (?P<index>\d+) "
        r"\((?P<in_band>high-noise|low-noise) expert\): refilled "
        r"(?P<band>high-noise|low-noise) expert"
    ),
    # ---- staged decode: the VAE streams in with its printed reason, then
    # frees . Presence = the staged decode ran.
    "staged_decode_vae_load": r"Loading VAE to decode staged wan22 samples",
    # ---- i2v per-item conditioning print (wan22_14b_i2v_model.py, the
    # do_i2v batch print in get_noise_prediction). The n_conditioned group is
    # [1-9]\d*, so the marker only fires when a batch actually conditioned at
    # least one item: grading it "present" is the "conditioned count > 0" check
    # that makes a silent no-op (every do_i2v batch conditioned 0 items) FAIL
    # instead of passing. A pure-image do_i2v batch prints "0/N ..." and does
    # NOT match (count 0). The do_i2v-off variants print nothing at all (the
    # print sits inside the do_i2v branch), so they expect it absent.
    "i2v_conditioned_batch": (
        r"\[wan22_14b_i2v\] do_i2v batch: (?P<n_conditioned>[1-9]\d*)/\d+ "
        r"items i2v-conditioned \(first-frame sidecar\), (?P<n_t2i>\d+) "
        r"unconditioned t2i items \(full loss\)"
    ),
    # ---- staged i2v conditioning routes (wan22_14b_i2v_model.py, verbatim
    # prints from _staged_conditioning / _encode_ctrl_img_first_frame /
    # load_vae). The conditioned marker's n_conditioned group is [1-9]\d*, so
    # it only fires when a staged round actually conditioned >=1 latent frame:
    # grading it "present" is the loud signal that a conditioned round did not
    # silently fall through to the null route.
    "i2v_staged_conditioned": (
        r"\[wan22_14b_i2v\] staged conditioning: (?P<n_conditioned>[1-9]\d*)/"
        r"\d+ latent frames conditioned from (?P<route>cached|ctrl_img) "
        r"first-frame latents"
    ),
    # forced VAE load for the control-image encode, reason printed (the one
    # load covers conditioning + decode).
    "i2v_staged_ctrl_img_encode": (
        r"\[wan22_14b_i2v\] staged ctrl_img conditioning: loading the VAE "
        r"through the wan_2\.1_vae registry route"
    ),
    # a vae already resident satisfies the decode-phase load (the reuse
    # print states the ownership rule: freed at the round boundary only if
    # this round's load brought it up).
    "i2v_staged_vae_reuse": (
        r"\[wan22_14b_i2v\] load_vae: VAE already resident when this staged "
        r"round asked for it"
    ),
    # the null route stays loud (existing print): a round conditioning nothing
    # is named and reasoned. PRESENT for an unconditioned staged round,
    # ABSENT the moment a round conditions (mutually exclusive in the holder).
    "i2v_staged_null": (
        r"\[wan22_14b_i2v\] staged null conditioning: unconditioned staged "
        r"round"
    ),
}


# --------------------------------------------------------------- metrics
# Base step/loss metrics come from the kit's loss_log.db parse; vram_peak_gb is
# folded from the kit's watch_mem mem_summary event (nvidia-smi memory.used,
# MiB, reported in GB).

_METRICS = {
    "step_ms_window": "mean ms/step over (warmup, last]",
    "step_ms_last100": "mean ms/step over the final <=100 steps",
    "loss_final": "last logged total loss",
    "loss_mean_last10": "mean total loss over the last 10 logged steps",
    "steps_done": "last logged step",
    "wall_s": "db wall-time span first->last step",
    "vram_peak_gb": "peak GPU memory.used over the run, GB (nvidia-smi watcher)",
}


def _parse(paths, params):
    """loss_log.db metrics + the vram peak from the kit's watch_mem event."""
    metrics = parse_metrics(paths, params)
    metrics["vram_peak_gb"] = _vram_peak_gb(paths)
    return metrics


def _vram_peak_gb(paths):
    try:
        with open(paths.events) as f:
            lines = f.readlines()
    except FileNotFoundError:
        return None
    peak = None
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "mem_summary":
            used = ev.get("peak")
            if used is not None:
                peak = used if peak is None else max(peak, used)
    return round(peak / 1024.0, 2) if peak is not None else None


# --------------------------------------------------------------- switches
# param -> dotted config path. param-owned, loud-merged, never patchable.

_SWITCHES = {
    "expert_swap": _MK + ".expert_swap",
    "do_i2v": _DS + ".do_i2v",
    "frame_count": _DS + ".num_frames",
    "resolution": _DS + ".resolution",
    "switch_boundary_every": _TRAIN + ".switch_boundary_every",
    "sample_seed": _SAMPLE + ".seed",
}


_kit = TrainerKit(
    namespace="WAN22",
    module="tools.runtool.suites.wan22_train",
    extra_params={
        "variant": Param(
            "enum", default="dual", choices=VARIANTS,
            desc="wan22 variant; selects the job-name flag (the expect quick "
                 "reference for it is the expect contract comment in this "
                 "module). Pass the matching folder/test/wan22_14b_*.yaml as "
                 "base (see TEMPLATE_BY_VARIANT)",
        ),
        "expert_swap": Param(
            "bool", default=True,
            desc="model_kwargs.expert_swap: one expert on VRAM, the idle one "
                 "parked to its checkpoint file (desktop). false keeps both "
                 "experts resident (workstation). single-expert runs park "
                 "nothing regardless",
        ),
        "do_i2v": Param(
            "bool", default=False,
            desc="datasets[0].do_i2v: true conditions on the cached "
                 "first-frame latents (the i2v route); false is the "
                 "t2v-on-i2v null-conditioning variant (every token "
                 "generated, nothing excluded from the loss)",
        ),
        "frame_count": Param(
            "int", default=17, min=1, max=512,
            desc="datasets[0].num_frames for a short video run; the 4n+1 grid "
                 "is enforced by the model's frame snapper",
        ),
        "resolution": Param(
            "int", default=256, min=64, max=2048,
            desc="datasets[0].resolution bucket for a short video run",
        ),
        "switch_boundary_every": Param(
            "int", default=5, min=1, max=10000,
            desc="train.switch_boundary_every: steps per multistage rotation; "
                 "amortizes the dual-expert park/swap",
        ),
        "sample_seed": Param(
            "int", default=42, min=0, max=2**31 - 1,
            desc="sample.seed fixed default (SEED=42 measurement discipline)",
        ),
    },
    switches=_SWITCHES,
    extra_markers=_EXTRA_MARKERS,
    extra_flags=lambda params: [str(params.get("variant", "dual"))],
    parse=_parse,
)


# --------------------------------------------------------------- expect contract
# The grading contract is the expect JSON passed to runtool submit: the
# runner echoes it into the record (runner.py) and markers.evaluate grades it
# to PASS/FAIL (absent-expected markers FAIL when seen, present-expected
# markers FAIL when they never appear). This module deliberately defines no
# grading table -- a second, unconsumed expect contract next to the submit
# mechanism is a drift risk. The
# quick reference below states what a submit expect asserts for the template
# submissions, making the agreed residency + warm-run contract mechanically
# checkable:
#
#   warm run: expect vae_skip / te_skip / fixed_cache present (a warm cache
#   never loads VAE/TE);
#   dual / dual_noswap: expert_load_high, expert_load_low, dual_wrapper
#     present; expert_load_single absent; the i2v_* route markers absent
#     except i2v_staged_null (sample-round note below); dual (expert_swap on)
#     adds park_parked + refill_streamed + swap_park_reason +
#     swap_refill_reason present, dual_noswap expects those absent;
#   high_only: expert_load_single present with capture
#     {"band": "high", "subfolder": "transformer"}; expert_load_low,
#     dual_wrapper, park_parked absent (the untrained expert is never
#     resolved or loaded);
#   low_only: expert_load_single present with capture
#     {"band": "low", "subfolder": "transformer_2"}; expert_load_high,
#     dual_wrapper, park_parked absent;
#   i2v_dual: dual's set plus i2v_conditioned_batch present -- the [1-9]
#     count group only fires on a batch that actually conditioned >=1 item,
#     the loud signal that i2v conditioning did not no-op;
#   i2v_high_only: high_only's set plus i2v_conditioned_batch present;
#   staged_sample (steps: 0): staged_decode_vae_load + dual_wrapper +
#     i2v_staged_null present; the template's samples carry no control
#     source, so the round MUST take the loud null route (a silent
#     no-conditioning round fails).
#
# Three expectations are load-bearing:
#   * phases_complete belongs to PREP jobs only -- the line prints at the
#     phase-1/phase-2 exits (BaseSDTrainProcess); a full
#     [1,2,3] train run never prints it. Do not expect it.
#   * steps_done is "last logged step" and the train loop never logs
#     iteration 0 (the log block is nested under `step_num != start_step`,
#     (BaseSDTrainProcess): a complete run of N steps ends at N-1.
#     Expect min N-1, never N.
#   * i2v_staged_null is a SAMPLE-ROUND print, not a training-batch one
#     (training conditioning announces i2v_conditioned_batch once per job,
#     on the first batch that actually conditions >=1 item). Every
#     folder/test/wan22_14b_*.yaml template is arch wan22_14b_i2v with
#     staged_sampling on (class attr) and its samples carry no ctrl_img,
#     so _staged_conditioning (called unconditionally by _staged_denoise)
#     takes
#     the loud null route -- present for sample=true submissions, absent
#     (or dropped) for sample=false. A ctrl_img-patched submission flips to
#     the conditioned family: i2v_staged_conditioned +
#     i2v_staged_ctrl_img_encode + i2v_staged_vae_reuse present,
#     i2v_staged_null absent (the routes are mutually exclusive in the
#     holder). The cached dataset-target producer flips
#     i2v_staged_conditioned to present only when the sample ctrl_img names
#     a dataset file with a cached first-frame sidecar (there,
#     cached+ctrl_img_encode are mutually exclusive).


SUITE = _kit.suite(
    suite_id="wan22_train",
    variants=("v1",),
    timeout_s=4 * 3600,
    desc="Wan 2.2 A14B training verification (run.py): warm-run gates "
         "vae_skip/te_skip/fixed_cache, single-expert loads only the trained "
         "expert, dual park/swap with reasons, i2v cached-first-frame raises "
         "loud, staged steps:0 decode streams the VAE. Pass expect at submit "
         "(quick reference: this module's expect contract comment); base "
         "points at folder/test/wan22_14b_*.yaml",
    metrics=_METRICS,
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
