"""magi2_phase1: MAGI-2 phase-1 dual-vae caching acceptance.

Real run.py passes over a tool-owned dataset (phases [1] by default;
[1, 2] for the embed-caching arm), graded two ways:

* declared markers -- the video/audio gate prints are the intent surface:
  cold: video_wan_load + audio_vae_load + audio_cache_pass + audio_unload
  present, vae_skip/audio_skip absent; warm: the inverse
  (vae_skip + audio_skip present, no loads, no encode passes).
* post-run cache manifest -- the reader-vs-cache grade, from a fresh
  process after run.py exits: per clip, a video cache file (latent in
  the registry id's shipped precision -- fp16 for wan_2.2_vae -- 48 ch,
  window keys) and a clip-tied sidecar (audio_latent [2*frames, 64]
  fp32, meta audio_vae_id stable_audio_open). Existence-only would let a
  wrong-width audio cache pass the markers silently, and width < 64 is
  the known silent-wrong failure for this model. Phase-2 arms grade the
  caption embeds and fixed-prompt store through the same identity layer.

A clip with no audio track is removed by the pass with a printed line
(audio_no_track marker) and simply has no sidecar in the manifest -- a
by-design drop, not a failure.

Phase-3 load arm (train.phases [3], steps 0, sample off, model_kwargs
expert_offload): grades the offload-mode transformer load. The run-side
evidence is the holder's own prints (magi2_dit_resolve / magi2_dit_load /
magi2_dit_offload markers, required via submit expect) plus the kit mem
watcher (gpu_peak_mib / rss_peak_mib); the post-run readback opens the
resolved file in a fresh process and byte-grades 24 random expert rows
(8 MoE layers x 3 rows, seed 42) through get_rows against the
WeightSource.get(key)[rows] reference in list and slice forms, timing the
cold single-row faults before the cache-warming reference read -- the
measured baseline for the tier's 9-range 540 KiB geometry. The grader
never downloads: no file under MODELS_PATH is an issue naming the path.
A third sub-arm (model_kwargs expert_forward_smoke) loads the model in
the grader, runs the packed synthetic forward twice (finite +
deterministic), and re-checks the durable invariants: router decision
semantics (unbiased-probs margin vs biased, ids sanity, CSR
determinism, route_norm sums) and expert row dequant against an
independently written reference; metrics fwd_*.
"""

import json
import os

import torch

from ..registry import Param, RunPaths
from ..trainer_kit import TrainerKit, tag_metrics

_VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm")

_MK = "config.process[0].model.model_kwargs"

_MARKERS = {
    # -- video leg (registry entries print their own load lines) --
    "video_wan_load": r"Loading Wan2\.2 VAE from (?P<path>\S+)",
    "audio_vae_load": r"Loading Stable Audio Open VAE",
    # -- phase-1 audio pass (BaseSDTrainProcess gate + dataset pass) --
    "audio_cache_pass": r"Caching audio latents for",
    "audio_skip": r"Skipping Audio VAE load - every audio latent is cached to disk",
    "audio_unload": r"Audio VAE unloaded for the rest of training",
    "audio_no_track": r"No audio track in clip, removing from dataset: (?P<file>\S+)",
    "audio_removed": r"Removed (?P<n>\d+) files from the dataset with no or unusable clip audio",
    # -- phase-2 text encoder (holder loader; skips/plan are TRAINER_MARKERS) --
    "magi2_te_load": r"Loading MAGI-2 text encoder from (?P<path>\S+)",
    # -- phase-3 transformer load (holder _load_transformer prints) --
    "magi2_dit_resolve": r"magi2: resolving transformer weights via (?P<ref>\S+)",
    "magi2_dit_load": r"Loading MAGI-2 transformer from (?P<path>\S+)",
    "magi2_dit_offload":
        r"transformer static resident: (?P<tensors>\d+) tensors "
        r"(?P<gib>[\d.]+) GiB; expert tier addressed from disk: "
        r"(?P<moe_layers>\d+) MoE layers, (?P<tier_tensors>\d+) tensors "
        r"(?P<tier_gib>[\d.]+) GiB row-fetchable",
    "magi2_dit_resident":
        r"transformer resident: (?P<tensors>\d+) tensors (?P<gib>[\d.]+) GiB",
    # tier read path selection (holder print) and the engine's backend
    # probe line; expect exactly one presence each per forward-bearing run
    "expert_engine_path":
        r"expert tier path: (?P<path>engine \(expert_io\)|legacy get_rows loop)",
    "expert_io_backend":
        r"\[expert_io\] .*: backend=(?P<backend>uring|preadv-pool)",
    # expert-apply path selection (holder print, kernel pass T1): graded
    # like expert_engine_path; exactly one presence per model load
    "expert_apply_path":
        r"expert apply path: (?P<path>kernel|loop|legacy)",
    # residency pool tier: arm line (setup_pools print) and the teardown
    # drain line naming the row totals the engine held (pool membership,
    # slots and admission are engine state -- see ei_pool_attach)
    "expert_pools_armed":
        r"magi2: expert pools on: layout=(?P<layout>\w+) "
        r"slot_bytes=(?P<slot_bytes>\d+) layers=(?P<layers>\d+) "
        r"gpu (?P<gpu_gb>[\d.e+-]+) GB .*cpu (?P<cpu_gb>[\d.e+-]+) GB",
    "expert_pools_drained":
        r"magi2: expert pools drained: (?P<gpu_rows>\d+) gpu rows / "
        r"(?P<cpu_rows>\d+) cpu rows across (?P<layers>\d+) layers",
    # T2 kernel-probe verdict (grader prints exactly one)
    "kernel_probe_verdict":
        r"magi2 kernel probe: (?P<verdict>convention-verified|failed)",
    # -- step-0 sampling arm (Magi2Pipeline / decode_staged_samples prints) --
    # one 'start' line per denoise round: a steps:0 job with
    # skip_first_sample must show exactly one; two means the post-loop
    # round re-ran the whole generation
    "sample_start":
        r"magi2 sample start steps=(?P<steps>\d+) shift=(?P<shift>[\d.]+) "
        r"video_cfg=(?P<vcfg>[\d.]+) audio_cfg=(?P<acfg>[\d.]+) "
        r"size=(?P<h>\d+)x(?P<w>\d+) frames=(?P<frames>\d+)",
    "sample_step":
        r"magi2 sample step (?P<i>\d+)/(?P<n>\d+) t=(?P<t>\d+) "
        r"last_s=(?P<s>[\d.]+)",
    "sample_done":
        r"magi2 sample done steps=(?P<steps>\d+) "
        r"video=\((?P<vshape>[^)]*)\) video_finite=(?P<vfin>[01]) "
        r"v_std=(?P<vstd>[\d.eE+-]+) "
        r"audio=\((?P<ashape>[^)]*)\) audio_finite=(?P<afin>[01]) "
        r"a_std=(?P<astd>[\d.eE+-]+) total_s=(?P<total>[\d.]+)",
    "sample_video_vae_decode":
        r"magi2: loading video VAE to decode staged samples",
    "sample_audio_vae_decode":
        r"magi2: loading audio VAE to decode staged samples",
    # presence is a FAIL on the step0 arm
    "sample_nonfinite":
        r"magi2: denoise produced non-finite latents",
    # presence of either of these is a FAIL
    "audio_err": r"Error caching audio latents (?P<file>\S+): (?P<err>.+)",
    "window_stale": r"video cache predates the audio sidecar pass",
    # the latent pass dropping items at all is a fault here: clips in this
    # dataset are known-good video (the audio pass has its own markers for
    # audio-less clips). Expect absent.
    "clip_dropped": r"Removed (?P<n>\d+) files from the dataset that failed to load or were unusable",
}

_METRICS = {
    "clips": "video clips seen in the dataset folder(s)",
    "items": "dataset items kept by the scan (clips - dropped)",
    "videos_cached": "expected latent paths present on disk",
    "sidecars": "expected audio sidecar paths present",
    "pairs": "clips with both (audio-less clips are dropped: no pair, no fail)",
    "latent_fp16": "video cache latents stored fp16 (the shared id's shipped precision)",
    "latent_fp32": "video cache latents stored fp32 (only if the id's file changes)",
    "latent_ch48": "video cache latents [48, T, h, w]",
    "window_keys": "video cache files carrying frames_to_extract + video_fps",
    "audio_fp32": "sidecar audio_latent stored fp32 (SAO is fp32-pinned)",
    "audio_shape_ok": "sidecars [L, 64] with L == 2*frames from meta",
    "audio_meta_ok": "sidecar meta audio_vae_id matches the filename id",
    "te_expected": "caption embed paths the identity layer expects (phase-2 arm)",
    "te_present": "expected caption embeds found on disk",
    "te_ok": "caption embeds AdvancedPromptEmbeds/text_embeds bf16 [rows, 5120]",
    "te_stale": "unclaimed files in _t_e_cache (other models/eras, not graded)",
    "cache_stale": "unclaimed files in _latent_cache (other models/eras, not graded)",
    "te_fixed": "fixed-prompt store entries (unconditional/blank) present",
    "issues": "manifest entries that failed validation",
    # -- phase-3 load arm (steps:0 phases:[3]; artifacts/magi2_experts.json) --
    "dit_static_gib": "static split per the real header (GiB; the run's own "
                      "load print is graded by the magi2_dit_offload marker)",
    "dit_tier_gib": "expert tier split per the real header (GiB)",
    "dit_tier_keys": "expert tier key count (36 MoE layers x 9 tensors = 324)",
    "readback_experts": "random experts byte-graded vs WeightSource.get(key)[rows]",
    "blob_oracle_fields": "blob-slot field compares vs the frag9 file (blob runs)",
    "blob_oracle_mismatch": "blob oracle byte mismatches (blob runs)",
    "readback_tensors": "expert tensors compared on real bytes",
    "readback_mismatch": "byte-equality failures (must be 0)",
    "row_fault_ms_p50": "median cold single-row get_rows read (ms)",
    "row_fault_ms_max": "worst cold single-row get_rows read (ms)",
    "expert_fault_ms_p50": "median cold 9-range whole-expert fault (ms)",
    "gpu_peak_mib": "peak GPU memory during the run (kit mem watcher)",
    "rss_peak_mib": "peak host RSS of the run's process group (kit mem watcher)",
    # -- forward smoke sub-arm (model_kwargs expert_forward_smoke) --
    "fwd_load_s": "grader-side transformer load seconds",
    "fwd_s": "packed synthetic forward seconds (first of two)",
    "fwd_pulls": "expert rows pulled across both forwards",
    "fwd_pull_gib": "GiB of expert rows pulled across both forwards",
    "fwd_pull_s": "wall seconds inside load_expert across both forwards",
    "fwd_finite": "forward output all-finite (1=ok)",
    "fwd_deterministic": "two identical forwards agree bit-for-bit (1=ok)",
    "fwd_mean_abs": "mean |output| (determinism reference value)",
    "fwd_dequant_mismatches": "row dequant vs independent reference (must be 0)",
    "fwd_router_ids_ok": "router ids pass sanity shape/range/uniqueness (1=ok)",
    "fwd_csr_deterministic": "CSR sort reproducible (1=ok)",
    # -- backward/census sub-arm (model_kwargs expert_backward_smoke) --
    "bwd_loss_finite": "video+audio loss terms finite (1=ok)",
    "bwd_audio_terms": "audio pred/target present and MSE computed (1=ok)",
    "bwd_grad_param_count": "parameters with grad after one backward (>0)",
    "bwd_grad_nonlora_count": "grad-bearing params outside LoRA A/B (must be 0)",
    "bwd_lora_grad_fraction": "attached A/B params that collected grad (1.0)",
    "bwd_bwd_s": "backward wall seconds (recorded, not gated)",
    "route_calls": "routing-trace lines printed by real training steps (count)",
    # -- kernel pass program surface (declared once at T1 so no later card
    #    invents a metric; null on arms where the kernel is absent, never
    #    fabricated) --
    "fwd_tokens": "grader synthetic video token count for the forward arm",
    "fwd_rows": "GEMM rows per forward (S x num_heads x top_k); kernel arm: "
                "rows supplied by the kernels (pull accounting resolution, "
                "fwd_pulls reads 0 there by design)",
    "fwd_kernel_dequant_mismatches": "packed-operand decode oracle vs the "
                                     "independent reference (must be 0)",
    "fwd_kernel_equal": "kernel arm forward byte-equal to the loop arm "
                        "(1/0, recorded not gated)",
    "fwd_kernel_max_abs_diff": "kernel-vs-loop-arm forward max abs diff "
                               "(recorded, not gated)",
    "fwd_oracle_max_abs_diff": "kernel-vs-_scaled_mm-nvfp4-oracle max abs "
                               "diff (recorded, not gated)",
    "fwd_kernel_ms": "grouped-kernel GPU time summed over the forward (ms)",
    # per-op GPU-time breakdown (campaign T7, CUDA events, kernel arm)
    "fwd_act_quant_ms": "act_quant launches, total GPU ms over the forward",
    "fwd_gu_grouped_ms": "gate/up grouped launches, total GPU ms",
    "fwd_down_act_quant_ms": "hidden quant launches, total GPU ms",
    "fwd_down_grouped_ms": "down grouped launches, total GPU ms",
    "fwd_down_reduce_ms": "reduce launches, total GPU ms",
    "fwd_host_launches": "host launches per MoE layer (row-invariance line)",
    "fwd_dev_syncs": "device syncs per MoE layer (row-invariance line)",
    "fwd_prep_host_ops": "host-side aten ops in per-layer tile prep "
                         "(measured, not assumed)",
    "kernel_reentrant": "forward op twice on identical inputs is byte-identical "
                        "and caller inputs unmutated (1)",
    "bwd_grad_x_max_abs_diff": "kernel-arm input grad vs loop autograd "
                               "(recorded, not gated)",
    "bwd_grad_p_equal": "kernel-arm router-prob grads equal the loop arm "
                        "(1/0, recorded)",
    "bwd_weight_grad_count": "expert weight tensors carrying .grad after "
                             "backward (must be 0)",
    "bwd_host_launches": "total host kernel launches across the graded "
                         "grad-enabled backward (kernel arm; recompute "
                         "evidence: forward ops launch again here)",
    "bwd_dev_syncs": "device syncs across the graded backward (kernel arm; "
                     "one err read per layer expected)",
    "bwd_grad_p_max_abs_diff": "kernel-arm router-probability grad vs the "
                               "loop autograd result (RECORDED, cross-arm "
                               "bar; not gated)",
    "steps_done": "training steps completed on step-run arms",
    "loss_first": "first logged step loss on step-run arms",
    "loss_last": "last logged step loss on step-run arms",
    "step_s_mean": "mean seconds/step on step-run arms (progress line)",
    "loss_steps": "ordered per-step losses (first 8, deduped pairs)",
    "step_s_list": "ordered per-step seconds (first 8, deduped pairs)",
    "fwd_kernel_active_rows": "active expert rows staged via the engine "
                              "tables across the forwards (kernel-arm pull "
                              "accounting, old OQ-3 resolution)",
    "fwd_kernel_pull_gib": "fwd_kernel_active_rows x header-derived row "
                           "bytes (552,972 B), GiB -- volume anchor on the "
                           "kernel arm where the per-row load_expert "
                           "counter reads 0 by design",
    # -- step-0 sampling arm --
    "sample_rounds": "denoise rounds run ('magi2 sample start' count; "
                     "steps:0 + skip_first_sample expects exactly 1)",
    "sample_steps": "steps of the completed round (done line)",
    "sample_total_s": "wall seconds of the completed denoise loop",
    "sample_step_s_mean": "mean per-step seconds (step lines, first step "
                          "excluded: it carries the pre-loop setup)",
    "sample_step_s_max": "worst per-step seconds",
    "sample_shift": "shift the schedule ran with (start line)",
    "sample_video_cfg": "video guidance scale (start line)",
    "sample_audio_cfg": "audio guidance scale (start line)",
    "sample_finite": "video+audio latents all finite on the done line (1=ok)",
    "sample_v_std": "std of final video latents (done line)",
    "sample_a_std": "std of final audio rows (done line)",
    "sample_video_shape": "final video latent shape (done line, graded "
                          "against the cfg sample block + packing grid)",
    "sample_audio_shape": "final audio row shape (done line)",
    "samples_written": "mp4 files in the job samples folder",
    "mp4_frames": "ffprobe nb_frames of the video stream (expected: the "
                  "cfg num_frames snapped 4n+1)",
    "mp4_fps": "ffprobe avg_frame_rate as a float (expected: 12.5)",
    "mp4_dur_s": "ffprobe video stream duration seconds",
    "mp4_w": "ffprobe coded width (expected: cfg width, /16-snapped)",
    "mp4_h": "ffprobe coded height",
    "audio_codec": "ffprobe audio codec_name (expected: aac)",
    "audio_sr": "ffprobe audio sample_rate (expected: 44100)",
    "audio_s": "ffprobe audio stream duration seconds (expected ~= "
               "frames*2*1764/44100 = frames/25)",
}


def _model_and_datasets(cfg_path):
    """Build the real model (nothing loads) and the real datasets
    (``defer_caching=True``, so no encode pass fires) from the run's merged
    config: the fork's identity layer answers for every cache path, the
    h3_vae_fixtures_runner pattern."""
    import yaml

    from toolkit.accelerator import get_accelerator
    from toolkit.config_modules import ModelConfig
    from toolkit.data_loader import build_datasets
    from toolkit.util.get_model import get_model_class

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    proc = cfg["config"]["process"][0]
    train = proc["train"]
    if "dtype" not in train:
        raise ValueError(
            "magi2_phase1: base template sets no train.dtype; refusing to "
            "grade against an identity a real run would not use")
    phases = [int(p) for p in train.get("phases", [1, 2, 3])]
    mc = ModelConfig(**proc["model"])
    model = get_model_class(mc)(
        device=get_accelerator().device, model_config=mc,
        dtype=str(train["dtype"]))
    raw = [dict(d) for d in proc["datasets"]]
    # mirror JobConfig's trigger inheritance (config_modules.py:178): the
    # process trigger_word lands on every dataset that has none, and the
    # caption hash rides the resolved trigger -- a grader that skips this
    # hashes a different caption than the run cached
    proc_trigger = proc.get("trigger_word")
    for d in raw:
        if d.get("trigger_word") is None and proc_trigger is not None:
            d["trigger_word"] = proc_trigger
    datasets, _ = build_datasets(
        raw,
        batch_size=int(train.get("batch_size", 1)),
        sd=model, defer_caching=True)
    return model, datasets, train, phases


def _readback_experts(paths, summary):
    """Phase-3 load-arm grade on real bytes: random expert rows fetched
    through the tier's get_rows path must equal WeightSource.get(key)[rows]
    (list and slice forms), and the cold row faults are timed to produce
    the measured single-read baseline for the 9-range 540 KiB geometry.

    Phase order is load-bearing: every timed single-row fault runs first,
    after posix_fadvise(DONTNEED) evicted its exact byte ranges (true cold,
    not cache luck); only then do the reference reads run, untimed, because
    each pulls the whole tensor through the page cache and would silently
    warm every later "disk" measurement -- warm latency must never be
    recorded as a cold baseline. Selection is seeded (42) so the grade is
    reproducible across runs.

    The grader never downloads: it checks the resolver's two local
    MODELS_PATH candidates directly; a miss is an issue naming the path."""
    import random
    import time

    from extensions_built_in.diffusion_models.magi2.magi2_model import Magi2Model
    from extensions_built_in.diffusion_models.magi2.src.magi2_experts import (
        _EXPERT_BASES,
        _EXPERT_SUFFIXES,
        Magi2ExpertSource,
    )
    from toolkit.paths import MODELS_PATH

    # candidate layouts under MODELS_PATH: the resolver's two local probes
    # (rel path, bare filename) AND the download landing spot -- resolve()
    # streams into local_dir=MODELS_PATH/<category>, so a file that arrived
    # by download lives under "diffusion_models/" ahead of the rel path.
    rel = Magi2Model._DIT_FILE
    candidates = [os.path.join(MODELS_PATH, rel),
                  os.path.join(MODELS_PATH, "diffusion_models", rel),
                  os.path.join(MODELS_PATH, rel.rsplit("/", 1)[-1])]
    dit = next((c for c in candidates if os.path.isfile(c)), None)
    if dit is None:
        summary["issues"].append(
            "expert readback: DiT absent under MODELS_PATH "
            f"({candidates[0]}); the load run never completed the download")
        return
    src = Magi2ExpertSource(dit)
    _lay = src._blob_layout()
    if _lay is not None:
        want_keys = len(_lay["layer_prefixes"])
        want_tier_gib = (want_keys * _lay["n_rows"]
                         * _lay["slot_bytes"]) / 2**30
    else:
        want_keys = 324  # 36 MoE layers x 9 packed tensors
        want_tier_gib = 56.95  # header forensic of the released file
    if len(src.expert_keys()) != want_keys:
        summary["issues"].append(
            f"expert tier key count {len(src.expert_keys())} != {want_keys}")
    # byte split measured from the released file's safetensors header
    for name, got, want in (("experts", src.expert_bytes, want_tier_gib),
                            ("static", src.static_bytes, 9.95)):
        if abs(got / 2**30 - want) > 0.15:
            summary["issues"].append(
                f"{name} split {got / 2**30:.2f} GiB deviates from the "
                f"header-forensic {want:.2f} GiB by more than 0.15")

    rng = random.Random(42)
    ws = src._ws

    def _row_ranges(key, row_list):
        """The file byte ranges a get_rows call reads, for cache eviction."""
        meta = ws.tensor_meta(key)
        row_elems = 1
        for d in meta.shape[1:]:
            row_elems *= d
        row_bytes = row_elems * ws.element_size(key)
        base = ws.data_start + meta.data_offsets[0]
        return [(base + r * row_bytes, row_bytes) for r in row_list]

    def _evict(ranges):
        """posix_fadvise(DONTNEED) the exact ranges: the baseline must be a
        true cold read, not whatever the page cache happens to hold. This is
        also why the reference reads run only after all timing."""
        import posix
        fd = os.open(dit, os.O_RDONLY)
        try:
            for off, ln in ranges:
                os.posix_fadvise(fd, off, ln, posix.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

    row_ms, expert_ms = [], []
    checked = mism = 0
    for layer in rng.sample(range(2, 38), 8):
        prefix = f"block.layers.{layer}.mlp.moe_mlp"
        rows = rng.sample(range(3072), 3)
        keys = [f"{prefix}.{base}{suf}"
                for base in _EXPERT_BASES for suf in _EXPERT_SUFFIXES]
        _evict([rg for k in keys for e in rows
                for rg in _row_ranges(k, [e])])
        # phase 1 (timed): the tier's fault unit -- nine cold
        # single-row faults per expert, all before any whole-tensor read
        faulted = {}
        for e in rows:
            t_expert = time.perf_counter()
            for key in keys:
                t1 = time.perf_counter()
                faulted[(key, e)] = ws.get_rows(key, [e], "cpu")
                row_ms.append((time.perf_counter() - t1) * 1e3)
            expert_ms.append((time.perf_counter() - t_expert) * 1e3)
        # phase 2 (untimed): the reference reads -- these warm pages, so
        # they may only run once the cold baseline is fully recorded
        for key in keys:
            ref = ws.get(key, "cpu")
            for e in rows:
                checked += 1
                got = faulted[(key, e)]
                want = ref[e:e + 1]
                if (got.shape != want.shape or got.dtype != want.dtype
                        or not torch.equal(got, want)):
                    mism += 1
                    summary["issues"].append(
                        f"byte mismatch: {key} row={e}")
            # multi-row list and slice forms (byte-grade, not the timed unit)
            checked += 2
            got3 = ws.get_rows(key, rows, "cpu")
            if (got3.shape != ref[rows].shape
                    or not torch.equal(got3, ref[rows])):
                mism += 1
                summary["issues"].append(
                    f"byte mismatch (list form): {key} rows={rows}")
            sl = slice(rows[0], rows[0] + 2)
            got2 = ws.get_rows(key, sl, "cpu")
            if not torch.equal(got2, ref[sl]):
                mism += 1
                summary["issues"].append(f"slice-form mismatch: {key}")
        faulted.clear()
    experts = 24  # 8 layers x 3 rows, the units the tier faults wholesale

    def _pct(vals, f):
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(f * len(s)))], 3)

    out = {
        "file": dit,
        "dit_static_gib": round(src.static_bytes / 2**30, 2),
        "dit_tier_gib": round(src.expert_bytes / 2**30, 2),
        "dit_tier_keys": len(src.expert_keys()),
        "readback_experts": experts,
        "readback_tensors": checked,
        "readback_mismatch": mism,
        "row_fault_ms_p50": _pct(row_ms, 0.5),
        "row_fault_ms_max": round(max(row_ms), 3) if row_ms else None,
        "expert_fault_ms_p50": _pct(expert_ms, 0.5),
    }
    with open(os.path.join(paths.artifacts, "magi2_experts.json"), "w") as f:
        json.dump(out, f, indent=1)
    summary.update(out)


def _independent_nvfp4_row_ref(codes, bscale, scale):
    """Reference row dequant written independently of the arch module
    (grader copy, per the checkpoint spec: e2m1 table [0,.5,1,1.5,2,3,4,6]
    + negatives, HIGH nibble = even N; one E4M3 per 16 K-elements per
    column; fp32 product, single bf16 round). Deliberately not importing
    the code under test -- catches implementation drift on real bytes
    after the fact; the definitive producer bit-compare lives at the
    step-0/ComfyUI gate."""
    vals = torch.tensor([0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                        dtype=torch.float32, device=codes.device)
    k, half = codes.shape
    n = half * 2
    hi = (codes >> 4) & 0xF
    lo = codes & 0xF
    nib = torch.stack([hi, lo], dim=-1).reshape(k, n).long()
    e4 = bscale.view(torch.float8_e4m3fn).to(torch.float32)
    total = e4 * scale.to(torch.float32).reshape(())
    w = (vals[nib].view(k // 16, 16, n) * total.unsqueeze(1)).view(k, n)
    return w.to(torch.bfloat16)


def _kernel_arm_checks(tr, model, x, coords, mapping, vh, dev, dit, summary):
    """Kernel pass T4 recorded cross-arm diffs and counters. On the kernel
    arm: re-runs the same synthetic batch through the reference loop inside
    this process (loop arm is the numerics reference -- diffs recorded,
    never gated), and grades sampled gate/up rows against a cuBLAS
    ``_scaled_mm`` oracle consuming the kernel's own activation bytes
    (independent GEMM implementation over identical operands). All values
    are null off the kernel arm."""
    mk = model.model_config.model_kwargs or {}
    # the holder's resolved path is authoritative: the expert_kernel kwarg
    # may be absent (the shipped default), which a raw-config re-read with
    # its own fallback string would misclassify as off-kernel. The holder
    # writes this attribute to every CoreMultiHeadMoE at load.
    moes = [m for m in tr.modules() if type(m).__name__ == "CoreMultiHeadMoE"]
    path = getattr(moes[0], "expert_apply_path", None) if moes else None
    if path is None:
        path = str(mk.get("expert_kernel", "kernel"))
    if path != "kernel":
        return {}
    import random

    from extensions_built_in.diffusion_models.magi2.src import magi2_moe_kernels as KK
    from extensions_built_in.diffusion_models.magi2.src.magi2_dit import _swiglu7
    from extensions_built_in.diffusion_models.magi2.src.magi2_experts import (
        Magi2ExpertSource,
    )
    from toolkit.util.convrot_quant import to_blocked

    moes = [m for m in tr.modules() if type(m).__name__ == "CoreMultiHeadMoE"]
    KK.reset_host_counters()
    with torch.no_grad():
        out_kernel = tr(x, coords, mapping, vh)
    for m in moes:
        m.expert_apply_path = "loop"
    with torch.no_grad():
        out_loop = tr(x, coords, mapping, vh)
    for m in moes:
        m.expert_apply_path = "kernel"
    equal = int(torch.equal(out_kernel, out_loop))
    maxdiff = (out_kernel.float() - out_loop.float()).abs().max().item()
    stats = KK.host_launch_stats()
    n_layers = max(1, len(moes))

    ws2 = Magi2ExpertSource(dit)
    ws2.engine_enabled = True
    rr = random.Random(42)
    worst = 0.0
    for layer in rr.sample(range(2, 38), 3):
        P = f"block.layers.{layer}.mlp.moe_mlp"
        e = rr.randrange(3072)
        g = torch.Generator(device=dev).manual_seed(42 + e)
        NH, DH = moes[0].num_heads, moes[0].d_head
        xr = (torch.randn(1, NH, DH, generator=g, device=dev)
              * 0.5).to(torch.bfloat16)
        offs1 = torch.zeros(3073, dtype=torch.long, device=dev)
        offs1[e + 1] = 1
        gid1 = torch.zeros(1, dtype=torch.int32, device=dev)
        q1 = torch.empty(1, 128, dtype=torch.uint8, device=dev)
        s1 = torch.empty(1, 16, dtype=torch.uint8, device=dev)
        hid1 = torch.empty(1, 1280, dtype=torch.bfloat16, device=dev)
        err1 = torch.zeros(1, dtype=torch.int32, device=dev)
        ws2.prefetch_layer(P, [e], dev)
        table, _rows_n, _names, _keep = ws2.layer_row_table(P, [e], dev)
        rowmap = torch.full((3072,), -1, dtype=torch.int32, device=dev)
        rowmap[e] = 0
        torch.ops.magi2.moe_act_quant(xr, gid1, offs1, q1, s1, "default")
        torch.ops.magi2.moe_gu_grouped(q1, s1, offs1, table, rowmap, hid1,
                                       err1, "default", 1)
        KK._check_err(err1)
        one = ws2.load_expert(P, e, dev)

        def repack(codes):
            # tier [K, N/2] (high nibble = even column) -> logical
            # [K, N] nibble grid -> cuBLAS operand [N, K/2] (low = even k)
            Kk = codes.shape[0]
            Ne = codes.shape[1] * 2
            c = torch.empty(Kk, Ne, dtype=torch.uint8, device=dev)
            c[:, 0::2] = codes >> 4
            c[:, 1::2] = codes & 15
            return (c[0::2, :] | (c[1::2, :] << 4)).T.contiguous()

        accs = {}
        for b in ("W_gate", "W_up"):
            wb = repack(one[f"{b}"][0].reshape(256, 640))
            smat = one[f"{b}_bscale"][0].reshape(16, 1280).T.contiguous()
            out_b = torch._scaled_mm(
                q1.view(torch.float4_e2m1fn_x2),
                wb.view(torch.float4_e2m1fn_x2).t(),
                to_blocked(s1).view(torch.float8_e4m3fn),
                to_blocked(smat).view(torch.float8_e4m3fn),
                out_dtype=torch.float32)
            accs[b] = out_b * one[f"{b}_scale"].reshape(()).float()
        hid_o = _swiglu7(accs["W_gate"], accs["W_up"]).to(torch.bfloat16)
        worst = max(worst, (hid_o.float() - hid1.float()).abs().max().item())
        # T5 down path on the same sample: hidden quant + grouped down +
        # reduce must run clean (the op's dup/uniqueness flag raises on a
        # slot collision, so a silent wrong-slot is impossible here)
        qh1 = torch.empty(1, 640, dtype=torch.uint8, device=dev)
        hs1 = torch.empty(1, 80, dtype=torch.uint8, device=dev)
        torch.ops.magi2.moe_down_act_quant(hid1, qh1, hs1, "default")
        p1 = torch.ones(1, dtype=torch.float32, device=dev)
        NHm, TOPKm = moes[0].num_heads, moes[0].topk
        ti1 = torch.zeros(NHm, 1, TOPKm, dtype=torch.int64, device=dev)
        el = e % 256
        head = e // 256
        ti1[head, 0, 0] = el
        for kk in range(1, TOPKm):
            ti1[head, 0, kk] = (el + kk) % 256
        slot1 = torch.zeros(1, NHm, TOPKm, 256, dtype=torch.float32,
                            device=dev)
        err2 = torch.zeros(1, dtype=torch.int32, device=dev)
        torch.ops.magi2.moe_down_grouped(qh1, hs1, offs1, table, rowmap, p1,
                                         gid1, ti1, slot1, err2, "default", 1)
        y1 = torch.zeros(1, NHm, 256, dtype=torch.float32, device=dev)
        torch.ops.magi2.moe_down_reduce(slot1, y1)
        KK._check_err(err2)
        # loader refusal fixtures (T4/T5 acceptance line 6): poison staged
        # block-scale bytes in place; the grouped loaders must raise
        for fld, poison in (("W_gate_bscale", 0x7F), ("W_gate_bscale", 0xFF),
                            ("W_gate_bscale", 0x80), ("W_down_bscale", 0x7F),
                            ("W_down_bscale", 0xFF), ("W_down_bscale", 0x80)):
            one[fld].reshape(-1)[9] = poison
            err3 = torch.zeros(1, dtype=torch.int32, device=dev)
            try:
                if fld.startswith("W_gate"):
                    torch.ops.magi2.moe_gu_grouped(q1, s1, offs1, table,
                                                   rowmap, hid1, err3,
                                                   "default", 1)
                else:
                    torch.ops.magi2.moe_down_grouped(qh1, hs1, offs1, table,
                                                     rowmap, p1, gid1, ti1,
                                                     slot1, err3, "default", 1)
                KK._check_err(err3)
                summary["issues"].append(
                    f"t5: staged {fld} poison {poison:#04x} not refused")
            except ValueError:
                pass
        ws2.release_layer(P)
    return {"fwd_kernel_equal": equal,
            "fwd_kernel_max_abs_diff": round(maxdiff, 6),
            "fwd_oracle_max_abs_diff": round(worst, 6),
            "fwd_host_launches": round(stats["launches"] / n_layers, 2),
            "fwd_dev_syncs": round(stats["syncs"] / n_layers, 2)}


def _readback_forward(paths, summary, params=None):
    """Grader-side full-transformer forward on real bytes plus durable
    invariants for the pieces that were previously only proven in throwaway
    scripts: expert row compute vs an independently written dequant
    reference, and router decision semantics (unbiased probabilities with
    biased selection, route_norm sums, CSR determinism) re-checked on real
    weights without importing the code under test for the references.

    Loads the model fresh (run.py exited, so the card is free), streams
    the static portion, feeds a packed synthetic batch (video 2x16x16
    @48ch + 16 audio rows @64 + 32 text rows @5120, seed 42) twice for
    determinism, and writes artifacts/magi2_forward.json. The producer-
    side QUALITY verdict stays where doctrine puts it -- owner ComfyUI
    review at step-0; this grades that the chain runs, is finite,
    deterministic, and numerically honest."""
    import time

    import yaml

    from extensions_built_in.diffusion_models.magi2.magi2_model import Magi2Model
    from extensions_built_in.diffusion_models.magi2.src.magi2_dit import (
        Modality,
        VarlenHandler,
        _nvfp4_dequant_row,
        flash_mh_moe_global_sort,
    )
    from extensions_built_in.diffusion_models.magi2.src.magi2_experts import (
        Magi2ExpertSource,
    )
    from toolkit.accelerator import get_accelerator
    from toolkit.config_modules import ModelConfig
    from toolkit.paths import MODELS_PATH
    from toolkit.util.get_model import get_model_class

    rel = Magi2Model._DIT_FILE
    candidates = [os.path.join(MODELS_PATH, rel),
                  os.path.join(MODELS_PATH, "diffusion_models", rel),
                  os.path.join(MODELS_PATH, rel.rsplit("/", 1)[-1])]
    dit = next((c for c in candidates if os.path.isfile(c)), None)
    if dit is None:
        summary["issues"].append("forward smoke: DiT absent under MODELS_PATH")
        return

    with open(os.path.join(paths.artifacts, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    proc = cfg["config"]["process"][0]
    tp = (proc["model"].get("model_kwargs") or {}).get("transformer_path")
    if tp:
        if not os.path.isfile(tp):
            summary["issues"].append(
                f"forward smoke: transformer_path {tp} not on disk")
            return
        dit = tp  # grade the file the run actually loaded
    train = proc["train"]
    mc = ModelConfig(**proc["model"])
    model = get_model_class(mc)(
        device=get_accelerator().device, model_config=mc,
        dtype=str(train.get("dtype", "bf16")))
    t0 = time.perf_counter()
    model.load_transformer()
    load_s = time.perf_counter() - t0
    tr = model.model
    dev = model.device_torch

    # pull census via the shared tier (wrap once; every MoE shares it)
    moe = next(m for m in tr.modules() if type(m).__name__ == "CoreMultiHeadMoE")
    pulls = {"n": 0, "bytes": 0, "s": 0.0, "active": 0}
    orig = moe.expert_source.load_expert

    def counted(prefix, expert_id, device, **kw):
        pulls["n"] += 1
        pulls["bytes"] += 540 * 1024 + 36
        t_pull = time.perf_counter()
        r = orig(prefix, expert_id, device, **kw)
        pulls["s"] += time.perf_counter() - t_pull
        return r
    moe.expert_source.load_expert = counted

    # engine path moves the actual disk time into the batched layer
    # prefetch; time it into the same accumulator so fwd_pull_s measures
    # the pull work on both arms (legacy: inside load_expert; engine:
    # inside prefetch_layer plus the staged-lookup calls)
    if hasattr(moe.expert_source, "prefetch_layer"):
        orig_pf = moe.expert_source.prefetch_layer

        def counted_pf(prefix, rows, device, **kw):
            pulls["active"] += len(rows)
            t_pull = time.perf_counter()
            r = orig_pf(prefix, rows, device, **kw)
            pulls["s"] += time.perf_counter() - t_pull
            return r
        moe.expert_source.prefetch_layer = counted_pf

    # grader token count: suite param drives the video leg so the
    # row-invariance line can pair two token counts on one tree (kernel
    # pass T1); 0/absent keeps the shipped 2x16x16 = 512-token synthetic
    Sv = int((params or {}).get("fwd_tokens") or 2 * 16 * 16)
    Sa, St = 16, 32
    S = Sv + Sa + St
    g = torch.Generator(device=dev).manual_seed(42)
    x = torch.zeros(S, 5120, dtype=torch.float32, device=dev)
    x[:Sv, :48] = torch.randn(Sv, 48, generator=g, device=dev) * 0.5
    x[Sv:Sv + Sa, :64] = torch.randn(Sa, 64, generator=g, device=dev) * 0.5
    x[Sv + Sa:, :] = torch.randn(St, 5120, generator=g, device=dev) * 0.02
    mapping = torch.full((S,), Modality.TEXT, dtype=torch.int64, device=dev)
    mapping[:Sv] = Modality.VIDEO
    mapping[Sv:Sv + Sa] = Modality.AUDIO
    coords = torch.zeros(S, 9, dtype=torch.float32, device=dev)
    tv = torch.arange(Sv, device=dev)
    coords[:Sv, 0] = (tv // 256).float()
    coords[:Sv, 1] = ((tv % 256) // 16).float()
    coords[:Sv, 2] = (tv % 16).float()
    coords[:Sv, 3:6] = torch.tensor([2., 16., 16.], device=dev)
    coords[:Sv, 6:9] = torch.tensor([2., 16., 16.], device=dev)
    coords[Sv:Sv + Sa, 0] = torch.arange(Sa, device=dev).float() / 2
    coords[Sv:Sv + Sa, 3:6] = torch.tensor([8., 1., 1.], device=dev)
    coords[Sv:Sv + Sa, 6:9] = torch.tensor([8., 1., 1.], device=dev)
    coords[Sv + Sa:, 3:6] = 1
    coords[Sv + Sa:, 6:9] = 1
    vh = VarlenHandler(
        cu_seqlens_q=torch.tensor([0, S], dtype=torch.int32, device=dev),
        cu_seqlens_k=torch.tensor([0, S], dtype=torch.int32, device=dev),
        max_seqlen_q=S, max_seqlen_k=S)
    # per-kernel GPU time (campaign T7): CUDA events around the five
    # grouped ops on the graded forward -- events add no host sync; one
    # synchronize reads them after. Only on the kernel arm.
    kern_ms = {}
    if getattr(tr, "_aitk_expert_path", None) == "kernel" or any(
            getattr(m, "expert_apply_path", "loop") == "kernel"
            for m in tr.modules() if type(m).__name__ == "CoreMultiHeadMoE"):
        OPS = ("moe_act_quant", "moe_gu_grouped", "moe_down_act_quant",
               "moe_down_grouped", "moe_down_reduce")
        pairs = []
        originals = {}
        for name in OPS:
            op = getattr(torch.ops.magi2, name)
            originals[name] = op

            def _mk(op=op, name=name):
                def w(*a, **k):
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    e0.record()
                    r = op(*a, **k)
                    e1.record()
                    pairs.append((name, e0, e1))
                    return r
                return w
            setattr(torch.ops.magi2, name, _mk())
        try:
            with torch.no_grad():
                t1 = time.perf_counter()
                out1 = tr(x, coords, mapping, vh)
                fwd_s = time.perf_counter() - t1
                out2 = tr(x, coords, mapping, vh)
        finally:
            for name in OPS:
                setattr(torch.ops.magi2, name, originals[name])
        torch.cuda.synchronize()
        acc = {}
        for nm, e0, e1 in pairs:
            acc.setdefault(nm, [0.0, 0])
            acc[nm][0] += e0.elapsed_time(e1)
            acc[nm][1] += 1
        total = 0.0
        for name in OPS:
            tms, _n = acc.get(name, (0.0, 0))
            kern_ms["fwd_" + name.replace("moe_", "") + "_ms"] = round(tms, 1)
            total += tms
        kern_ms["fwd_kernel_ms"] = round(total, 1)
    else:
        with torch.no_grad():
            t1 = time.perf_counter()
            out1 = tr(x, coords, mapping, vh)
            fwd_s = time.perf_counter() - t1
            out2 = tr(x, coords, mapping, vh)
    deterministic = bool(torch.equal(out1, out2))
    finite = bool(torch.isfinite(out1.float()).all())
    # snapshot the pull counters at the graded forwards: the cross-arm
    # re-runs in _kernel_arm_checks happen later in this process against
    # the same wrapped source and must not contaminate the arm's counters
    pulls_smoke = dict(pulls)
    if not finite:
        summary["issues"].append("forward smoke: non-finite output")
    if not deterministic:
        summary["issues"].append("forward smoke: outputs differ across runs")

    # router decision-semantics regression on real weights (independent
    # recomputation, not the module): biased selection + unbiased probs,
    # route_norm sums, CSR determinism, ids sanity
    H, E, DH = moe.num_heads, moe.num_experts, moe.d_head
    S2 = 64
    g2 = torch.Generator(device=dev).manual_seed(42)
    xh = (torch.randn(S2, H, DH, generator=g2, device=dev) * 0.05).to(torch.bfloat16)
    r2 = moe._route(xh)
    probs2, ids2 = r2
    logits = torch.einsum(
        "shd,hed->hse", xh.float(),
        moe.gate.view(H, E, DH).float())
    bias = moe.router.expert_bias.view(H, E)
    unb = torch.sigmoid(logits.gather(-1, ids2))
    norm_u = unb / unb.abs().sum(-1, keepdim=True).clamp_min(1e-12)
    d_unb = (probs2 / probs2.new_tensor(4.9) - norm_u).abs().max().item()
    biased = unb + bias.unsqueeze(1).expand(H, S2, E).gather(-1, ids2)
    norm_b = biased / biased.abs().sum(-1, keepdim=True).clamp_min(1e-12)
    d_bias = (probs2 / probs2.new_tensor(4.9) - norm_b).abs().max().item()
    sum_err = ((probs2.sum(-1) - 4.9).abs().max()).item()
    ids_ok = bool(ids2.min() >= 0 and ids2.max() < E
                  and ids2.shape[-1] == moe.topk
                  and all(len(set(ids2[h, s].tolist())) == ids2.shape[-1]
                          for h in range(H) for s in range(4)))
    c1 = flash_mh_moe_global_sort(topk_probs=probs2.clone(),
                                  topk_indices=ids2.clone(), num_experts=E)
    c2 = flash_mh_moe_global_sort(topk_probs=probs2.clone(),
                                  topk_indices=ids2.clone(), num_experts=E)
    csr_det = all(torch.equal(a, b) for a, b in zip(c1, c2))
    if d_unb > 1e-5:
        summary["issues"].append(
            f"router regression: probs off unbiased by {d_unb:.2e}")
    if d_bias < 1e-3:
        summary["issues"].append(
            "router regression: probs indistinguishable from BIASED gather")
    if not (ids_ok and csr_det and sum_err < 1e-3):
        summary["issues"].append(
            f"router regression: ids_ok={ids_ok} csr_det={csr_det} "
            f"sum_err={sum_err:.2e}")

    # expert row compute vs the independent reference on real bytes
    ws_src = Magi2ExpertSource(dit)
    ws_src.engine_enabled = True  # batched on-demand faults; layout-aware
    P = "block.layers.20.mlp.moe_mlp"
    one = ws_src.load_expert(P, 1537, "cpu")
    deq_mism = 0
    for b in ("W_gate", "W_up", "W_down"):
        # load_expert returns the leading-row-dim-1 form; the dequant
        # (and the reference) take one squeezed row
        mine = _nvfp4_dequant_row(one[f"{b}"][0], one[f"{b}_bscale"][0],
                                  one[f"{b}_scale"][0])
        theirs = _independent_nvfp4_row_ref(one[f"{b}"][0],
                                            one[f"{b}_bscale"][0],
                                            one[f"{b}_scale"][0])
        if not torch.equal(mine, theirs):
            deq_mism += 1
            summary["issues"].append(
                f"forward smoke: dequant drift vs independent ref on {b}")

    # blob-vs-frag9 byte oracle: when the run loaded an expert-major
    # file, re-fetch sampled experts through the blob slot path and
    # byte-grade every field against the frag9 source file read through
    # the untouched get_rows path (cross-file, cross-primitive check)
    import random as _rnd
    _lay = ws_src._blob_layout()
    blob_oracle = blob_bmis = None
    if _lay is not None:
        sib = dit.replace("_expertmajor.safetensors", ".safetensors")
        if sib == dit or not os.path.isfile(sib):
            summary["issues"].append(
                f"blob run: frag9 oracle sibling absent ({sib}); refusing "
                "to grade a blob without its cross-file byte oracle")
        else:
            from toolkit.util.weight_source import WeightSource as _WS
            refw = _WS.open(sib)
            blob_oracle, blob_bmis = 0, 0
            _r = _rnd.Random(42)
            for layer in _r.sample(range(2, 38), 4):
                pfx = f"block.layers.{layer}.mlp.moe_mlp"
                for e in _r.sample(range(3072), 3):
                    slot = ws_src.load_expert(pfx, e, "cpu")
                    for f in _lay["fields"]:
                        want = refw.get_rows(f"{pfx}.{f['name']}", [e],
                                             "cpu")
                        got = slot[f["name"]]
                        blob_oracle += 1
                        if (got.shape != want.shape
                                or got.dtype != want.dtype
                                or not torch.equal(got, want)):
                            blob_bmis += 1
                            summary["issues"].append(
                                f"blob oracle: {pfx} row {e} field "
                                f"{f['name']} differs from frag9 source")

    out = {"fwd_load_s": round(load_s, 1), "fwd_s": round(fwd_s, 1),
           "blob_oracle_fields": blob_oracle,
           "blob_oracle_mismatch": blob_bmis,
           "fwd_tokens": Sv,
           "fwd_rows": S * H * moe.topk,
           # T7 per-kernel GPU times (CUDA events over the graded forward)
           **kern_ms,
           # kernel pass T4 recorded diffs/counters (null off the kernel arm)
           **(_kernel_arm_checks(tr, model, x, coords, mapping, vh, dev,
                                 dit, summary)),
           "fwd_pulls": pulls_smoke["n"],
           "fwd_pull_gib": round(pulls_smoke["bytes"] / 2**30, 2),
           "fwd_pull_s": round(pulls_smoke["s"], 1),
           # kernel-arm pull accounting (old OQ-3, owner-visible): active
           # rows staged through the engine tables x header-derived row
           # bytes -- the loop's per-row counter reads 0 on the kernel arm
           # by design; this is the volume anchor beside it
           "fwd_kernel_active_rows": pulls_smoke["active"],
           "fwd_kernel_pull_gib": round(
               pulls_smoke["active"]
               * (moe.expert_source.expert_bytes
                  / (sum(1 for m in tr.modules()
                         if type(m).__name__ == "CoreMultiHeadMoE")
                     * moe.flatten_num_experts))
               / 2**30, 2),
           "fwd_finite": int(finite),
           "fwd_deterministic": int(deterministic),
           "fwd_mean_abs": round(out1.float().abs().mean().item(), 4),
           "fwd_dequant_mismatches": deq_mism,
           "fwd_router_unbiased_err": round(d_unb, 9),
           "fwd_router_biased_margin": round(d_bias, 6),
           "fwd_router_sum_err": round(sum_err, 8),
           "fwd_router_ids_ok": int(ids_ok), "fwd_csr_deterministic": int(csr_det)}
    with open(os.path.join(paths.artifacts, "magi2_forward.json"), "w") as f:
        json.dump(out, f, indent=1)
    summary.update(out)


def _readback_kernels(paths, summary, params):
    """Kernel pass T2 grader arms: tier-address table fidelity, the Triton
    nvfp4 decode oracle bit-matched to the independently written reference
    on real checkpoint bytes, nibble-swap discrimination control,
    block-scale refusal fixtures (0x7F/0xFF E4M3 NaN and any sign-bit-set
    byte), and the resident-supply compare (attached tensors vs staged
    slabs, byte-identical through the same table interface). Prints exactly
    one verdict line graded by the kernel_probe_verdict marker."""
    from extensions_built_in.diffusion_models.magi2.magi2_model import Magi2Model
    from extensions_built_in.diffusion_models.magi2.src import magi2_moe_kernels as KK
    from extensions_built_in.diffusion_models.magi2.src.magi2_experts import (
        Magi2ExpertSource,
    )
    from toolkit.accelerator import get_accelerator
    from toolkit.paths import MODELS_PATH

    rel = Magi2Model._DIT_FILE
    candidates = [os.path.join(MODELS_PATH, rel),
                  os.path.join(MODELS_PATH, "diffusion_models", rel),
                  os.path.join(MODELS_PATH, rel.rsplit("/", 1)[-1])]
    dit = next((c for c in candidates if os.path.isfile(c)), None)
    if dit is None:
        summary["issues"].append("kernel probe: DiT absent under MODELS_PATH")
        print("magi2 kernel probe: failed")
        return
    dev = get_accelerator().device
    src = Magi2ExpertSource(dit)
    src.engine_enabled = True
    names = src.expert_field_names()

    def _u8(t):
        t = t.reshape(-1)
        return t if t.dtype is torch.uint8 else t.view(torch.uint8)

    mism = 0          # decode oracle vs independent reference (must be 0)
    table_fails = 0   # table-read bytes vs load_expert units (all nine)
    swap_misses = 0   # swapped-nibble control must differ from reference
    refuse_misses = 0  # poisoned bscale must raise the named refusal
    resident_mism = 0  # attached-supply bytes vs staged-supply bytes

    for layer in (2, 20, 37):
        P = f"block.layers.{layer}.mlp.moe_mlp"
        rows = [0, 1537, 3071]
        src.prefetch_layer(P, rows, dev)
        table, rows_n, fnames, keep = src.layer_row_table(P, rows, dev)
        for i, r in enumerate(rows_n):
            direct = src.load_expert(P, r, dev)
            for f, name in enumerate(fnames):
                nbytes = int(table[i * len(fnames) + f, 1])
                raw = KK.read_via_table(table, i * len(fnames) + f, nbytes)
                want = _u8(direct[name])
                if nbytes != want.numel() or not torch.equal(raw, want):
                    table_fails += 1
                    summary["issues"].append(
                        f"kernel probe: table fidelity row {r} field {name}")
            for b in ("W_gate", "W_up", "W_down"):
                codes = direct[f"{b}"][0] if direct[f"{b}"].dim() == 3 \
                    else direct[f"{b}"]
                bs = direct[f"{b}_bscale"][0] if direct[f"{b}_bscale"].dim() == 3 \
                    else direct[f"{b}_bscale"]
                sc = direct[f"{b}_scale"]
                theirs = _independent_nvfp4_row_ref(codes, bs, sc)
                mine = KK.decode_row(codes, bs, sc)
                if not torch.equal(mine, theirs):
                    mism += 1
                    summary["issues"].append(
                        f"kernel probe: decode drift layer {layer} row {r} {b}")
                # discrimination control: pre-swapped nibbles must NOT
                # reproduce the reference (the test can see a swap error)
                swapped = ((codes & 15) << 4) | (codes >> 4)
                if torch.equal(KK.decode_row(swapped, bs, sc), theirs):
                    swap_misses += 1
                    summary["issues"].append(
                        f"kernel probe: swap control blind spot {b}")
                for poison in (0x7F, 0xFF, 0x80, 0xC3):
                    bs2 = bs.clone()
                    bs2.view(-1)[7] = poison
                    try:
                        KK.decode_row(codes, bs2, sc)
                        refuse_misses += 1
                        summary["issues"].append(
                            f"kernel probe: poisoned bscale {poison:#04x} "
                            f"not refused (layer {layer} row {r} {b})")
                    except ValueError:
                        pass
        src.release_layer(P)

    # resident-supply compare: the same table interface over attached
    # module tensors must return the identical bytes as the staged slabs
    P = "block.layers.20.mlp.moe_mlp"
    src.prefetch_layer(P, [1537], dev)
    staged = src.load_expert(P, 1537, dev)
    attached = {n: src._ws.get(f"{P}.{n}", dev) for n in names}
    atable, _arows, _anames, akeep = src.layer_row_table(P, [1537], dev,
                                                         attached=attached)
    for f, name in enumerate(names):
        nbytes = int(atable[f, 1])
        raw = KK.read_via_table(atable, f, nbytes)
        want = _u8(staged[name][0] if staged[name].dim() == 3
                   else staged[name])
        if nbytes != want.numel() or not torch.equal(raw, want):
            resident_mism += 1
            summary["issues"].append(f"kernel probe: resident-supply drift {name}")
    del attached, akeep, keep
    src.release_layer(P)
    torch.cuda.empty_cache()

    # -- T3 arms: the reserved gather_ids argument is live and validated;
    # the CSR-delivered engine placement table must byte-match the
    # sanctioned row units read through the untouched get_rows shape --
    t3_fails = 0
    P = "block.layers.20.mlp.moe_mlp"
    keys9 = [f"{P}.{n}" for n in names]
    rows_sel = [0, 1537, 3071]
    E = 3072
    counts = torch.zeros(E, dtype=torch.long, device=dev)
    counts[rows_sel] = 1
    offs = torch.zeros(E + 1, dtype=torch.long, device=dev)
    offs[1:] = torch.cumsum(counts, 0)
    gids = torch.tensor([7, 8, 9], dtype=torch.int32, device=dev)
    ws = src._ws
    for label, bad in (
        ("gather_ids int64", lambda: ws.fault_from_csr_table(
            keys9, gids.to(torch.int64), offs, dev)),
        ("gather_ids length vs CSR tail", lambda: ws.fault_from_csr_table(
            keys9, gids[:2], offs, dev)),
        ("gather_ids on host", lambda: ws.fault_from_csr_table(
            keys9, gids.cpu(), offs, dev)),
        ("offsets wrong dtype", lambda: ws.fault_from_csr_table(
            keys9, gids, offs.to(torch.int32), dev)),
    ):
        try:
            bad()
            t3_fails += 1
            summary["issues"].append(f"t3: bad CSR fixture not refused: {label}")
        except (TypeError, ValueError):
            pass
    table_csr, _rows_d, kid_map = ws.fault_from_csr_table(keys9, gids, offs, dev)
    name_to_kid = {k.rsplit(".", 1)[-1]: kid for kid, k in kid_map.items()}
    if int(table_csr.shape[0]) != len(rows_sel) * len(names):
        t3_fails += 1
        summary["issues"].append(
            f"t3: csr table has {int(table_csr.shape[0])} entries, expected "
            f"{len(rows_sel) * len(names)}")
    addr_len = table_csr[:, 2:4].contiguous().to(dev)
    for r in rows_sel:
        direct = None
        for f, name in enumerate(names):
            kid = name_to_kid[name]
            sel = ((table_csr[:, 0] == kid) & (table_csr[:, 1] == r)).nonzero()
            if int(sel.shape[0]) != 1:
                t3_fails += 1
                summary["issues"].append(f"t3: csr entry count {r}/{name}")
                continue
            i = int(sel[0])
            nbytes = int(addr_len[i, 1])
            raw = KK.read_via_table(addr_len, i, nbytes)
            if direct is None:
                direct = src.load_expert(P, r, dev)
            want = _u8(direct[name])
            if nbytes != want.numel() or not torch.equal(raw, want):
                t3_fails += 1
                summary["issues"].append(f"t3: csr placement bytes differ {r}/{name}")

    summary["fwd_kernel_dequant_mismatches"] = mism
    ok = (mism == 0 and table_fails == 0 and swap_misses == 0
          and refuse_misses == 0 and resident_mism == 0 and t3_fails == 0)
    print(f"magi2 kernel probe: {'convention-verified' if ok else 'failed'} "
          f"(decode mismatches={mism}, table fails={table_fails}, "
          f"swap blind spots={swap_misses}, refusals missed={refuse_misses}, "
          f"resident drift={resident_mism}, t3 fails={t3_fails})")


def _readback_backward(paths, summary):
    """Grader-side backward/census sub-arm (model_kwargs
    expert_backward_smoke): load the transformer through the real path,
    attach the LoRA network in the trainer's call shape (BaseSDTrainProcess
    :2936-2938 freeze/cast then Network construction/apply/prepare_grad_etc),
    run ONE grad-enabled forward + backward on a real cached dataset item
    through Magi2Model.get_noise_prediction, and grade the gradient census.

    The loss formulas are the trainer's own (flow target
    ``(noise - latents).detach()`` -- SDTrainer.py:1142-1144; audio MSE with
    ``audio_loss_multiplier`` -- SDTrainer.py:1527-1532), recomputed here
    independently of the model under test. The arm grades CENSUS properties:
    every grad-bearing parameter is an attached LoRA A/B parameter
    (``bwd_grad_nonlora_count`` must be 0), the attached set collected grads
    (``bwd_lora_grad_fraction`` 1.0), and both loss terms are finite.
    ``bwd_bwd_s`` is recorded, never gated."""
    import random
    import time

    import yaml

    from toolkit.config_modules import NetworkConfig
    from toolkit.lora_special import LoRASpecialNetwork
    from toolkit.prompt_utils import get_torch_dtype

    with open(os.path.join(paths.artifacts, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    proc = cfg["config"]["process"][0]
    train = proc["train"]
    seed = int(cfg["config"].get("seed", 42))
    torch.manual_seed(seed)
    random.seed(seed)

    model, datasets, _train, _phases = _model_and_datasets(
        os.path.join(paths.artifacts, "config.yaml"))
    t_load = time.perf_counter()
    model.load_transformer()
    load_s = time.perf_counter() - t_load
    model.noise_scheduler = model.get_train_scheduler()
    # phase timers for the in-process step, using the same engine-side
    # prefetch hook the forward arm counts with
    _ph = {"fwd_s": 0.0, "pull_s": 0.0, "pull_rows": 0, "pull_bytes": 0}
    _moe0 = next((m for m in model.model.modules()
                  if type(m).__name__ == "CoreMultiHeadMoE"), None)
    if _moe0 is not None and hasattr(_moe0.expert_source, "prefetch_layer"):
        _src0 = _moe0.expert_source
        _orig_pf = _src0.prefetch_layer

        def _counted_pf(prefix, rows, device, **kw):
            _ph["pull_rows"] += len(rows)
            _ph["pull_bytes"] += len(rows) * (540 * 1024 + 36)
            _t = time.perf_counter()
            r = _orig_pf(prefix, rows, device, **kw)
            _ph["pull_s"] += time.perf_counter() - _t
            return r
        _src0.prefetch_layer = _counted_pf
    device = model.device_torch
    dtype = get_torch_dtype(train.get("dtype", "bf16"))
    tr = model.model
    # trainer order: cast to train dtype, freeze the base (2936-2938)
    tr.to(device, dtype=dtype)
    tr.requires_grad_(False)
    tr.eval()

    # attach in the trainer's call shape (BaseSDTrainProcess:2970-3078)
    mc = model.model_config
    nc = NetworkConfig(**(proc.get("network") or {}))
    network = LoRASpecialNetwork(
        text_encoder=None,
        unet=tr,
        lora_dim=nc.linear,
        multiplier=1.0,
        alpha=nc.linear_alpha,
        train_unet=True,
        train_text_encoder=False,
        conv_lora_dim=nc.conv,
        conv_alpha=nc.conv_alpha,
        is_sdxl=mc.is_xl or mc.is_ssd,
        is_v2=mc.is_v2,
        is_v3=mc.is_v3,
        is_pixart=mc.is_pixart,
        is_auraflow=mc.is_auraflow,
        is_flux=mc.is_flux,
        is_lumina2=mc.is_lumina2,
        is_ssd=mc.is_ssd,
        is_vega=mc.is_vega,
        dropout=nc.dropout,
        use_text_encoder_1=mc.use_text_encoder_1,
        use_text_encoder_2=mc.use_text_encoder_2,
        use_bias=False,
        is_lorm=False,
        network_config=nc,
        network_type=nc.type,
        transformer_only=nc.transformer_only,
        is_transformer=model.is_transformer,
        base_model=model,
        # the trainer wires the model's container whitelist here
        # (BaseSDTrainProcess:2984-2985); without it the default
        # ["Transformer2DModel"] finds zero candidates
        target_lin_modules=model.target_lora_modules,
    )
    network.force_to(device, dtype=dtype)
    model.network = network
    network._update_torch_multiplier()
    network.apply_to(None, tr, False, True)
    network.prepare_grad_etc(None, tr)
    # train as shipped: the run config sets train.gradient_checkpointing
    # (suite policy); the arm mirrors it so the held-slab recompute path
    # is the graded path
    tr.enable_gradient_checkpointing()

    # one real item through the identity layer (same caches the run trained on)
    ds = datasets[0]
    # grader process: the phase-1/2 caching passes ran in the trainer's
    # process, so the per-item cache-completeness flags are unset here.
    # Complete them from disk the same readers _readback grades with --
    # file existence answers, never mtimes or directory scans.
    for it in ds.file_list:
        if not it.is_latent_cached and os.path.exists(it.get_latent_path()):
            it.is_latent_cached = True
        if not it.is_text_embedding_cached:
            variant = it.get_embed_variant('caption')
            if (variant is not None
                    and getattr(variant, 'path', None)
                    and os.path.exists(variant.path)):
                it.is_text_embedding_cached = True
    got = ds[0]
    items = got if isinstance(got, list) else [got]
    from toolkit.data_loader import dto_collation
    batch = dto_collation(items)
    batch.latents = batch.latents.to(device, dtype=dtype)

    noise = torch.randn_like(batch.latents)
    timesteps = torch.tensor([500.0], device=device)
    x_t = model.add_noise(batch.latents, noise, timesteps)
    embeds = batch.prompt_embeds.clone().detach().to(device, dtype=dtype)

    # the trainer's step runs inside the network context (SDTrainer.py:1919)
    # which sets is_active; outside it the LoRA forwards short-circuit to
    # org_forward and the graph never forms
    with network:
        _t_fwd = time.perf_counter()
        pred = model.get_noise_prediction(
            latent_model_input=x_t,
            timestep=timesteps,
            text_embeddings=embeds,
            batch=batch,
        )
        target = (noise - batch.latents).detach()
        loss_img = torch.nn.functional.mse_loss(
            pred.float(), target.float(), reduction="mean")
        audio_pred = pred.get("audio") if hasattr(pred, "get") else None
        audio_target = pred.get("audio_target") if hasattr(pred, "get") else None
        audio_loss = None
        if audio_pred is not None and audio_target is not None:
            audio_loss = torch.nn.functional.mse_loss(
                audio_pred.float(), audio_target.float(), reduction="mean")
            audio_loss = audio_loss * float(
                train.get("audio_loss_multiplier", 1.0))
            total = loss_img + audio_loss
        else:
            total = loss_img

        _ph["fwd_s"] = time.perf_counter() - _t_fwd
        finite = bool(torch.isfinite(loss_img).item()) and bool(
            torch.isfinite(total).item())
        if not finite:
            summary["issues"].append("backward smoke: non-finite loss")

        from extensions_built_in.diffusion_models.magi2.src import (
            magi2_moe_kernels as _KK,
        )
        _KK.reset_host_counters()
        t_bwd = time.perf_counter()
        total.backward()
        bwd_s = time.perf_counter() - t_bwd
        bwd_stats = _KK.host_launch_stats()

    # Attached A/B params live on the NETWORK object (apply_to registers
    # each lora via add_module on the network); the transformer keeps only
    # base params, all of which must stay grad-free.
    lora_named = [n for n, _ in network.named_parameters()]
    base_named = list(tr.named_parameters())
    base_with_grad = [n for n, p in base_named if p.grad is not None]
    lora_with = [n for n, p in network.named_parameters() if p.grad is not None]
    total_grads = len(lora_with) + len(base_with_grad)

    summary["bwd_loss_finite"] = int(finite)
    summary["bwd_audio_terms"] = int(audio_loss is not None
                                     and torch.isfinite(audio_loss).item())
    summary["bwd_grad_param_count"] = total_grads
    summary["bwd_grad_nonlora_count"] = len(base_with_grad)
    summary["bwd_lora_grad_fraction"] = (
        round(len(lora_with) / len(lora_named), 4) if lora_named else 0.0)
    summary["bwd_bwd_s"] = round(bwd_s, 2)
    # step phase decomposition from the timers above: transformer load, the
    # grad forward (containing this step's expert pulls), the pull work inside
    # it, and the backward
    summary["fwd_load_s"] = round(load_s, 1)
    summary["fwd_s"] = round(_ph["fwd_s"], 2)
    summary["fwd_pull_s"] = round(_ph["pull_s"], 2)
    summary["fwd_pulls"] = _ph["pull_rows"]
    summary["fwd_pull_gib"] = round(_ph["pull_bytes"] / 2**30, 2)
    # -- kernel pass T6 producers: only on the kernel arm --------------
    moes = [m for m in tr.modules() if type(m).__name__ == "CoreMultiHeadMoE"]
    if moes and moes[0].expert_apply_path == "kernel":
        import torch as _t

        from extensions_built_in.diffusion_models.magi2.src.magi2_dit import (
            _ExpertLayerFn,
            flash_mh_moe_global_sort,
        )
        # counters of the real grad-enabled path (LoRA + checkpointing),
        # captured across total.backward() alone: the recompute line --
        # the forward ops must launch again here
        summary["bwd_host_launches"] = bwd_stats["launches"]
        summary["bwd_dev_syncs"] = bwd_stats["syncs"]
        moe = moes[2]
        src = moe.expert_source
        # grader-owned ladder shape (SEED=42): any token count valid for
        # the router; the cross-arm grad bars are recorded, not gated
        S_l = 560
        # stage and address on the tensor's own resolved device: the
        # staging dict keys str(device), and torch.device("cuda") vs the
        # tensor-normalized "cuda:0" are different tags (production keys
        # everything off x_heads.device; mirror that here)
        devx = _t.randn(1, device=device).device
        g = _t.Generator(device=devx).manual_seed(42)
        xh = (_t.randn(S_l, moe.num_heads, moe.d_head, generator=g,
                       device=devx) * 0.3).to(_t.bfloat16)
        with _t.no_grad():
            tp, ti = moe._route(xh)
        gi, pr, offs = flash_mh_moe_global_sort(
            topk_probs=tp, topk_indices=ti, num_experts=moe.num_experts)
        gy = _t.randn(S_l, moe.num_heads, moe.d_head, generator=g,
                      device=devx)

        def _ladder(path):
            moe.expert_apply_path = path
            counts = offs[1:] - offs[:-1]
            act = counts.nonzero().flatten().tolist()
            src.prefetch_layer(moe.expert_prefix, act, devx, hold=True)
            xk = xh.clone().requires_grad_(True)
            pk = pr.clone().float().detach().requires_grad_(True)
            y = _ExpertLayerFn.apply(moe, xk, gi, pk, offs, ti)
            gx, gp = _t.autograd.grad(y, (xk, pk), gy)
            return gx.detach(), gp.detach()

        try:
            gx_k, gp_k = _ladder("kernel")
            gx_l, gp_l = _ladder("loop")
        finally:
            moe.expert_apply_path = "kernel"
        summary["bwd_grad_x_max_abs_diff"] = round(
            (gx_k.float() - gx_l.float()).abs().max().item(), 6)
        summary["bwd_grad_p_max_abs_diff"] = round(
            (gp_k - gp_l).abs().max().item(), 6)
        # bwd_grad_p_equal: 1 when the prob grads sit inside 5% of the
        # loop arm's max magnitude (recorded metric, cross-arm bar)
        summary["bwd_grad_p_equal"] = int(
            (gp_k - gp_l).abs().max().item()
            <= 0.05 * max(gp_l.abs().max().item(), 1e-9))
        # the tier tensors are module storage (Parameters or plain attrs):
        # scan the authoritative list, not named_parameters (which can miss
        # plain attrs and would then vacuously pass)
        bad = []
        for m2 in moes:
            for t in list(m2._expert_storage_tensors()) + [
                    getattr(m2, f"{b}_scale") for b in
                    ("W_gate", "W_up", "W_down")]:
                if isinstance(t, _t.Tensor) and t.grad is not None:
                    bad.append(getattr(m2, "expert_prefix", "?"))
        summary["bwd_weight_grad_count"] = len(bad)
        if bad:
            summary["issues"].append(
                f"T6: {len(bad)} expert weight tensors carry .grad "
                f"(e.g. {bad[:3]})")
        # reentrancy: the graded forward op twice on identical inputs is
        # byte-identical and leaves caller inputs untouched. Direct-call
        # probe: the layer's rows must be staged for it (the table never
        # fetches; production staging lives in CoreMultiHeadMoE.forward).
        with _t.no_grad():
            counts2 = offs[1:] - offs[:-1]
            src.prefetch_layer(moe.expert_prefix,
                               counts2.nonzero().flatten().tolist(),
                               devx, hold=True)
            y1 = moe._expert_apply_kernel(xh, gi, pr.float(), offs, ti)[0]
            xh2, gi2, pr2, ti2 = (xh.clone(), gi.clone(), pr.clone(),
                                  ti.clone())
            y2 = moe._expert_apply_kernel(xh2, gi2, pr2, offs, ti2)[0]
            src.release_layer(moe.expert_prefix)
        summary["kernel_reentrant"] = int(
            _t.equal(y1, y2) and _t.equal(xh, xh2) and _t.equal(gi, gi2)
            and _t.equal(pr, pr2) and _t.equal(ti, ti2))
        if not summary["kernel_reentrant"]:
            summary["issues"].append(
                "T6: kernel forward not reentrant (byte compare failed or "
                "caller inputs mutated)")
    # negative-shape guard: a grad on any base param is an issue, never a
    # warning (silent pass on a wrong census is the failure mode)
    if base_with_grad:
        summary["issues"].append(
            f"backward census: {len(base_with_grad)} base-param grads, "
            f"e.g. {base_with_grad[:5]}")
    if not lora_named:
        summary["issues"].append("backward census: no LoRA params attached")
    if total_grads == 0:
        summary["issues"].append("backward census: no grads collected")
    if lora_named and len(lora_with) != len(lora_named):
        summary["issues"].append(
            f"backward census: {len(lora_named) - len(lora_with)} attached "
            "A/B params collected no grad")


def _readback(paths, params, cfg_path, job_dir):
    """Grade what the run left on disk, from a fresh process (reader-vs-
    cache; inside the encoding process it would only grade that process's
    own state).

    Attribution is the fork's identity layer via _model_and_datasets: every
    item answers for its own latent/sidecar/embed paths. No directory
    scanning for truth, no mtime heuristics, no re-derived filename hashes.
    Files that sit in a cache directory OUTSIDE the expected set belong to
    another model or era (the dataset copies are shared): counted as stale,
    never graded. Embeds/fixed are graded only when the run selected
    phase 2."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    from toolkit.dataloader_mixins import BLANK_CAPTION_TEXT

    model, datasets, train, phases = _model_and_datasets(cfg_path)

    summary = {"clips": 0, "items": 0, "videos_cached": 0, "sidecars": 0,
               "pairs": 0, "latent_dtypes": set(), "latent_ch48": 0,
               "window_keys": 0, "audio_dtypes": set(), "audio_shape_ok": 0,
               "audio_meta_ok": 0, "te_expected": 0, "te_present": 0,
               "te_ok": 0, "te_stale": 0, "cache_stale": 0,
               "te_fixed": 0, "issues": []}

    def _grade_latent(full):
        sd = load_file(full, device="cpu")
        lat = sd.get("latent")
        if lat is None:
            summary["issues"].append(f"{os.path.basename(full)}: no latent key")
            return
        summary["latent_dtypes"].add(str(lat.dtype))
        summary["latent_ch48"] += int(lat.ndim == 4 and lat.shape[0] == 48)
        ok = "frames_to_extract" in sd and "video_fps" in sd
        summary["window_keys"] += int(ok)
        if not ok:
            summary["issues"].append(
                f"{os.path.basename(full)}: window keys absent")

    def _grade_sidecar(full):
        sd = load_file(full, device="cpu")
        a = sd.get("audio_latent")
        if a is None:
            summary["issues"].append(
                f"{os.path.basename(full)}: no audio_latent key")
            return
        summary["audio_dtypes"].add(str(a.dtype))
        nf = None
        mj = sd.get("meta_json")
        if mj is not None:
            meta = json.loads(bytes(mj.tolist()).decode("utf-8"))
            nf = meta.get("num_frames")
            summary["audio_meta_ok"] += int(
                ".audio_stable_audio_open.safetensors" in full
                and meta.get("audio_vae_id") == "stable_audio_open")
        summary["audio_shape_ok"] += int(
            a.ndim == 2 and a.shape[1] == 64
            and isinstance(nf, int) and a.shape[0] == 2 * nf)

    def _grade_embed(full, allow_empty_rows):
        # precedent: h3_vae_fixtures_runner._load_with_meta -- one safe_open,
        # get_tensor gives torch objects; grade on t.dtype/t.shape, never on
        # dtype strings (safetensors spells bfloat16 "BF16", torch spells it
        # "torch.bfloat16" -- comparing either style against the other's
        # literal silently grades everything as bad)
        try:
            with safe_open(full, framework="pt", device="cpu") as f:
                cls_name = (f.metadata() or {}).get("class_name", "")
                if cls_name != "AdvancedPromptEmbeds" \
                        or "text_embeds" not in list(f.keys()):
                    summary["issues"].append(
                        f"{os.path.basename(full)}: not a magi2 embed "
                        f"(class={cls_name!r})")
                    return
                t = f.get_tensor("text_embeds")
                ok = (t.ndim == 2 and t.shape[-1] == 5120
                      and t.dtype == torch.bfloat16
                      and (t.shape[0] >= 0 if allow_empty_rows
                           else t.shape[0] > 0))
                summary["te_ok"] += int(ok)
                if not ok:
                    summary["issues"].append(
                        f"{os.path.basename(full)}: bad embed "
                        f"{tuple(t.shape)} {t.dtype}")
        except (OSError, KeyError, ValueError, RuntimeError) as e:
            summary["issues"].append(f"{os.path.basename(full)}: {e}")

    expected_by_dir: dict = {}
    for ds in datasets:
        for item in ds.file_list:
            summary["items"] += 1
            lp = item.get_latent_path()
            expected_by_dir.setdefault(os.path.dirname(lp), set()).add(
                os.path.basename(lp))
            lat_ok = os.path.exists(lp)
            if lat_ok:
                summary["videos_cached"] += 1
                _grade_latent(lp)
            else:
                summary["issues"].append(
                    f"{os.path.basename(item.path)}: latent missing")
            if item._audio_expected():
                sp = item._audio_latent_sidecar_path()
                expected_by_dir.setdefault(os.path.dirname(sp), set()).add(
                    os.path.basename(sp))
                side_ok = os.path.exists(sp)
                if side_ok:
                    summary["sidecars"] += 1
                    _grade_sidecar(sp)
                else:
                    summary["issues"].append(
                        f"{os.path.basename(item.path)}: sidecar missing")
                summary["pairs"] += int(lat_ok and side_ok)
            if 2 in phases and ds.is_caching_text_embeddings:
                encode_targets, _, dopsd = ds._caption_embed_targets(item)
                for tpath, _cap in encode_targets + dopsd:
                    summary["te_expected"] += 1
                    expected_by_dir.setdefault(
                        os.path.dirname(tpath), set()).add(os.path.basename(tpath))
                    if os.path.exists(tpath):
                        summary["te_present"] += 1
                        _grade_embed(tpath, allow_empty_rows=False)
                    else:
                        summary["issues"].append(
                            f"{os.path.basename(item.path)}: caption embed "
                            "missing")

    # ground-truth denominator: media files on disk the dataset did not keep
    from ..trainer_kit import load_map
    for folder in load_map(params["dataset"]):
        summary["clips"] += sum(
            1 for f in os.listdir(folder)
            if f.lower().endswith(_VIDEO_EXT))

    # stale sweep: files inside the touched cache dirs that no item claims
    for d, names in expected_by_dir.items():
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if not fn.endswith(".safetensors") or fn in names:
                continue
            if os.path.basename(d) == "_t_e_cache":
                summary["te_stale"] += 1
            else:
                summary["cache_stale"] += 1

    # fixed-prompt store: the one authority is SDTrainer._fixed_embed_cache_path
    if 2 in phases:
        from types import SimpleNamespace

        from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
        stub = SimpleNamespace(sd=model, training_folder=os.path.dirname(job_dir),
                               save_root=os.path.dirname(job_dir),
                               do_long_prompts=False)
        fixed_targets = [
            ("unconditional", train.get("unconditional_prompt", ""),
             {"long_prompts": False}),
            ("blank", BLANK_CAPTION_TEXT, {}),
        ]
        for kind, text, flags in fixed_targets:
            fp = SDTrainer._fixed_embed_cache_path(stub, kind, text, flags)
            if os.path.exists(fp):
                summary["te_fixed"] += 1
                _grade_embed(fp, allow_empty_rows=True)
            else:
                summary["issues"].append(f"fixed embed missing: {kind}")

    if 3 in phases:
        _readback_experts(paths, summary)
        mk = model.model_config.model_kwargs
        if bool(mk.get("expert_forward_smoke", False)):
            _readback_forward(paths, summary, params)
        if bool(mk.get("expert_backward_smoke", False)):
            _readback_backward(paths, summary)
        if bool(params.get("kernel_probe", False)):
            _readback_kernels(paths, summary, params)

    if bool(params.get("step0", False)):
        _readback_step0(paths, summary, cfg_path, job_dir)

    out = os.path.join(paths.artifacts, "magi2_cache.json")
    os.makedirs(paths.artifacts, exist_ok=True)
    summary["latent_dtypes"] = sorted(summary["latent_dtypes"])
    summary["audio_dtypes"] = sorted(summary["audio_dtypes"])
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)


def _spawn(paths, params, manifest, cfg_path, job_dir):
    import subprocess
    import sys

    log_path = os.path.join(paths.artifacts, "run.log")
    rc = subprocess.call(
        [sys.executable, "run.py", cfg_path, "--log", log_path],
        cwd=manifest["cwd"],
    )
    # the manifest is written on failed runs too: the post-mortem needs it,
    # and a helper crash never overrides the measured run's own rc
    try:
        _readback(paths, params, cfg_path, job_dir)
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        # the traceback rides the record: without it the wrapper reduces a
        # graded failure to one exception line and post-mortems guess
        with open(os.path.join(paths.artifacts, "readback_traceback.txt"), "w") as f:
            f.write(tb)
        with open(os.path.join(paths.artifacts, "magi2_cache.json"), "w") as f:
            json.dump({"clips": None, "issues": [f"readback failed: {e}"]}, f)
        # the kernel arm's named raises are arm-contract failures, not
        # grader hiccups: a requested-but-unimplemented kernel path must
        # exit nonzero and never complete quietly on the loop (kernel pass
        # T1 acceptance) -- the generic issues path would return the
        # measured run's own rc
        msg = str(e)
        if ("kernel arm refuses" in msg
                or "kernel backward not landed" in msg
                or "expert_kernel=" in msg):
            rc = 1
    return rc


@tag_metrics("artifacts/magi2_cache.json")
def _parse(paths: RunPaths, params):
    out = {k: None for k in _METRICS}
    try:
        with open(os.path.join(paths.artifacts, "magi2_cache.json")) as f:
            data = json.load(f)
    except FileNotFoundError:
        return out
    for k in ("clips", "items", "videos_cached", "sidecars", "pairs",
              "latent_ch48", "window_keys", "audio_shape_ok", "audio_meta_ok",
              "te_expected", "te_present", "te_ok", "te_stale", "cache_stale",
              "te_fixed",
              "dit_static_gib", "dit_tier_gib", "dit_tier_keys",
              "readback_experts", "readback_tensors", "readback_mismatch",
              "blob_oracle_fields", "blob_oracle_mismatch",
              "row_fault_ms_p50", "row_fault_ms_max", "expert_fault_ms_p50",
              "gpu_peak_mib", "rss_peak_mib",
              "fwd_load_s", "fwd_s", "fwd_pulls", "fwd_pull_gib", "fwd_pull_s",
              "fwd_finite", "fwd_deterministic", "fwd_mean_abs",
              "fwd_dequant_mismatches", "fwd_router_ids_ok",
              "fwd_csr_deterministic",
              "bwd_loss_finite", "bwd_audio_terms", "bwd_grad_param_count",
              "bwd_grad_nonlora_count", "bwd_lora_grad_fraction",
              "bwd_bwd_s",
              # kernel pass program surface (declared at T1; null until the
              # cards that produce them land -- never fabricated)
              "fwd_tokens", "fwd_rows", "fwd_kernel_dequant_mismatches",
              "fwd_kernel_equal", "fwd_kernel_max_abs_diff",
              "fwd_oracle_max_abs_diff", "fwd_kernel_ms",
              "fwd_act_quant_ms", "fwd_gu_grouped_ms",
              "fwd_down_act_quant_ms", "fwd_down_grouped_ms",
              "fwd_down_reduce_ms",
              "fwd_host_launches", "fwd_dev_syncs", "fwd_prep_host_ops",
              "kernel_reentrant",
              "bwd_grad_x_max_abs_diff", "bwd_grad_p_equal",
              "bwd_weight_grad_count", "bwd_host_launches",
              "bwd_dev_syncs", "bwd_grad_p_max_abs_diff",
              "fwd_kernel_active_rows", "fwd_kernel_pull_gib",
              "steps_done", "loss_first", "loss_last", "step_s_mean",
              "loss_steps", "step_s_list",
              # step-0 sampling arm
              "sample_rounds", "sample_steps", "sample_total_s",
              "sample_step_s_mean", "sample_step_s_max", "sample_shift",
              "sample_video_cfg", "sample_audio_cfg", "sample_finite",
              "sample_v_std", "sample_a_std", "sample_video_shape",
              "sample_audio_shape", "samples_written", "mp4_frames",
              "mp4_fps", "mp4_dur_s", "mp4_w", "mp4_h", "audio_codec",
              "audio_sr", "audio_s"):
        out[k] = data.get(k)
    lat_dt = data.get("latent_dtypes") or []
    out["latent_fp16"] = data.get("videos_cached") if lat_dt == ["torch.float16"] else 0
    out["latent_fp32"] = data.get("videos_cached") if lat_dt == ["torch.float32"] else 0
    aud_dt = data.get("audio_dtypes") or []
    out["audio_fp32"] = data.get("sidecars") if aud_dt == ["torch.float32"] else 0
    out["issues"] = len(data.get("issues") or [])
    # kit mem watcher: read at parse time, not during _readback -- the
    # watcher thread emits its final summary after spawn_job returns, so
    # the authoritative peak only exists once the run is fully over. The
    # periodic "mem" events carry peak/rss_peak too: fold both kinds so a
    # run that ends before the summary flush still reports the peaks.
    gpu_peak = rss_peak = None
    try:
        with open(paths.events) as f:
            for line in f:
                if '"mem_summary"' in line or '"mem"' in line:
                    ev = json.loads(line)
                    gpu_peak = max(gpu_peak or 0, ev.get("peak") or 0) or gpu_peak
                    rss_peak = max(rss_peak or 0, ev.get("rss_peak") or 0) or rss_peak
    except FileNotFoundError:
        pass
    out["gpu_peak_mib"] = gpu_peak
    out["rss_peak_mib"] = rss_peak
    _routing_trace(paths, out)
    _step_progress(paths, out)
    _sample_trace(paths, out)
    return out


def _step_progress(paths, out):
    """Step-run training progress extraction (kernel pass T1 surface): the
    magi2 loss_log.db rows are empty, so the stderr progress lines
    ('NNN.NNs/it' + 'loss: X') are the step-time and loss evidence. First/
    last loss and the mean step seconds on lines that carry both are
    recorded; steps_done stays null until the training-grade card (T8)
    pins the exact step-boundary form against real records -- never a
    fabricated count."""
    import re
    # the tqdm completed-step line carries the rate BEFORE loss
    # ('... 208.68s/it, lr: 1.0e-04 loss: 2.082e+00]'), so the rate-first
    # form is the producer; the loss-first form is kept for template
    # variants. Identical lines repeat per refresh: dedupe.
    rate_first = re.compile(
        r"([0-9][0-9.]*)s/it[^\n]*?loss[:= ]+([0-9][0-9.eE+-]*)")
    solo_loss = re.compile(r"loss[:= ]+([0-9][0-9.]*)")
    losses, rates, paired = [], [], []
    seen = set()
    try:
        with open(paths.stderr, errors="replace") as f:
            for ln in f:
                m = rate_first.search(ln)
                if m:
                    key = (m.group(1), m.group(2))
                    if key not in seen:
                        seen.add(key)
                        rates.append(float(m.group(1)))
                        paired.append(float(m.group(2)))
                    continue
                m = solo_loss.search(ln)
                if m:
                    losses.append(float(m.group(1)))
    except FileNotFoundError:
        return
    trace = paired or losses
    if trace:
        out["loss_first"] = trace[0]
        out["loss_last"] = trace[-1]
    if rates:
        out["step_s_mean"] = round(sum(rates) / len(rates), 2)
    # T8 per-step traces (capped to the first 8 steps): the ordered,
    # deduped loss/rate pairs the loss-trace comparison cites
    out["loss_steps"] = [round(v, 4) for v in trace[:8]]
    out["step_s_list"] = [round(v, 2) for v in rates[:8]]


def _sample_trace(paths, out):
    """Step-0 sampling evidence from stdout. The trace patterns are the
    suite's own marker regexes re-used verbatim (single definition -- the
    expect surface and the extraction can never drift apart)."""
    import re

    def _rx(name):
        return re.compile(_MARKERS[name])

    starts, dones, steps = [], [], []
    try:
        with open(paths.stdout, errors="replace") as f:
            for ln in f:
                m = _rx("sample_start").search(ln)
                if m:
                    starts.append(m.groupdict())
                    continue
                m = _rx("sample_step").search(ln)
                if m:
                    steps.append(m.groupdict())
                    continue
                m = _rx("sample_done").search(ln)
                if m:
                    dones.append(m.groupdict())
    except FileNotFoundError:
        return
    out["sample_rounds"] = len(starts)
    if starts:
        s = starts[-1]
        out["sample_shift"] = float(s["shift"])
        out["sample_video_cfg"] = float(s["vcfg"])
        out["sample_audio_cfg"] = float(s["acfg"])
    if steps:
        # first step's last_s carries the pre-loop setup; mean/max over the
        # rest are the per-step cost evidence
        vals = [float(st["s"]) for st in steps]
        tail = vals[1:] or vals
        out["sample_step_s_mean"] = round(sum(tail) / len(tail), 2)
        out["sample_step_s_max"] = round(max(tail), 2)
    if dones:
        d = dones[-1]
        out["sample_steps"] = int(d["steps"])
        out["sample_total_s"] = float(d["total"])
        out["sample_finite"] = int(d["vfin"]) * int(d["afin"])
        out["sample_v_std"] = float(d["vstd"])
        out["sample_a_std"] = float(d["astd"])
        out["sample_video_shape"] = d["vshape"]
        out["sample_audio_shape"] = d["ashape"]
    if starts or dones:
        os.makedirs(paths.artifacts, exist_ok=True)
        with open(os.path.join(paths.artifacts, "sample_trace.json"), "w") as f:
            json.dump({"starts": starts, "steps": steps, "dones": dones}, f,
                      indent=1)


def _readback_step0(paths, summary, cfg_path, job_dir):
    """Step-0 arm: grade the written mp4s. Shape expectations are derived
    from the run's merged config (sample block) plus the packing grid.
    ffprobe checks frames/fps/size and the audio stream (codec, rate,
    duration); the audio duration also verifies the waveform was
    resampled out of the 512/441 stretched domain."""
    import glob
    import subprocess

    import yaml

    from extensions_built_in.diffusion_models.magi2.src import packing

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    sample = cfg["config"]["process"][0]["sample"]
    exp_w = int(sample["width"]) // packing.LATENT_SPATIAL * packing.LATENT_SPATIAL
    exp_h = int(sample["height"]) // packing.LATENT_SPATIAL * packing.LATENT_SPATIAL
    exp_frames = packing.align_num_frames_down(int(sample["num_frames"]))
    exp_audio_s = exp_frames * 2.0 / 25.0  # L*1764/44100 with L = 2*frames
    T_exp = 1 + (exp_frames - 1) // packing.LATENT_TEMPORAL

    mp4s = sorted(glob.glob(os.path.join(job_dir, "samples", "*.mp4")))
    summary["samples_written"] = len(mp4s)
    if not mp4s:
        summary["issues"].append("step0: no mp4 written in the job samples "
                                 "folder")
        return
    if len(mp4s) > len(sample.get("samples") or [1]):
        summary["issues"].append(
            f"step0: {len(mp4s)} mp4s for {len(sample.get('samples') or [1])} "
            f"sample(s): the second round of a steps:0 job was not deduped")

    def _probe(path):
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", path],
            capture_output=True, text=True, check=False)
        if r.returncode != 0:
            summary["issues"].append(
                f"step0: ffprobe failed rc={r.returncode} on "
                f"{os.path.basename(path)}: {r.stderr[:200]}")
            return None
        return json.loads(r.stdout or "{}")

    data = _probe(mp4s[-1])
    if data is None:
        return
    v = next((s for s in data.get("streams", [])
              if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", [])
              if s.get("codec_type") == "audio"), None)
    if v is None:
        summary["issues"].append("step0: mp4 has no video stream")
        return
    summary["mp4_w"] = int(v.get("coded_width") or v.get("width") or 0)
    summary["mp4_h"] = int(v.get("coded_height") or v.get("height") or 0)
    nbf = v.get("nb_frames")
    if nbf is None:
        # count when the container header omits it (muxers vary)
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-print_format", "json", mp4s[-1]],
            capture_output=True, text=True, check=False)
        try:
            nbf = json.loads(r.stdout)["streams"][0]["nb_read_frames"]
        except Exception:  # noqa: BLE001
            nbf = None
    summary["mp4_frames"] = int(nbf) if nbf not in (None, "N/A") else None
    fr = v.get("avg_frame_rate") or "0/1"
    num, _, den = fr.partition("/")
    try:
        summary["mp4_fps"] = round(float(num) / float(den or 1), 4)
    except (ValueError, ZeroDivisionError):
        summary["mp4_fps"] = None
    try:
        summary["mp4_dur_s"] = round(float(v.get("duration")
                                           or data.get("format", {}).get(
                                               "duration")), 3)
    except (TypeError, ValueError):
        summary["mp4_dur_s"] = None
    if a is None:
        summary["issues"].append("step0: mp4 has no audio stream "
                                 "(with_audio is on by default)")
    else:
        summary["audio_codec"] = a.get("codec_name")
        summary["audio_sr"] = int(a.get("sample_rate") or 0) or None
        try:
            summary["audio_s"] = round(float(a.get("duration")), 3)
        except (TypeError, ValueError):
            summary["audio_s"] = None
        if summary["audio_s"] is not None and abs(
                summary["audio_s"] - exp_audio_s) > 0.02 * exp_audio_s + 0.05:
            summary["issues"].append(
                f"step0: audio stream {summary['audio_s']}s vs expected "
                f"{round(exp_audio_s, 3)}s - inverse 441/512 stretch domain")
    # shape gates against the cfg-derived expectation
    if summary["mp4_frames"] not in (None, exp_frames):
        summary["issues"].append(
            f"step0: {summary['mp4_frames']} video frames, expected "
            f"{exp_frames} (cfg {sample['num_frames']} snapped 4n+1)")
    if summary["mp4_fps"] not in (None, packing.VIDEO_FPS):
        summary["issues"].append(
            f"step0: mp4 fps {summary['mp4_fps']}, expected "
            f"{packing.VIDEO_FPS}")
    if (summary["mp4_w"], summary["mp4_h"]) != (exp_w, exp_h):
        summary["issues"].append(
            f"step0: mp4 {summary['mp4_w']}x{summary['mp4_h']}, expected "
            f"{exp_w}x{exp_h}")
    # the done-line video shape carries the latent grid; grade T there too
    print(f"magi2 step0 readback: {len(mp4s)} mp4(s), frames="
          f"{summary['mp4_frames']} fps={summary['mp4_fps']} "
          f"{summary['mp4_w']}x{summary['mp4_h']} audio={summary['audio_codec']}"
          f"/{summary['audio_sr']}Hz/{summary['audio_s']}s T_exp={T_exp}")


def _routing_trace(paths, out):
    """Per-step routing census printed by the REAL training step
    (Magi2Model.get_noise_prediction prints one 'magi2 route <json>'
    line per grad-enabled forward: call number, dataset item paths,
    and per-MoE-layer active-expert bitmaps as base64 -- bit i set
    means expert row i was routed that call; rows per layer are
    num_heads * num_experts, head-major). Extracted to
    artifacts/routing_trace.jsonl verbatim; a malformed line counts
    into issues (loud, never silently dropped). Nothing here re-runs
    the model -- the data is written down where it is computed."""
    PRE = "magi2 route "
    lines = []
    try:
        with open(paths.stdout) as f:
            for ln in f:
                i = ln.find(PRE)
                if i >= 0:
                    lines.append(ln[i + len(PRE):].strip())
    except FileNotFoundError:
        pass
    out["route_calls"] = len(lines)
    if not lines:
        return
    os.makedirs(paths.artifacts, exist_ok=True)
    bad = 0
    with open(os.path.join(paths.artifacts, "routing_trace.jsonl"), "w") as f:
        for ln in lines:
            try:
                json.loads(ln)
            except ValueError:
                bad += 1
                continue
            f.write(ln + "\n")
    if bad:
        out["issues"] = (out.get("issues") or 0) + bad


_kit_switches = {
    "expert_apply": _MK + ".expert_kernel",
    "kernel_variant": _MK + ".expert_kernel_variant",
    "kernel_variant_gu": _MK + ".expert_kernel_variant_gu",
    "kernel_variant_down": _MK + ".expert_kernel_variant_down",
    "bwd_smoke": _MK + ".expert_backward_smoke",
    # step-0 sampling arm: the schedule step count is config-owned
    # (sample block); the template ships the released preview value 100
    "sample_steps": "config.process[0].sample.sample_steps",
}


def _kit_flags(params):
    ea = params.get("expert_apply", "loop")
    return [
        *(["ea" + ea] if ea not in ("loop", "unset") else []),
        *(["tok" + str(params["fwd_tokens"])]
          if params.get("fwd_tokens") else []),
        *(["kprobe"] if params.get("kernel_probe") else []),
        *(["bwds"] if params.get("bwd_smoke") else []),
        *(["step0"] if params.get("step0") else []),
        *(["ss" + str(params["sample_steps"])]
          if params.get("sample_steps") not in (None, 100) else []),
        *(["v" + params["kernel_variant"]]
          if params.get("kernel_variant", "default") != "default" else []),
        *(["vgu" + params["kernel_variant_gu"]]
          if params.get("kernel_variant_gu") else []),
        *(["vdn" + params["kernel_variant_down"]]
          if params.get("kernel_variant_down") else []),
    ]


_kit = TrainerKit(
    namespace="MAGI2P1",
    module="tools.runtool.suites.magi2_phase1",
    extra_params={
        "expert_apply": Param(
            "enum", default="loop",
            choices=("kernel", "loop", "legacy", "unset"),
            desc="expert_kernel model kwarg: 'kernel' = grouped nvfp4 "
                 "tl.dot_scaled arm; 'loop' = interim Python row loop "
                 "(suite default, keeps pre-flip template replays on the "
                 "campaign anchors; the model's shipped default is "
                 "'kernel' since the flip); 'legacy' = loop over the "
                 "get_rows supply (holder forces the engine off, explicit "
                 "expert_engine=true conflicts); 'unset' = write no "
                 "expert_kernel at all, so the run exercises the holder's "
                 "shipped default",
        ),
        "fwd_tokens": Param(
            "int", default=0,
            desc="grader synthetic video token count for the forward arm "
                 "(0 = shipped 512 -> 560 rows with audio+text); lets the "
                 "row-invariance line pair two token counts on one tree",
        ),
        "bwd_smoke": Param(
            "bool", default=False,
            desc="enable the grader-side backward smoke (model_kwargs "
                 "expert_backward_smoke) on step arms: attaches LoRA, "
                 "runs one grad-enabled fwd+bwd on a real cached item, "
                 "and produces the bwd_*/kernel_reentrant census gates "
                 "of the kernel pass (T6/T8)",
        ),
        "kernel_probe": Param(
            "bool", default=False,
            desc="run the kernel pass T2 grader arms (tier-address table "
                 "fidelity, decode oracle bit-match, nibble-swap "
                 "discrimination control, bscale refusal fixtures, "
                 "resident-vs-staged supply compare) in phase-3",
        ),
        "kernel_variant": Param(
            "str", default="default",
            desc="expert_kernel_variant model kwarg: named entry of the "
                 "model-owned dispatch tables (T4 sweep ladder), applied "
                 "to both; unknown names refuse at load",
        ),
        "kernel_variant_gu": Param(
            "str", default="",
            desc="expert_kernel_variant_gu model kwarg: per-op gate/up "
                 "dispatch entry (gu-only candidates: bm128, bn64, "
                 "bkm128); conflicts with kernel_variant refuse at load",
        ),
        "kernel_variant_down": Param(
            "str", default="",
            desc="expert_kernel_variant_down model kwarg: per-op down "
                 "dispatch entry (down-only candidates: bt128, bn256, "
                 "bkm128); conflicts with kernel_variant refuse at load",
        ),
        "step0": Param(
            "bool", default=False,
            desc="step-0 sampling arm: base template folder/test/"
                 "magi2_step0.yaml (steps 0, skip_first_sample, one fixed "
                 "prompt at the shipped preview conditioning). Grades the "
                 "denoise loop (sample_start/step/done traces: rounds==1, "
                 "finite latents, per-step seconds) and the written mp4 "
                 "(frames/fps/size + audio codec/rate/duration through "
                 "ffprobe, expectations derived from the merged config). "
                 "Submit with steps=0 sample=true; warm caches give the "
                 "vae_skip/te_skip/fixed_cache triple",
        ),
        "sample_steps": Param(
            "int", default=100, min=1, max=200,
            desc="sample.sample_steps: the UniPC schedule length "
                 "(released preview value 100; a small count is the fast "
                 "plumbing smoke, not a quality run)",
        ),
    },
    switches={k: v for k, v in _kit_switches.items()},
    extra_flags=_kit_flags,
    extra_markers=_MARKERS,
    parse=_parse,
    spawn_job=_spawn,
)

SUITE = _kit.suite(
    suite_id="magi2_phase1",
    variants=("v1",),
    metrics=_METRICS,
    # ceiling covers full-length step-0 sampling runs plus load and
    # readback
    timeout_s=6 * 3600,
    retention="disposable",
    desc="MAGI-2 phase-1 dual-vae acceptance (run.py): cold/warm gates for "
         "the shared wan_2.2_vae latents and the clip-tied stable_audio_open "
         "sidecars; post-run cache manifest grades dtype/shape/window keys "
         "(not just existence). base points at folder/test/magi2_phase1.yaml; "
         "step0 arm (steps=0 sample=true step0=true) uses "
         "folder/test/magi2_step0.yaml",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
