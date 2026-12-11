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
    "route_calls": "routing-trace lines printed by real training steps (count)",
    "steps_done": "training steps completed on step-run arms",
    "loss_first": "first logged step loss on step-run arms",
    "loss_last": "last logged step loss on step-run arms",
    "step_s_mean": "mean seconds/step on step-run arms (progress line)",
    "loss_steps": "ordered per-step losses (first 8, deduped pairs)",
    "step_s_list": "ordered per-step seconds (first 8, deduped pairs)",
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
    # step-0 sampling arm: the schedule step count is config-owned
    # (sample block); the template ships the released preview value 100
    "sample_steps": "config.process[0].sample.sample_steps",
}


def _kit_flags(params):
    ea = params.get("expert_apply", "loop")
    return [
        *(["ea" + ea] if ea not in ("loop", "unset") else []),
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
