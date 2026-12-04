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
(audio_no_track marker) and simply has no sidecar in the manifest -- the
owner's drop policy, not a failure.
"""

import json
import os

import torch

from ..registry import RunPaths
from ..trainer_kit import TrainerKit, tag_metrics

_VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm")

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
        with open(os.path.join(paths.artifacts, "magi2_cache.json"), "w") as f:
            json.dump({"clips": None, "issues": [f"readback failed: {e}"]}, f)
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
              "te_fixed"):
        out[k] = data.get(k)
    lat_dt = data.get("latent_dtypes") or []
    out["latent_fp16"] = data.get("videos_cached") if lat_dt == ["torch.float16"] else 0
    out["latent_fp32"] = data.get("videos_cached") if lat_dt == ["torch.float32"] else 0
    aud_dt = data.get("audio_dtypes") or []
    out["audio_fp32"] = data.get("sidecars") if aud_dt == ["torch.float32"] else 0
    out["issues"] = len(data.get("issues") or [])
    return out


_kit = TrainerKit(
    namespace="MAGI2P1",
    module="tools.runtool.suites.magi2_phase1",
    extra_markers=_MARKERS,
    parse=_parse,
    spawn_job=_spawn,
)

SUITE = _kit.suite(
    suite_id="magi2_phase1",
    variants=("v1",),
    metrics=_METRICS,
    timeout_s=30 * 60,
    retention="disposable",
    desc="MAGI-2 phase-1 dual-vae acceptance (run.py): cold/warm gates for "
         "the shared wan_2.2_vae latents and the clip-tied stable_audio_open "
         "sidecars; post-run cache manifest grades dtype/shape/window keys "
         "(not just existence). base points at folder/test/magi2_phase1.yaml",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
