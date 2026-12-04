"""magi2_phase1: MAGI-2 phase-1 dual-vae caching acceptance.

Real run.py passes over a tool-owned dataset (phases [1] by default;
[1, 2] for the embed-caching arm), graded two ways:

* declared markers -- the video/audio gate prints are the intent surface:
  cold: video_wan_load + audio_vae_load + audio_cache_pass + audio_unload
  present, vae_skip/audio_skip absent; warm: the inverse
  (vae_skip + audio_skip present, no loads, no encode passes).
* post-run cache manifest -- the reader-vs-cache grade, from a fresh
  process after run.py exits: per clip, a video cache file (latent fp32,
  48 ch, window keys) and a clip-tied sidecar (audio_latent [2*frames, 64]
  fp32, meta audio_vae_id stable_audio_open). Existence-only would let a
  wrong-width audio cache pass the markers silently, and width < 64 is
  the known silent-wrong failure for this model.

A clip with no audio track is removed by the pass with a printed line
(audio_no_track marker) and simply has no sidecar in the manifest -- the
owner's drop policy, not a failure.
"""

import json
import os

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
    "videos_cached": "clips with a video latent cache file",
    "sidecars": "clips with an audio sidecar",
    "pairs": "clips with both (audio-less clips are dropped: no pair, no fail)",
    "latent_fp16": "video cache latents stored fp16 (the shared id's shipped precision)",
    "latent_fp32": "video cache latents stored fp32 (only if the id's file changes; see latent_dtypes)",
    "latent_ch48": "video cache latents [48, T, h, w]",
    "window_keys": "video cache files carrying frames_to_extract + video_fps",
    "audio_fp32": "sidecar audio_latent stored fp32 (SAO is fp32-pinned)",
    "audio_shape_ok": "sidecars [L, 64] with L == 2*frames from meta",
    "audio_meta_ok": "sidecar meta audio_vae_id matches the filename id",
    "issues": "manifest entries that failed validation",
}


def _readback(paths, params):
    """Grade what the run left on disk, from a fresh process (reader-vs-
    cache; inside the encoding process it would only grade that process's
    own state). Writes artifacts/magi2_cache.json for _parse."""
    from safetensors.torch import safe_open

    from ..trainer_kit import load_map

    summary = {"clips": 0, "videos_cached": 0, "sidecars": 0, "pairs": 0,
               "latent_dtypes": set(), "latent_ch48": 0, "window_keys": 0,
               "audio_dtypes": set(), "audio_shape_ok": 0, "audio_meta_ok": 0,
               "issues": []}

    def _open(cache_dir, fn):
        with safe_open(os.path.join(cache_dir, fn), framework="pt",
                       device="cpu") as f:
            ks = list(f.keys())
            return {k: f.get_tensor(k) for k in ks}

    for folder in load_map(params["dataset"]):
        cache = os.path.join(folder, "_latent_cache")
        clips = [f for f in sorted(os.listdir(folder))
                 if f.lower().endswith(_VIDEO_EXT)]
        summary["clips"] += len(clips)
        have = set(os.listdir(cache)) if os.path.isdir(cache) else set()
        for clip in clips:
            stem = os.path.splitext(clip)[0]
            sides = sorted(f for f in have if f.startswith(f"{stem}.audio_"))
            # this id's files only: _latent_cache/ is shared by every vae_id
            # that ever cached this dataset, and another model's file
            # (different hash suffix, different keys) is not magi2's state.
            vids = []
            for fn in sorted(have):
                if not fn.startswith(stem + "_") or ".audio_" in fn:
                    continue
                try:
                    with safe_open(os.path.join(cache, fn), framework="pt",
                                   device="cpu") as probe:
                        if (probe.metadata() or {}).get("vae_id") != "wan_2.2_vae":
                            continue
                except (OSError, KeyError, ValueError, RuntimeError) as e:
                    # unreadable file under a live clip's stem: record it,
                    # do not swallow (a corrupt magi2 file must not vanish
                    # from the grade as "someone else's stale file")
                    summary["issues"].append(f"{fn}: unreadable: {e}")
                    continue
                vids.append(fn)
            summary["videos_cached"] += int(bool(vids))
            summary["sidecars"] += int(bool(sides))
            summary["pairs"] += int(bool(vids) and bool(sides))
            for fn in vids:
                try:
                    sd = _open(cache, fn)
                    lat = sd.get("latent")
                    if lat is None:
                        summary["issues"].append(f"{fn}: no latent key")
                        continue
                    summary["latent_dtypes"].add(str(lat.dtype))
                    summary["latent_ch48"] += int(
                        lat.ndim == 4 and lat.shape[0] == 48)
                    ok = "frames_to_extract" in sd and "video_fps" in sd
                    summary["window_keys"] += int(ok)
                    if not ok:
                        summary["issues"].append(f"{fn}: window keys absent")
                except (OSError, KeyError, ValueError, RuntimeError) as e:
                    summary["issues"].append(f"{fn}: {e}")
            for fn in sides:
                try:
                    sd = _open(cache, fn)
                    a = sd.get("audio_latent")
                    if a is None:
                        summary["issues"].append(f"{fn}: no audio_latent key")
                        continue
                    summary["audio_dtypes"].add(str(a.dtype))
                    nf = None
                    mj = sd.get("meta_json")
                    if mj is not None:
                        meta = json.loads(bytes(mj.tolist()).decode("utf-8"))
                        nf = meta.get("num_frames")
                        summary["audio_meta_ok"] += int(
                            ".audio_stable_audio_open.safetensors" in fn
                            and meta.get("audio_vae_id") == "stable_audio_open")
                    summary["audio_shape_ok"] += int(
                        a.ndim == 2 and a.shape[1] == 64
                        and isinstance(nf, int) and a.shape[0] == 2 * nf)
                except (OSError, KeyError, ValueError, RuntimeError) as e:
                    summary["issues"].append(f"{fn}: {e}")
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
        _readback(paths, params)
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
    for k in ("clips", "videos_cached", "sidecars", "pairs", "latent_ch48",
              "window_keys", "audio_shape_ok", "audio_meta_ok"):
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
