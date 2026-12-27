"""flux2_vae_probe suite: flux2 VAE encode/decode probe on real data.

mode=encode runs the real phase-1 latent cache pass with the flux2 VAE
(no text encoder, no transformer) under one compute precision arm and
records cache tensors, per-fixture roundtrip metrics, encode wall time
and CUDA peak memory. mode=compare pairs two encode records and reports
latent diffs.

Arms:
  fp32   unmodified fp32 encode
  bf16   conv compute under CUDA bf16 autocast; norms stay fp32
  fp16   conv compute under CUDA fp16 autocast; norms stay fp32

Records are the interface: artifacts/cache/, cache_manifest.json,
fixt.json, and concat PNGs for owner review. All fixture identifiers are
positional indices.
"""

import json
import os

from ..registry import Param, ParamError, RunPaths
from ..trainer_kit import TrainerKit, tag_metrics

_MODES = ("encode", "compare")
_ARMS = ("fp32", "bf16", "fp16")
_FIXT_SEED = 20261029

_METRICS = {
    "probe_ok": "1 when the probe wrote its structured output",
    "fixt_items": "cache files encoded or cache files compared",
    "encode_wall_s": "encode cache-pass wall time (s)",
    "encode_peak_cuda_mb": "peak CUDA allocated during encode pass (MiB)",
    "encode_peak_delta_mb": "peak CUDA allocated above post-load baseline (MiB)",
    "encode_peak_reserved_mb": "peak CUDA reserved during encode pass (MiB)",
    "decode_wall_s": "decode roundtrip wall time (s)",
    "decode_peak_cuda_mb": "peak CUDA allocated during decode pass (MiB)",
    "decode_peak_delta_mb": "peak CUDA allocated above post-encode baseline (MiB)",
    "decode_peak_reserved_mb": "peak CUDA reserved during decode pass (MiB)",
    "roundtrip_db_min": "minimum encode/decode roundtrip dB across fixtures",
    "fixt_diff_max": "compare: max abs latent diff",
    "fixt_diff_mean": "compare: mean abs latent diff",
    "fixt_diff_max_rel": "compare: max abs diff / reference abs max",
    "fixt_pixel_diff_max": "compare: max decoded pixel diff (0-255)",
    "fixt_pixel_diff_mean": "compare: mean decoded pixel diff (0-255)",
    "fixt_pixel_psnr_db": "compare: decoded pixel PSNR (dB)",
    "fixt_nonfinite": "compare: nonfinite tensor entries",
}


@tag_metrics("artifacts/fixt.json | artifacts/compare.json")
def _parse(paths: RunPaths, params):
    out = {k: None for k in _METRICS}
    out["probe_ok"] = 0
    name = "fixt.json" if params["mode"] == "encode" else "compare.json"
    path = os.path.join(paths.artifacts, name)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        out["probe_ok"] = 1
        for k in out:
            if k in data and data[k] is not None:
                out[k] = data[k]
    return out


def _precheck(params, ctx=None):
    if params["mode"] != "compare":
        return
    from ..runner import get_runs_root

    runs_root = get_runs_root()
    problems = []
    datasets = {}
    for key in ("run_a", "run_b"):
        rid = params.get(key)
        if not rid or not os.path.exists(
            os.path.join(runs_root, rid, "result.json")
        ):
            problems.append(f"{key}={rid!r}: no finished record at that run id")
            continue
        with open(os.path.join(runs_root, rid, "manifest.json")) as f:
            man = json.load(f)
        if man.get("suite") != "flux2_vae_probe":
            problems.append(
                f"{key}: suite is {man.get('suite')!r}, not flux2_vae_probe"
            )
        if (man.get("params") or {}).get("mode") != "encode":
            problems.append(f"{key}: not a mode=encode record")
        datasets[key] = (man.get("params") or {}).get("dataset")
    if datasets.get("run_a") == datasets.get("run_b"):
        problems.append(
            "compare refused: run_a and run_b share one dataset key; "
            "use separate tool dataset copies per arm"
        )
    if problems:
        raise ParamError(
            "compare precheck refused:\n  - " + "\n  - ".join(problems)
        )


def _spawn(paths, params, manifest, cfg_path, job_dir):
    import subprocess
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    argv = [
        sys.executable,
        os.path.join(here, "flux2_vae_probe_runner.py"),
        "--config", cfg_path,
        "--mode", params["mode"],
        "--artifacts", paths.artifacts,
    ]
    if params["mode"] == "encode":
        argv += ["--arm", params["arm"], "--decode-arm", params["decode"]]
        if not params.get("roundtrip", True):
            argv += ["--skip-roundtrip"]
    else:
        argv += ["--run-a", params["run_a"], "--run-b", params["run_b"]]
    return subprocess.call(argv, cwd=manifest["cwd"])


_FIXT_MARKERS = {
    "fixt_rng_pinned": r"fixt rng pinned: seed=(?P<seed>\d+)",
    "fixt_cold_reset": r"fixt cold reset: deleted=(?P<deleted>\d+)",
    "fixt_encode_complete": r"fixt encode pass complete",
    "fixt_latent_dtype": r"fixt latent dtype float32: (?P<ok>\d+)/(?P<total>\d+)",
    "fixt_roundtrip": r"fixt roundtrip dB min (?P<db>\S+)",
    "fixt_concat": r"fixt concat written: (?P<count>\d+)",
    "fixt_diff": r"fixt diff: max=(?P<max>\S+) mean=(?P<mean>\S+) rel=(?P<rel>\S+)",
    "fixt_pixel_diff": r"fixt pixel diff: max=(?P<max>\S+) mean=(?P<mean>\S+) psnr=(?P<psnr>\S+)",
    "fixt_unexplained_diff": r"fixt unexplained diff: (?P<detail>.+)",
}

_kit = TrainerKit(
    namespace="F2VAE",
    module="tools.runtool.suites.flux2_vae_probe",
    extra_params={
        "mode": Param(
            "enum",
            default="encode",
            choices=_MODES,
            desc="encode: real phase-1 latent cache pass; compare: latent diffs across two encode records",
        ),
        "arm": Param(
            "enum",
            default="fp32",
            choices=_ARMS,
            desc="encode compute precision arm",
        ),
        "run_a": Param("str", default=None, desc="compare: first encode record"),
        "run_b": Param("str", default=None, desc="compare: second encode record"),
        "roundtrip": Param(
            "bool",
            default=True,
            desc="encode: decode cache latents and write roundtrip artifacts",
        ),
        "decode": Param(
            "enum",
            default="fp32",
            choices=("fp32", "fp16"),
            desc="roundtrip decode precision arm",
        ),
    },
    extra_markers=_FIXT_MARKERS,
    extra_flags=lambda params: [
        params["arm"] if params["mode"] == "encode" else "cmp"
    ],
    parse=_parse,
    spawn_job=_spawn,
)

_kit.patchable = _kit.patchable + (
    "config.process[0].datasets[0].resolution",
)

_kit_precheck = _kit.precheck


def _precheck_hook(params, ctx=None):
    _kit_precheck(params, ctx)
    _precheck(params, ctx)


_kit.precheck = _precheck_hook

SUITE = _kit.suite(
    suite_id="flux2_vae_probe",
    variants=("v1",),
    timeout_s=30 * 60,
    retention="judged",
    desc="flux2 VAE encode/decode probe: real phase-1 cache pass per precision arm, cache artifacts, roundtrip dB, encode wall/peak memory, and record-only latent diff comparison",
)


if __name__ == "__main__":
    import sys

    sys.exit(_kit.main())
