"""runtool memory audit: per-holder GPU residency census and allocation-site
attribution for training/sampling jobs, injected into the job child process.

Activated per submission (`--mem-audit` / the tool surface flag): the runner
puts this directory on the child's PYTHONPATH and sets AITK_MEM_AUDIT=1; the
bundled sitecustomize then installs the boundary hooks. Normal runs never see
this package. Output: [mem-audit] lines in the job stdout, the full census
and attribution tables plus CUDA memory snapshots in <record>/artifacts/mem/,
and metrics.json (vram_live_gib_* per boundary) that the runner merges into
the run's metrics so expect clauses can gate on residency.

Generic boundaries come from the base classes (BaseModel.generate_images,
BaseSDTrainProcess.sample). Model-specific phases are listed in _EXTRA_HOOKS;
an entry names the importable module, the class attribute, and the method to
wrap. The convrot scratch stores are census targets for every int8-STE model.
"""
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def audit_env(paths):
    """env entries for the job child + the audit output directory."""
    out_dir = os.path.join(paths.artifacts, "mem")
    os.makedirs(out_dir, exist_ok=True)
    pp = os.environ.get("PYTHONPATH", "")
    env = {
        "PYTHONPATH": PKG_DIR + (os.pathsep + pp if pp else ""),
        "AITK_MEM_AUDIT": "1",
        "AITK_MEM_AUDIT_DIR": out_dir,
    }
    return env, out_dir


def read_metrics(out_dir):
    """Merge every per-pid metrics file the audit wrote (the child holds
    the real census; the supervisor's is empty). Empty when none."""
    import glob
    import json
    merged = {}
    for path in glob.glob(os.path.join(out_dir, "metrics_*.json")):
        try:
            with open(path) as f:
                data = json.load(f)
            for k, v in data.items():
                if isinstance(v, (int, float)) and k not in merged:
                    merged[k] = v
        except Exception:
            continue
    return {k: v for k, v in merged.items()
            if k.startswith("vram_live_gib_")}
