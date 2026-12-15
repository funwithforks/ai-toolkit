"""In-job GPU residency probe for the runtool memory audit.

Prints a per-holder census at sampling/training boundaries and attributes
every live CUDA block to its allocating python frame (allocator trace
replay). Writes <AITK_MEM_AUDIT_DIR>/census.txt, snapshots .pkl on failed
boundaries, and metrics_<pid>.json (vram_live_gib_<boundary>, *_peak) that
the runner folds into the run's metrics.

Boundaries: BaseModel.generate_images entry/exit (round), the staged-decode
phase, the H3 denoise pipeline call, and SDTrainer.hook_train_loop (marked
steps). The base-class boundaries fire for every model; the model-specific
table below adds class-phase hooks. The census walks BaseModel components
plus the trainer's optimizer/EMA/embed caches, reports the convrot forward
memos and scratch pools explicitly, and prints an UNACCOUNTED line so any
memory outside the named holders is visible. Metrics land in
metrics_<pid>.json per python process (read_metrics merges them).
"""
import atexit
import functools
import json
import os
import pickle
import time

OUT_DIR = os.environ.get("AITK_MEM_AUDIT_DIR", ".")
PREFIX = "[mem-audit]"

# module-level scratch stores to census by name: (module_path, dict_attr)
SCRATCH_STORES = (
    ("toolkit.util.convrot_quant", "_rot_share"),
    ("toolkit.util.convrot_quant", "_actq_share"),
    ("toolkit.util.convrot_quant", "_fused_share"),
    ("toolkit.util.convrot_quant", "_fused_rq_buffers"),
    ("toolkit.util.convrot_quant", "_dx_scratch"),
)

# model-specific hooks: module path -> (class attr, method, boundary tag)
EXTRA_HOOKS = {
    "extensions_built_in.diffusion_models.minimax_h3.minimax_h3":
        [("MinimaxH3Model", "decode_staged_samples", "staged_decode")],
    "extensions_built_in.diffusion_models.minimax_h3.src.pipeline":
        [("MiniMaxH3Pipeline", "__call__", "h3_denoise")],
}

_COMPONENTS = ("transformer", "unet", "model", "vae", "text_encoder",
               "network", "assistant_lora", "inference_lora", "decorator",
               "adapter", "refiner_unet", "pipeline")
_TRAINER_ATTRS = ("cached_blank_embeds", "cached_dop_class_embeds",
                  "diff_output_preservation_embeds")

_state = {"metrics": {}, "started": False, "hooks_done": set(),
          "step": 0, "file": None}


def _gb(x):
    return x / 2 ** 30


def _write(kind, text):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, kind), "a") as f:
            f.write(text + "\n")
    except Exception:
        pass


def _log(line):
    print(f"{PREFIX} {line}", flush=True)
    _write("census.txt", line)


def _tensor_bytes(obj, seen=None):
    import torch
    if seen is None:
        seen = set()
    total = 0
    if torch.is_tensor(obj):
        if obj.is_cuda and id(obj) not in seen:
            seen.add(id(obj))
            total += obj.numel() * obj.element_size()
    elif isinstance(obj, dict):
        for v in obj.values():
            total += _tensor_bytes(v, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            total += _tensor_bytes(v, seen)
    return total


def _module_bytes(mod, seen):
    if mod is None or not hasattr(mod, "named_parameters"):
        return 0
    total = 0
    try:
        for p in mod.parameters():
            if p.is_cuda and id(p) not in seen:
                seen.add(id(p))
                total += p.numel() * p.element_size()
        for b in mod.buffers():
            if b.is_cuda and id(b) not in seen:
                seen.add(id(b))
                total += b.numel() * b.element_size()
    except Exception:
        pass
    return total


def report(tag, process=None, model=None):
    import torch
    if not torch.cuda.is_available():
        return
    total = torch.cuda.memory_allocated()
    _log(f"=== {tag}: alloc={_gb(total):.2f}GiB "
         f"reserved={_gb(torch.cuda.memory_reserved()):.2f}GiB")
    mkey = "vram_live_gib_" + tag.split()[0].replace("/", "_")
    _state["metrics"][mkey] = round(_gb(total), 3)
    _state["metrics"][mkey + "_peak"] = round(
        max(_gb(total), _state["metrics"].get(mkey + "_peak", 0.0)), 3)
    acct = 0
    seen = set()
    if model is not None:
        for name in _COMPONENTS:
            b = _module_bytes(getattr(model, name, None), seen)
            if b:
                acct += b
                _log(f"    {name:18s} {_gb(b):7.3f} GiB")
        cache = getattr(model, "sample_prompts_cache", None)
        if cache:
            b = sum(_tensor_bytes(e) for e in cache)
            if b:
                acct += b
                _log(f"    sample_prompts     {_gb(b):7.3f} GiB")
    if process is not None:
        opt = getattr(process, "optimizer", None)
        if opt is not None:
            b = _tensor_bytes(getattr(opt, "state", {}))
            for group in getattr(opt, "param_groups", []):
                b += _tensor_bytes({k: v for k, v in group.items()
                                    if k != "params"})
                for p in group.get("params", []):
                    g = getattr(p, "grad", None)
                    if g is not None and g.is_cuda:
                        b += g.numel() * g.element_size()
            acct += b
            _log(f"    optimizer+grads    {_gb(b):7.3f} GiB")
        ema = getattr(process, "ema", None)
        if ema is not None:
            b = _tensor_bytes(getattr(ema, "shadow_params", None))
            if b:
                acct += b
                _log(f"    ema shadow         {_gb(b):7.3f} GiB")
        for name in _TRAINER_ATTRS:
            b = _tensor_bytes(getattr(process, name, None))
            if b:
                acct += b
                _log(f"    {name:18s} {_gb(b):7.3f} GiB")
    for mod_name, attr in SCRATCH_STORES:
        try:
            store = getattr(__import__(mod_name, fromlist=[attr]), attr)
        except Exception:
            continue
        b = _tensor_bytes(store)
        acct += b
        if b or "convrot" in mod_name:
            _log(f"    {mod_name.rsplit('.', 1)[-1]}.{attr:18s} "
                 f"{_gb(b):7.3f} GiB ({len(store)} entries)")
    _log(f"    UNACCOUNTED        "
         f"{_gb(max(0.0, total - acct)):.3f} GiB")


def start_history():
    import torch
    if _state["started"]:
        return
    _state["started"] = True
    try:
        torch.cuda.memory._record_memory_history(max_entries=400000)
    except Exception as e:
        _log(f"history recording failed: {e}")


def _live_from_traces(snap):
    live = {}
    for dev, trace in enumerate(snap.get("device_traces") or []):
        for e in trace or []:
            act = e.get("action")
            key = (dev, e.get("addr"))
            if act == "alloc":
                live[key] = e
            elif act in ("free_completed", "free_requested"):
                live.pop(key, None)
    return live.values()


def _site(blk):
    for f in reversed(blk.get("frames") or []):
        fn = f.get("filename", "")
        if fn.endswith(".py") and "site-packages" not in fn \
                and os.sep + "torch" + os.sep not in fn:
            return (f"{os.path.basename(fn)}:{f.get('line')}:"
                    f"{f.get('name')}")
    return "(no-python-frame)"


def attribute(tag, min_gib=0.2):
    """Print live blocks grouped by (size, allocating site), largest first."""
    import torch
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception as e:
        _log(f"snapshot failed: {e}")
        return
    g = {}
    for blk in _live_from_traces(snap):
        k = (blk.get("size", 0), _site(blk))
        g[k] = g.get(k, 0) + 1
    _log(f"live-by-site @{tag}:")
    shown = 0
    for (size, st), cnt in sorted(g.items(), key=lambda kv: -kv[0][0] * kv[1]):
        if size * cnt < min_gib * 2 ** 30:
            break
        _log(f"    {_gb(size * cnt):6.3f} GiB ({_gb(size):6.3f} GiB "
             f"x{cnt}) {st}")
        shown += 1
        if shown >= 24:
            break


def dump_snapshot(tag):
    import torch
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f"snap_{tag}_{int(time.time())}.pkl")
        with open(path, "wb") as f:
            pickle.dump(torch.cuda.memory._snapshot(), f)
        _log(f"snapshot: {path}")
    except Exception as e:
        _log(f"snapshot write failed: {e}")


def _flush_metrics():
    """Per-pid file: the audit env reaches both the harness supervisor and
    the job child, and an empty supervisor flush must never clobber the
    child's real census (read_metrics merges the set)."""
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, f"metrics_{os.getpid()}.json"),
                  "w") as f:
            json.dump(_state["metrics"], f, indent=1, sort_keys=True)
    except Exception:
        pass


def _wrap(name, factory):
    if name in _state["hooks_done"]:
        return True
    made = factory()
    if made:
        _state["hooks_done"].add(name)
    return made


def _hook_generate_images(mod):
    cls = getattr(mod, "BaseModel", None)
    if cls is None or not hasattr(cls, "generate_images"):
        return False
    orig = cls.generate_images

    @functools.wraps(orig)
    def gen(self, image_configs, *a, **k):
        proc = getattr(self, "process", None)
        report(f"round_entry n={len(image_configs)}", proc, self)
        start_history()
        try:
            return orig(self, image_configs, *a, **k)
        except Exception:
            report("round_exception", proc, self)
            attribute("round_exception")
            dump_snapshot("round_exception")
            raise
    cls.generate_images = gen
    return True


def _hook_sample(mod):
    cls = getattr(mod, "BaseSDTrainProcess", None)
    if cls is None or not hasattr(cls, "sample"):
        return False
    orig = cls.sample

    @functools.wraps(orig)
    def samp(self, *a, **k):
        report("sample_enter", self, getattr(self, "sd", None))
        attribute("sample_enter")
        return orig(self, *a, **k)
    cls.sample = samp
    return True


def _hook_train_loop(mod):
    cls = getattr(mod, "SDTrainer", None)
    if cls is None or not hasattr(cls, "hook_train_loop"):
        return False
    orig = cls.hook_train_loop

    @functools.wraps(orig)
    def loop(self, batch):
        out = orig(self, batch)
        _state["step"] += 1
        if _state["step"] <= 3 or _state["step"] % 25 == 0:
            report(f"train_step {_state['step']}", self,
                   getattr(self, "sd", None))
        return out
    cls.hook_train_loop = loop
    return True


def _make_method_hook(cls, meth, tag):
    orig = getattr(cls, meth)

    @functools.wraps(orig)
    def wrapper(self, *a, **k):
        n = len(a[0]) if a and isinstance(a[0], (list, tuple)) else "?"
        label = f"{tag} n={n}"
        report(label, None, getattr(self, "model", self))
        attribute(label)
        try:
            return orig(self, *a, **k)
        except Exception:
            dump_snapshot(tag)
            raise
    setattr(cls, meth, wrapper)


_BASE_TARGETS = {
    "toolkit.models.base_model": _hook_generate_images,
    "jobs.process.BaseSDTrainProcess": _hook_sample,
    "extensions_built_in.sd_trainer.SDTrainer": _hook_train_loop,
}


def _wrap_extra(mod, entries):
    done = True
    for cls_name, meth, tag in entries:
        cls = getattr(mod, cls_name, None)
        if cls is None or not hasattr(cls, meth):
            done = False
            continue
        hook = f"extra:{cls_name}.{meth}"
        if hook in _state["hooks_done"]:
            continue
        _make_method_hook(cls, meth, tag)
        _state["hooks_done"].add(hook)
    return done


def activate():
    import builtins
    import sys
    import importlib._bootstrap as _b
    real_import = builtins.__import__
    pending = set(_BASE_TARGETS) | set(EXTRA_HOOKS)

    def full_name(name, globals, level):
        if level and level > 0 and globals is not None:
            pkg = globals.get("__package__") or ""
            if level > 1 and pkg:
                pkg = pkg.rsplit(".", level - 1)[0]
            return f"{pkg}.{name}" if name else pkg
        return name

    def maybe_wrap(full):
        if full in pending:
            mod = sys.modules.get(full)
            if mod is None:
                return
            try:
                if full in _BASE_TARGETS:
                    if _wrap(full, lambda: _BASE_TARGETS[full](mod)):
                        pending.discard(full)
                else:
                    if _wrap_extra(mod, EXTRA_HOOKS[full]):
                        pending.discard(full)
            except Exception as e:
                print(f"{PREFIX} wrap {full} failed: {e}", flush=True)
                pending.discard(full)

    def hooked(name, globals=None, locals=None, fromlist=(), level=0):
        mod = real_import(name, globals, locals, fromlist, level)
        maybe_wrap(full_name(name, globals, level))
        return mod

    builtins.__import__ = hooked

    # the extension loader reaches modules through importlib directly;
    # observe module execution so those imports are seen as well
    orig_exec = _b._exec

    def exec_hooked(module):
        orig_exec(module)
        try:
            maybe_wrap(getattr(module, "__name__", ""))
        except Exception as e:
            print(f"{PREFIX} exec hook failed: {e}", flush=True)
    _b._exec = exec_hooked

    atexit.register(_flush_metrics)
