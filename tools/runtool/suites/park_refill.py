"""park_refill suite: acceptance measurement for the park/refill rail
(toolkit/memory_management/park.py, MemoryManager.park / .refill).

Not a training run. A real quantized v2 module is loaded from its local
resolved comfy checkpoint through the normal single-file quantized rail
(OstrisModelMixin.load_from_state_dict: the comfy_quant importer attaches
the convrot8/int8 buffers), then the rail is exercised on it:

  1. every parameter and buffer is hashed (sha256 over raw bytes) BEFORE
     the first park;
  2. MemoryManager.park / MemoryManager.refill run ``cycles`` times
     (repeat cycles are the leak/fragmentation gate: pinned host and
     allocator state must not accumulate);
  3. after the final refill every hash must match pre-park BITWISE --
     any mismatch prints park_refill hash mismatch rows and fails the run;
  4. module identity must survive (same module objects, same classes, same
     quantized-layer count), and one forward pass through the refilled
     module must complete finite;
  5. float survivors keep their identity: every float parameter park()
     left in place (outside the parked manifest) must be the SAME
     Parameter object after the final refill -- id(param) pre-park vs
     post-refill -- so optimizer/EMA references to it stay live;
  6. a CPU-side fixture in the survivor scenario exercises the refill
     survivor relocation with the fixed semantics (park._move_survivors):
     an index-free refill target with survivors already on it must move
     nothing and preserve every survivor Parameter object (the churn
     probe), a deliberately moved-away float resident must be relocated
     with its object intact, a non-float resident must stay
     policy-owned, and park must refuse a trainable parameter outside
     the ignore set by name;
  7. a CPU-side renamed-key fixture proves refill's converted view: a tiny
     module whose checkpoint keys use a different layout than its module
     parameter names (the class's rename-only convert_state_dict_on_load is
     the only bridge, the wan experts' comfy-original-file shape), with a
     real comfy int8 group under a renamed prefix. park->refill must restore
     every member bitwise, re-attach the quantized storages through the
     marker group, and keep the residents' objects.

Content verification is the suite's job, not the rail's: refill loads the
recorded file through the ordinary load rail (WeightSource + stream_assign),
the manifest check is presence/shape/dtype, and the bitwise hash comparison
in item 3 is what proves the restore; a half-loaded refill raises in the rail.

The checkpoint comes from the class's comfy candidates door, local-only:
this suite never downloads. Park/refill wall-clock times land in metrics
and the per-cycle detail in artifacts/park_refill.json.
"""

import argparse
import hashlib
import json
import os
import sys
import time

from ..registry import Param, RunPaths, Suite


def _params():
    return {
        # the trained-identity int8 convrot v2 module (SingleStreamDiT):
        # a real pre-quantized comfy checkpoint loads via the comfy_quant
        # importer, the exact storage the rail must restore bitwise
        "model": Param("enum", default="krea2", choices=("krea2",)),
        "checkpoint": Param(
            "str", default="",
            desc="explicit local safetensors file; empty resolves the "
                 "class's comfy candidates locally (never downloads)",
        ),
        "cycles": Param(
            "int", default=2, min=1, max=5,
            desc="park/refill cycles; the repeat gate for pinned-memory "
                 "and allocator leaks",
        ),
        "seed": Param("int", default=42, min=0, max=2**31 - 1),
        "txtlen": Param("int", default=64, min=8, max=1024),
        "latent_side": Param(
            "int", default=32, min=8, max=128,
            desc="square latent side (latent pixels) for the forward pass",
        ),
    }


METRICS = {
    "load_s": "wall seconds for the real checkpoint load",
    "park_s": "wall seconds, mean over park calls",
    "refill_s": "wall seconds, mean over refill calls",
    "park_tensors": "tensors meta'ed by the first park",
    "park_mb": "MB meta'ed by the first park",
    "refill_tensors": "tensors restored by the first refill",
    "vram_after_park_gb": "cuda allocated GB after the first park",
    "quant_layers": "OstrisLinear layers present (pre-park == post-refill)",
    "hash_tensors": "parameters+buffers hashed pre-park and post-refill",
    "hash_mismatches": "tensors whose pre/post hash differs (0 = bitwise)",
    "forward_ok": "1 if the post-refill forward completed finite, else 0",
    "survivor_scenario_ok": (
        "1 if the CPU-side survivor-move/guard scenario passed"
    ),
    "survivor_churns": "non-parked survivors whose object was replaced (0 = stable)",
    "renamed_scenario_ok": (
        "1 if the CPU-side renamed-key fixture passed (checkpoint layout != "
        "module layout: renamed float members and a comfy int8 group under a "
        "renamed prefix refill bitwise through the converted view)"
    ),
}

MARKERS = {
    "park_parked": r"\[park\] \S+: parked (?P<count>\d+) tensors",
    "refill_streamed": r"\[refill\] \S+: streamed (?P<count>\d+) parked tensors",
    # present only when refill relocated non-parked float survivors
    # (a host-side-load park origin); a GPU-origin park already has them
    # on the compute device and the folded refill line omits the tail.
    # The tail rides on the streamed line: "; aligned N non-parked
    # survivors to DEV (X MB)".
    "survivors_moved": (
        r"\[refill\] \S+: .*; aligned (?P<count>\d+) non-parked survivors "
        r"to \S+ \((?P<mb>[\d.]+) MB\)"
    ),
    "hashes_bitwise": r"park_refill hashes bitwise: (?P<matched>\d+)/(?P<total>\d+)",
    # presence is a FAIL: named mismatch rows carry the tensor names
    "hash_mismatch": r"park_refill hash mismatch: (?P<detail>.+)",
    "identity_ok": (
        r"park_refill identity ok: (?P<modules>\d+) modules, "
        r"(?P<quant>\d+) quantized layers"
    ),
    "forward_ok": r"park_refill forward ok: out=\((?P<shape>[^)]+)\)",
    # presence is a FAIL: named rows are survivors whose Parameter/buffer
    # object was replaced across park/refill (device-compare churn on the
    # index-free cuda target -- the objects optimizer/EMA state references)
    "survivor_churn": r"park_refill survivor churn: (?P<detail>.+)",
    # the CPU-side survivor scenario's verdict line (see _survivor_scenario):
    # moved = survivors the mover relocated in the deliberately-moved-away
    # cycle, churn_moved = survivors moved on the index-free-target cycle
    # (must be 0), identity = Parameter-object preservation, guard = the
    # trainable-parameter park guard
    "survivor_scenario_ok": (
        r"park_refill survivor scenario ok: moved=(?P<moved>\d+) "
        r"churn_moved=(?P<churn>\d+) identity=(?P<identity>[a-z]+) "
        r"guard=(?P<guard>[a-z]+)"
    ),
    # presence is a FAIL: rows carry the failed assertion
    "survivor_scenario_fail": (
        r"park_refill survivor scenario FAIL: (?P<detail>.+)"
    ),
    # the CPU-side renamed-key fixture's verdict line (see
    # _renamed_key_scenario): the checkpoint keys name no module member and
    # the class's convert_state_dict_on_load is the only bridge; parked /
    # restored are the manifest member counts, hashed the pre/post bitwise
    # count, identity the resident Parameter objects
    "renamed_scenario_ok": (
        r"park_refill renamed-key scenario ok: parked=(?P<parked>\d+) "
        r"restored=(?P<restored>\d+) hashed=(?P<hashed>\d+) "
        r"identity=(?P<identity>[a-z]+)"
    ),
    # presence is a FAIL: rows carry the failed assertion
    "renamed_scenario_fail": (
        r"park_refill renamed-key scenario FAIL: (?P<detail>.+)"
    ),
}


# --------------------------------------------------------------- model registry

def _load_krea2(device, p, torch):
    from extensions_built_in.diffusion_models.krea2.krea2 import (
        KREA2_MMDIT_CONFIG,
    )
    from extensions_built_in.diffusion_models.krea2.src.mmdit import (
        SingleMMDiTConfig,
        SingleStreamDiT,
    )
    from toolkit.util.weight_source import WeightSource

    ckpt = p.get("checkpoint") or ""
    if ckpt:
        if not os.path.isfile(ckpt):
            raise SystemExit(f"park_refill: checkpoint {ckpt!r} does not exist")
        dit_path = ckpt
    else:
        dit_path = SingleStreamDiT.resolve_comfy_weights(
            "Comfy-Org/Krea-2", local_only=True
        )
        if dit_path is None:
            raise SystemExit(
                "park_refill: no local krea2 comfy checkpoint under "
                "MODELS_PATH; this suite never downloads"
            )
    print(f"park_refill source: {dit_path}", flush=True)
    state_dict = WeightSource.open(dit_path).materialize(device)
    model = SingleStreamDiT.load_from_state_dict(
        state_dict,
        torch.bfloat16,
        config=SingleMMDiTConfig(**KREA2_MMDIT_CONFIG),
    )
    del state_dict
    return model, dit_path


def _forward_krea2(model, device, p, torch):
    from extensions_built_in.diffusion_models.krea2.src.pipeline import prepare

    cfg = model.config
    g = torch.Generator(device="cpu")
    g.manual_seed(p["seed"])
    latents = torch.randn(
        1, cfg.channels, p["latent_side"], p["latent_side"], generator=g
    ).to(device, torch.bfloat16)
    context = torch.randn(
        1, p["txtlen"], cfg.txtlayers, cfg.txtdim, generator=g
    ).to(device, torch.bfloat16)
    t = torch.full((1,), 0.5).to(device, torch.bfloat16)
    txtmask = torch.ones(1, p["txtlen"], dtype=torch.long)
    img_tokens, pos, mask = prepare(latents, p["txtlen"], cfg.patch, txtmask)
    with torch.no_grad():
        out = model(img=img_tokens, context=context, t=t, pos=pos, mask=mask)
    return out


_MODELS = {
    "krea2": {
        "load": _load_krea2,
        "forward": _forward_krea2,
        "reason_park": "park_refill suite: idle expert simulation",
        "reason_refill": "park_refill suite: expert activation",
    },
}


# --------------------------------------------------------------- graders

def _hash_module(module):
    """sha256 over the raw bytes of every parameter and buffer, walked
    through _parameters/_buffers directly (OstrisLinear.weight is a property
    that dequantizes on access -- never touched)."""
    hashes = {}
    for mod_name, sub in module.named_modules():
        for pname, param in sub._parameters.items():
            if param is None or param.is_meta:
                continue
            hashes[f"{mod_name}.{pname}"] = _hash_tensor(param)
        for bname, buf in sub._buffers.items():
            if buf is None or buf.is_meta:
                continue
            hashes[f"{mod_name}.{bname}"] = _hash_tensor(buf)
    return hashes


def _hash_tensor(tensor):
    import torch

    flat = tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def _identity_snapshot(module):
    snap = {}
    for mod_name, sub in module.named_modules():
        snap[mod_name] = (id(sub), type(sub).__name__)
    return snap


def _count_quantized(module):
    return sum(
        1 for m in module.modules() if getattr(m, "is_ostris_quantized", False)
    )


# --------------------------------------------------------------- survivor scenario

def _survivor_scenario(torch, paths):
    """CPU-side acceptance of refill's survivor relocation and park's
    trainable guard, on a fixture module (no checkpoint needed). Checks the
    FIXED semantics of park._move_survivors:

      1. host-origin, no churn: fixture built on cpu, refill target the
         index-free torch.device("cpu"), every survivor already on cpu ->
         the move prints nothing and every survivor keeps its object id
         (an unresolved device compare read torch.device("cuda") as unequal
         to the survivors' cuda:0 and churned every survivor into a fresh
         Parameter);
      2. moved-away resident: after park one float resident is deliberately
         relocated off the target (the host-origin fault: survivor kept the
         load device while weights stream to the target); refill must
         relocate exactly that resident, keep its Parameter OBJECT (the
         mover's param.data path -- an optimizer/EMA reference survives),
         and leave the int8 resident on the foreign device (quant storages
         are backend policy, float-only move);
      3. guard: a fixture whose fc.weight/bias are trainable outside the
         ignore set must make park() raise, naming them; a trainable
         parameter under a get_offload_ignore_modules() entry parks clean;

    The fixture's rail prints are captured so the run log keeps the krea2
    markers pristine; the scenario asserts on the captured text and prints
    one verdict line. Returns 1 on pass, 0 on fail (rows printed).
    """
    import contextlib
    import io
    import re

    from safetensors.torch import save_file

    from toolkit.memory_management import MemoryManager
    from toolkit.memory_management.manager_modules import _move_own_param

    os.makedirs(paths.artifacts, exist_ok=True)
    fails = []

    class Fixture(torch.nn.Module):
        def __init__(self, trainable_fc=False):
            super().__init__()
            self.fc = torch.nn.Linear(8, 4)
            for prm in self.fc.parameters():
                prm.requires_grad_(trainable_fc)
            self.scale_shift_table = torch.nn.Parameter(
                torch.randn(1, 4), requires_grad=False
            )
            self.register_buffer("freqs", torch.randn(8, 2))
            self.register_buffer(
                "qstorage",
                torch.randint(-128, 127, (8, 2), dtype=torch.int8),
            )
            # trainable under an ignore-set entry: parks clean, stays put
            self.adapter = torch.nn.Linear(4, 4)

        def get_offload_ignore_modules(self):
            return [self.adapter]

    fixture = Fixture()
    src_path = os.path.join(paths.artifacts, "survivor_fixture.safetensors")
    save_file(
        {
            "fc.weight": fixture.fc.weight.detach().clone(),
            "fc.bias": fixture.fc.bias.detach().clone(),
        },
        src_path,
    )

    def _rail(fn, *args, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    def _survivor_ids(mod):
        # the parked set (fc.*) is re-assigned by the load rail -- object
        # identity is only promised for the residents park() left in place
        keep = ("scale_shift_table", "freqs", "qstorage", "adapter.")
        ids = {}
        for n, p in mod.named_parameters():
            if any(k in n for k in keep):
                ids[n] = id(p)
        for n, b in mod.named_buffers():
            if any(k in n for k in keep):
                ids[n] = id(b)
        return ids

    from toolkit.memory_management.park import _resolved_device

    target = torch.device("cpu")
    # foreign compares against tensor .device reads, so it must be the
    # concrete indexed device (the rail's own resolver): torch.device("cuda")
    # == torch.device("cuda:0") is False, and an unresolved compare fails
    # the setup and policy assertions no matter what the movers did
    foreign = _resolved_device(torch.device("cuda"))

    # -- cycle 1: survivors already on the index-free target: nothing moves
    ids_pre = _survivor_ids(fixture)
    out = _rail(
        MemoryManager.park, fixture, "survivor scenario: idle", source=src_path
    )
    if "parked 2 tensors" not in out:
        fails.append(f"first park meta'ed the wrong set: {out!r}")
    out = _rail(
        MemoryManager.refill,
        fixture,
        "survivor scenario: activate",
        source=src_path,
        device=target,
    )
    churn = re.search(r"aligned (\d+) non-parked survivors", out)
    if churn is not None:
        fails.append(f"index-free target churned {churn.group(1)} survivors: {out!r}")
    churn_moved = int(churn.group(1)) if churn else 0
    ids_post = _survivor_ids(fixture)
    orphaned = sorted(n for n, i in ids_pre.items() if ids_post.get(n) != i)
    if orphaned:
        fails.append(f"survivor objects replaced on a no-op move: {orphaned}")

    # -- cycle 2: one float resident deliberately off the target
    out = _rail(
        MemoryManager.park, fixture, "survivor scenario: idle 2", source=src_path
    )
    with torch.no_grad():
        _move_own_param(fixture, "scale_shift_table", fixture.scale_shift_table, foreign)
        fixture._buffers["qstorage"] = fixture._buffers["qstorage"].to(foreign)
    if fixture.scale_shift_table.device != foreign:
        fails.append("scenario setup could not place the resident on the foreign device")
    table_id = id(fixture.scale_shift_table)
    out = _rail(
        MemoryManager.refill,
        fixture,
        "survivor scenario: activate 2",
        source=src_path,
        device=target,
    )
    moved = re.search(r"aligned (\d+) non-parked survivors", out)
    if moved is None:
        fails.append(f"moved-away resident was not relocated: {out!r}")
        moved_count = -1
    else:
        moved_count = int(moved.group(1))
        if moved_count != 1:
            fails.append(f"expected exactly 1 relocated survivor, got {moved_count}")
    if moved_count == 1:
        if id(fixture.scale_shift_table) != table_id:
            fails.append("relocated survivor lost its Parameter object")
        if fixture.scale_shift_table.device != target:
            fails.append("relocated survivor did not land on the refill device")
        if fixture._buffers["qstorage"].device != foreign:
            fails.append("float-only policy violated: the int8 resident was moved")

    # -- guard: trainable parameter outside the ignore set raises, naming it
    bad = Fixture(trainable_fc=True)
    try:
        _rail(
            MemoryManager.park, bad, "survivor scenario: guard", source=src_path
        )
        fails.append("park accepted trainable fc.weight/fc.bias")
    except ValueError as exc:
        if "fc.weight" not in str(exc) or "fc.bias" not in str(exc):
            fails.append(f"guard raise does not name the trainable parameters: {exc}")

    if fails:
        for row in fails[:8]:
            print(f"park_refill survivor scenario FAIL: {row}", flush=True)
        return 0
    print(
        f"park_refill survivor scenario ok: moved={moved_count} "
        f"churn_moved={churn_moved} identity=kept guard=raised",
        flush=True,
    )
    return 1


# --------------------------------------------------------------- renamed-key scenario

def _renamed_key_scenario(torch, paths):
    """CPU-side acceptance of refill's converted view: a fixture whose
    checkpoint keys use a DIFFERENT layout than its module parameter names
    -- the shape of the wan22 dual-expert swap, where the comfy file keys
    (original layout) name no module member and the class's
    convert_state_dict_on_load is the only bridge between them.

      1. renamed float members (file 'stem.*' -> module 'core.*') must
         refill from the file and come back bitwise against the hashes
         taken before park -- pre-fix they matched no manifest member,
         dropped out of the plan, and stayed on their meta placeholder;
      2. the comfy int8 group (file 'layer.{weight,weight_scale,comfy_quant,
         bias}' -> module 'proj.*', attached through the real
         import_comfy_quantized_layers rail) must enter the plan under its
         CONVERTED keys so stream_assign's marker loop re-attaches the
         backend storages park() meta'ed (cr8_qdata/cr8_scales): group
         ownership tests module names, one view with the manifest and the
         ignore filter;
      3. residents keep their objects: the frozen scale_shift_table and the
         get_offload_ignore_modules() adapter subtree survive every park/
         refill with their Parameter identity, and the file keys that name
         them ('head' style extras) are dropped, never assigned onto them;

    The fixture's rail prints are captured so the run log keeps the krea2
    markers pristine; the scenario asserts on the captured text and prints
    one verdict line. Returns 1 on pass, 0 on fail (rows printed).
    """
    import contextlib
    import io
    import json
    import re

    from safetensors.torch import save_file

    from toolkit.memory_management import MemoryManager
    from toolkit.util.comfy_quant_import import import_comfy_quantized_layers

    os.makedirs(paths.artifacts, exist_ok=True)
    fails = []

    class RenamedFixture(torch.nn.Module):
        # module members 'proj.*' (int8, attached by the comfy importer) and
        # 'core.*' (float) against checkpoint keys 'layer.*'/'stem.*': the
        # rename-only class converter is the only bridge, exactly the
        # comfy-original-file / diffusers-module split of the wan experts.
        _RENAMES = (("layer.", "proj."), ("stem.", "core."))

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 8)
            self.core = torch.nn.Linear(8, 4)
            self.scale_shift_table = torch.nn.Parameter(
                torch.randn(1, 4), requires_grad=False
            )
            self.adapter = torch.nn.Linear(4, 4)
            self.requires_grad_(False)

        def get_offload_ignore_modules(self):
            return [self.adapter]

        @classmethod
        def convert_state_dict_on_load(cls, state_dict):
            converted = {}
            for key, value in state_dict.items():
                for src, dst in cls._RENAMES:
                    key = key.replace(src, dst)
                converted[key] = value
            return converted

    def _rail(fn, *args, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    fixture = RenamedFixture()
    g = torch.Generator(device="cpu")
    g.manual_seed(42)
    blob = json.dumps({"format": "int8_tensorwise"}).encode()
    file_sd = {
        "layer.weight": torch.randint(
            -128, 127, (16, 8), dtype=torch.int8, generator=g
        ),
        "layer.weight_scale": torch.rand(16, generator=g),
        "layer.comfy_quant": torch.tensor(list(blob), dtype=torch.uint8),
        "layer.bias": torch.randn(16, generator=g),
        "stem.weight": torch.randn(4, 8, generator=g),
        "stem.bias": torch.randn(4, generator=g),
    }
    src_path = os.path.join(paths.artifacts, "renamed_fixture.safetensors")
    save_file(file_sd, src_path)

    # the sanctioned single-file marker branch (OstrisModelMixin
    # .load_from_state_dict): convert the state dict, import the quantized
    # groups, assign the rest -- the fixture enters the rail the way a real
    # comfy checkpoint enters its module
    converted_sd = RenamedFixture.convert_state_dict_on_load(
        {k: v.clone() for k, v in file_sd.items()}
    )
    remaining, num_attached = import_comfy_quantized_layers(
        fixture, converted_sd, orig_dtype=torch.float32
    )
    # strict=False mirrors _load_state_dict_with_quantized (the importer
    # consumed the group keys and the residents are not in the file); the
    # renamed float members must have ridden along as plain keys
    if {"core.weight", "core.bias"} - set(remaining):
        fails.append(f"converted float keys did not survive the import: {sorted(remaining)}")
    fixture.load_state_dict(remaining, assign=True, strict=False)
    if num_attached != 1:
        fails.append(f"fixture int8 attach expected 1 layer, got {num_attached}")
    quant_pre = _count_quantized(fixture)

    hashes_pre = _hash_module(fixture)
    keep = ("scale_shift_table", "adapter.")
    ids_pre = {
        n: id(t)
        for n, t in list(fixture.named_parameters()) + list(fixture.named_buffers())
        if any(k in n for k in keep)
    }

    def _park(reason):
        return _rail(
            MemoryManager.park, fixture, f"renamed-key scenario: {reason}",
            source=src_path,
        )

    def _refill(reason):
        return _rail(
            MemoryManager.refill, fixture, f"renamed-key scenario: {reason}",
            source=src_path, device=torch.device("cpu"), orig_dtype=torch.float32,
        )

    # -- legs 1-3: park, refill, everything back bitwise and by object
    parked = restored = 0
    try:
        out = _park("idle")
        parked = int(re.search(r"parked (\d+) tensors", out).group(1))
        out = _refill("activate")
        restored = int(re.search(r"streamed (\d+) parked tensors", out).group(1))
        churn = re.search(r"aligned (\d+) non-parked survivors", out)
        if churn is not None:
            fails.append(f"index-free cpu target churned {churn.group(1)} survivors")
    except Exception as exc:  # noqa: BLE001 - a raise is a failed row, the run continues
        fails.append(f"renamed-layout park/refill raised: {type(exc).__name__}: {exc}")
    hashes_post = _hash_module(fixture)
    mismatched = sorted(
        n for n, digest in hashes_pre.items() if hashes_post.get(n) != digest
    )
    if mismatched:
        fails.append(f"renamed-layout refill bytes differ: {mismatched[:6]}")
    still_meta = [
        n for n, t in list(fixture.named_parameters()) + list(fixture.named_buffers())
        if t is not None and t.is_meta
    ]
    if still_meta:
        fails.append(f"renamed-layout refill left members on meta: {still_meta[:6]}")
    if restored != parked or parked == 0:
        fails.append(f"restored {restored} != parked {parked}")
    expected = {"core.weight", "core.bias", "proj.bias",
                "proj.cr8_qdata", "proj.cr8_scales"}
    missing = sorted(expected - set(hashes_pre))
    if missing:
        fails.append(f"fixture parked set incomplete: {missing}")
    ids_post = {
        n: id(t)
        for n, t in list(fixture.named_parameters()) + list(fixture.named_buffers())
        if any(k in n for k in keep)
    }
    orphaned = sorted(n for n, i in ids_pre.items() if ids_post.get(n) != i)
    if orphaned:
        fails.append(f"resident objects replaced across refill: {orphaned}")
    if _count_quantized(fixture) != quant_pre:
        fails.append("quantized layer count changed across refill")

    if fails:
        for row in fails[:8]:
            print(f"park_refill renamed-key scenario FAIL: {row}", flush=True)
        return 0
    print(
        f"park_refill renamed-key scenario ok: parked={parked} "
        f"restored={restored} hashed={len(hashes_pre)} identity=kept",
        flush=True,
    )
    return 1


# --------------------------------------------------------------- harness

def _run(paths: RunPaths, manifest):
    import torch

    p = manifest["params"]
    if not torch.cuda.is_available():
        raise SystemExit("park_refill requires a GPU")
    torch.manual_seed(p["seed"])
    device = torch.device("cuda")
    builder = _MODELS[p["model"]]

    t0 = time.perf_counter()
    model, source = builder["load"](device, p, torch)
    load_s = time.perf_counter() - t0
    print(f"[load-timing] park_refill: real load {load_s:.1f}s", flush=True)

    from toolkit.memory_management import MemoryManager

    hashes_pre = _hash_module(model)
    identity_pre = _identity_snapshot(model)
    quant_pre = _count_quantized(model)
    vram_pre = torch.cuda.memory_allocated() / 1e9
    print(
        f"park_refill pre-park: {len(hashes_pre)} tensors hashed, "
        f"{quant_pre} quantized layers, {vram_pre:.1f} GB allocated",
        flush=True,
    )

    park_times, refill_times = [], []
    first_park = None
    # churn probe: the suite refills to the index-free torch.device("cuda"),
    # the index-free-target case on the real model -- the non-parked
    # survivors must keep their objects (an unresolved device compare read
    # torch.device("cuda") as unequal to the survivors' cuda:0 and churned
    # every survivor into a fresh Parameter)
    survivor_ids_pre = {}
    # park's contract is frozen checkpoint-backed weights: the rail guard
    # in park_module raises on any trainable parameter outside the ignore
    # set (a trainable param is not restorable from the checkpoint file).
    # The trainer-side path freezes base params before parking; the loaded
    # module must enter the rail in that same state -- first.weight/bias
    # and the per-block norm .scale params are checkpoint-backed here.
    model.requires_grad_(False)
    for cycle in range(p["cycles"]):
        t0 = time.perf_counter()
        parked = MemoryManager.park(
            model, builder["reason_park"], source=source
        )
        torch.cuda.synchronize()
        park_times.append(time.perf_counter() - t0)
        if cycle == 0:
            parked_keys = set(
                getattr(model, "_aitk_park_manifest", {}).get("tensors", {})
            )
            survivor_ids_pre = {
                n: id(t)
                for n, t in list(model.named_parameters())
                + list(model.named_buffers())
                if n not in parked_keys
            }
            park_mb = 0.0
            for rec in getattr(model, "_aitk_park_manifest", {}).get(
                "tensors", {}
            ).values():
                numel = 1
                for dim in rec["shape"]:
                    numel *= dim
                park_mb += numel * torch.empty(0, dtype=rec["dtype"]).element_size()
            first_park = {
                "park_tensors": parked,
                "park_mb": round(park_mb / 1e6, 1),
                "vram_after_park_gb": torch.cuda.memory_allocated() / 1e9,
            }
        t0 = time.perf_counter()
        restored = MemoryManager.refill(
            model, builder["reason_refill"], source=source, device=device
        )
        torch.cuda.synchronize()
        refill_times.append(time.perf_counter() - t0)
        if cycle == 0:
            first_park["refill_tensors"] = restored

    hashes_post = _hash_module(model)
    mismatches = []
    for key, digest in hashes_pre.items():
        if key not in hashes_post:
            mismatches.append(f"{key}: missing after refill")
        elif hashes_post[key] != digest:
            mismatches.append(f"{key}: digest differs")
    for key in hashes_post:
        if key not in hashes_pre:
            mismatches.append(f"{key}: appeared during refill")
    for row in mismatches[:16]:
        print(f"park_refill hash mismatch: {row}", flush=True)
    matched = sum(
        1
        for key, digest in hashes_pre.items()
        if hashes_post.get(key) == digest
    )
    print(
        f"park_refill hashes bitwise: {matched}/{len(hashes_pre)}",
        flush=True,
    )

    survivor_ids_post = {
        n: id(t)
        for n, t in list(model.named_parameters()) + list(model.named_buffers())
    }
    churned = sorted(
        n for n, i in survivor_ids_pre.items() if survivor_ids_post.get(n) != i
    )
    for n in churned[:16]:
        print(f"park_refill survivor churn: {n}", flush=True)

    identity_post = _identity_snapshot(model)
    quant_post = _count_quantized(model)
    identity_bad = [
        name
        for name, (mid, cls) in identity_pre.items()
        if name not in identity_post
        or identity_post[name] != (mid, cls)
    ]
    for name in identity_bad[:16]:
        print(f"park_refill hash mismatch: identity {name}", flush=True)
    print(
        f"park_refill identity ok: {len(identity_pre)} modules, "
        f"{quant_post} quantized layers",
        flush=True,
    )

    forward_ok = 0
    out_shape = ""
    try:
        out = builder["forward"](model, device, p, torch)
        finite = bool(torch.isfinite(out).all().item())
        out_shape = "x".join(str(s) for s in out.shape)
        forward_ok = 1 if finite else 0
        if forward_ok:
            print(f"park_refill forward ok: out=({out_shape})", flush=True)
        else:
            print(f"park_refill forward non-finite: out=({out_shape})", flush=True)
    except Exception as e:
        print(f"park_refill forward failed: {type(e).__name__}: {e}", flush=True)

    survivor_ok = _survivor_scenario(torch, paths)
    renamed_ok = _renamed_key_scenario(torch, paths)

    ok = (
        not mismatches
        and not identity_bad
        and not churned
        and forward_ok == 1
        and quant_post == quant_pre
        and len(hashes_pre) > 0
        and survivor_ok == 1
        and renamed_ok == 1
    )
    metrics = {
        "load_s": round(load_s, 2),
        "park_s": round(sum(park_times) / len(park_times), 2),
        "refill_s": round(sum(refill_times) / len(refill_times), 2),
        "park_tensors": first_park["park_tensors"],
        "park_mb": first_park.get("park_mb"),
        "refill_tensors": first_park["refill_tensors"],
        "vram_after_park_gb": round(first_park["vram_after_park_gb"], 3),
        "quant_layers": quant_post,
        "hash_tensors": len(hashes_pre),
        "hash_mismatches": len(mismatches),
        "forward_ok": forward_ok,
        "survivor_scenario_ok": survivor_ok,
        "survivor_churns": len(churned),
        "renamed_scenario_ok": renamed_ok,
    }
    os.makedirs(paths.artifacts, exist_ok=True)
    with open(os.path.join(paths.artifacts, "park_refill.json"), "w") as f:
        json.dump(
            {
                "ok": ok,
                "params": p,
                "metrics": metrics,
                "park_times_s": [round(t, 2) for t in park_times],
                "refill_times_s": [round(t, 2) for t in refill_times],
                "mismatches": mismatches[:64],
                "identity_bad": identity_bad[:64],
                "survivor_churned": churned[:64],
                "out_shape": out_shape,
            },
            f,
            indent=1,
        )
    with open(paths.result + ".tmp", "w") as f:
        json.dump(
            {"ok": ok, "metrics": metrics,
             "metric_source": "artifacts/park_refill.json"}, f, indent=1
        )
    os.replace(paths.result + ".tmp", paths.result)
    return 0 if ok else 1


# --------------------------------------------------------------- build/parse

def _build(params, paths: RunPaths):
    argv = [
        sys.executable, "-m", "tools.runtool.suites.park_refill",
        "--run-dir", paths.root,
    ]
    env = {
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }
    return argv, env


def _parse(paths: RunPaths, params):
    try:
        with open(os.path.join(paths.artifacts, "park_refill.json")) as f:
            data = json.load(f)
        return data.get("metrics", {})
    except FileNotFoundError:
        return {k: None for k in METRICS}


SUITE = Suite(
    id="park_refill",
    variants=("v1",),
    params=_params(),
    metrics=METRICS,
    markers=MARKERS,
    build=_build,
    parse=_parse,
    timeout_s=3600,
    desc="park/refill rail acceptance: real local int8 convrot v2 module, "
         "repeat park/refill cycles, bitwise buffer hashes pre/post, module "
         "identity, survivor Parameter identity, renamed-key fixture "
         "(checkpoint layout != module layout, "
         "comfy int8 group under a renamed prefix), post-refill forward; "
         "park/refill timings in metrics",
)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    sys.path.insert(0, os.getcwd())
    from ..runner import _read_json

    paths = RunPaths(run_id=os.path.basename(args.run_dir), root=args.run_dir)
    manifest = _read_json(paths.manifest)
    return _run(paths, manifest)


if __name__ == "__main__":
    sys.exit(main())
