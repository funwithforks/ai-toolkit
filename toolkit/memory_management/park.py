"""Module-granularity park/refill rail for frozen, checkpoint-backed weights.

park() meta-outs a module's frozen weight/quantization storage -- the memory
manager's managed set: frozen weight/bias parameters plus the quantized
backend buffers an OstrisLinear layer or a comfy int8 embedding owns. The
live skeleton survives: module objects and identity, class swaps
(OstrisLinear), patched forwards, trainable parameters (LoRA adapters), and
everything the class lists in get_offload_ignore_modules() stay resident.
The parked component keeps no copy of its frozen weights -- the checkpoint
file on disk is the copy -- which is what makes an idle component (a
dual-expert model's inactive expert) cost nothing until it is needed.

refill() re-streams the same already-resolved safetensors source into the
parked skeleton through the load rail the file first loaded with: per-key
WeightSource faults driven by weight_stream.stream_assign, including the
comfy_quant per-module group attach, so convrot8/int8 (and the other comfy
backends') quantized buffers are re-attached exactly as at load. Checkpoint
keys go through the component's own convert_state_dict_on_load first -- the
rename the load applied before assigning -- so a file whose keys use a
different layout than the module parameter names (comfy/original wan keys
against the diffusers module) refills its members instead of leaving them on
meta, and the ownership and group tests all run in that one converted view.
A plain load_state_dict is not equivalent: it skips buffer re-registration
and the importer's re-keying. Every restored tensor is checked against the
manifest park() recorded (shape and dtype), the parked set must come back
complete, and failures raise -- a refill that silently half-loads is the
regression this rail exists to prevent.

Both operations print their reason and timing: a park/refill is a
weight-lifecycle event and must never be silent. Repeated
park/refill/park/refill cycles are supported: park frees pinned host
storages through the same release path free() uses, refill allocates
unpinned device tensors, so cycles do not accumulate pinned memory.

park() is for frozen, checkpoint-backed weights. A trainable
(requires_grad=True) parameter inside the parked tree that is not covered by
an ignore-set entry raises: the checkpoint file cannot be the copy of state
that training changes, so parking such a module is a misuse of the rail.
Trainable parameters the class lists in get_offload_ignore_modules() (LoRA
adapters) stay resident untouched.

refill() also leaves the module device-uniform. The parked set streams to the
refill device, but the survivors park() left in place -- the
get_offload_ignore_modules() residents, the frozen params outside the
weight/bias name filter (the scale_shift_table-class modulation tables), and
init-computed float buffers (the rotary freqs) -- keep whatever device the
module was first loaded onto. A module loaded on the host and parked from CPU
would otherwise refill with its weights on the compute device and those tables
on CPU, faulting on the first table-versus-activation add. refill() moves the
remaining float parameters and buffers onto the refill device (the rail's own
device policy for the refilled module) with the memory manager's own movers,
manager_modules._storage_device/_move_own_param -- the same pair attach() uses
for the identical host-resident fault -- so a moved parameter keeps its
Parameter object and any optimizer/EMA reference to it stays live. The target
is resolved to a concrete indexed device before tensors are compared with it
(torch.device("cuda") and torch.device("cuda:0") compare unequal). The move
prints the count and bytes when it moves any; the int8/uint8 quant storages
stay policy-owned by the backends.
"""

import os
import time

import torch
import torch.nn as nn

from .manager_modules import _move_own_param, _storage_device


def _ignore_sets(module: nn.Module):
    """Object sets park() must leave resident: the class's
    get_offload_ignore_modules() entries, expanded to whole subtrees for
    modules (a managed child would meta-out its weights behind the ignored
    parent's back) and matched by identity for bare tensors."""
    modules, tensors = set(), set()
    getter = getattr(module, "get_offload_ignore_modules", None)
    if getter is not None:
        for obj in getter() or []:
            if isinstance(obj, nn.Module):
                modules.add(obj)
                modules.update(obj.modules())
            elif isinstance(obj, torch.Tensor):
                tensors.add(id(obj))
    return modules, tensors


class _ConvertProbe:
    """Unique key carrier for the load-converter key-mapping call. A
    rename-only converter moves these objects into the result untouched;
    one that reads, splits or merges values trips a TypeError here --
    refill builds its plan from key names only, so a converter that needs
    its values is not usable for this and says so at once."""
    __slots__ = ()

    def __getattr__(self, name):
        raise TypeError(
            f"convert_state_dict_on_load read attribute {name!r} of a carrier "
            "value: refill needs a rename-only converter"
        )

    def __getitem__(self, item):
        raise TypeError(
            "convert_state_dict_on_load indexed a carrier value: refill "
            "needs a rename-only converter"
        )


def _file_to_module_keys(module: nn.Module, file_keys) -> dict:
    """Checkpoint key -> module parameter name, for every key the sources
    carry.

    refill re-streams the file the component was first loaded from, and the
    load rail ran the class's ``convert_state_dict_on_load`` on the
    checkpoint dict before assigning it (OstrisModelMixin
    .load_from_state_dict), so a class whose checkpoint keys use a different
    layout than its module parameter names -- comfy/original wan keys
    (``time_embedding.0.weight``) against the diffusers module
    (``condition_embedder.time_embedder.linear_1.weight``) -- has NO file key
    that names its module members. Deriving the plan straight from the file
    keys drops every renamed member: it stays on its meta placeholder and
    _align_restored raises. The manifest, the quantization-group prefixes,
    the ignore-subtree filter and stream_assign all address the module, so
    ONE converted view (the class's own converter) is what makes the
    ownership rule hold for those classes and stays the identity map for
    classes whose file keys already name their members.

    The converter resolves through the class (and, by the normal MRO, any
    base that defines it -- including the mixin's passthrough). It must be
    rename-only: it runs on the whole key set (key-set detection -- the wan
    converter sniffs the layout from the key names, so single keys are not
    converted on their own) with unique ``_ConvertProbe`` values, and the
    result must return every probe by identity under exactly one converted
    key. A class without any converter takes the identity map."""
    converter = getattr(type(module), "convert_state_dict_on_load", None)
    name = type(module).__name__
    if converter is None:
        return {key: key for key in file_keys}
    carrier = {key: _ConvertProbe() for key in file_keys}
    try:
        converted = converter(carrier)
    except TypeError as exc:
        raise ValueError(
            f"{name}.convert_state_dict_on_load is not rename-only ({exc}); "
            "refill cannot derive the module key of a checkpoint key"
        ) from exc
    if converted is carrier:
        return {key: key for key in file_keys}
    probe_to_file = {id(probe): key for key, probe in carrier.items()}
    mapped = {}
    for module_key, value in converted.items():
        file_key = probe_to_file.get(id(value))
        if file_key is None:
            raise ValueError(
                f"{name}.convert_state_dict_on_load returned a value the "
                "carrier did not put in; refill needs a rename-only "
                "converter (values moved by identity, keys renamed)"
            )
        if file_key in mapped:
            raise ValueError(
                f"{name}.convert_state_dict_on_load mapped checkpoint key "
                f"{file_key} onto module members {mapped[file_key]} and "
                f"{module_key}; refill needs a rename-only converter"
            )
        mapped[file_key] = module_key
    return mapped


def _resolved_device(dev) -> torch.device:
    """The refill target as a concrete indexed device for residency
    comparisons. torch.device("cuda") == torch.device("cuda:0") is False even
    though both name the current device, so an index-free target must be
    resolved before any tensor is compared with it -- an unresolved compare
    reads every on-device survivor as foreign and churns the whole resident
    set on every refill."""
    dev = torch.device(dev)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _park_param(sub: nn.Module, name: str, param: nn.Parameter) -> int:
    """Meta-out one frozen parameter; return the bytes released."""
    nbytes = param.numel() * param.element_size()
    with torch.no_grad():
        # Replace the slot with a plain meta placeholder (shape/stride/dtype
        # kept). `.data = meta` is not available: Tensor.set_data refuses a
        # tensor of another device type, and quantized tensor subclasses
        # (torchao wrappers) ignore `.data =` entirely -- the outer metadata
        # moves and the storage stays behind. load_state_dict(assign=True)
        # replaces entries through setattr, so refill accepts the
        # placeholder whatever its exact type.
        meta = torch.empty_strided(
            param.shape,
            param.stride(),
            dtype=param.dtype,
            device="meta",
        )
        sub._parameters[name] = nn.Parameter(meta, requires_grad=False)
    return nbytes


def park_module(module: nn.Module, reason: str, *, source=None) -> int:
    """Park a module's checkpoint-backed frozen weights to the meta device.

    Meta-outs every frozen (requires_grad=False) weight/bias parameter and
    every quantization-backend buffer (the storages on is_ostris_quantized
    layers and comfy int8 embeddings) that the resolved checkpoint can
    restore. Norm/rotary buffers and other init-computed state, the module
    skeleton with its class swaps and patched forwards, and the
    get_offload_ignore_modules() residents -- including their trainable
    parameters (LoRA adapters) -- stay exactly as they are. A trainable
    parameter outside the ignore set raises (see the contract below). Meta
    tensors keep their shape and dtype (manager.free() semantics), and the
    park manifest records them (kind, shape, dtype) so refill can verify
    every parked tensor comes back present and complete.

    ``source`` is the safetensors file (path, or an open WeightSource to
    stream from) the module's weights came from. No load-time record of it
    exists in the loading machinery, so a caller that knows the file passes
    it here; the path and the source's read backend are stored on the module
    (module._aitk_park_source / ._aitk_park_source_pread, surviving later
    refills) and refill() uses them when no source is passed to it -- a
    refill must land on the same backend the weights were loaded with, never
    silently switch rails. Without a recorded or passed source, refill()
    raises rather than guessing.

    If the module carries a MemoryManager, the management layer is stripped
    first (child forwards restored, pinned staging dropped) so no bouncing
    forward can read meta buffers. Frees go through release_cached_memory(),
    the same path free() uses to return pinned host storages to the OS.

    A trainable (requires_grad=True) parameter outside the ignore set raises:
    the checkpoint file is the copy, so park is for frozen weights only.
    """
    from toolkit.basic import flush

    from .manager import MemoryManager, _strip_memory_management

    if source is not None:
        from toolkit.util.weight_source import WeightSource

        if isinstance(source, WeightSource):
            module._aitk_park_source = str(source.file_path)
            module._aitk_park_source_pread = source.pread
        elif isinstance(source, (str, os.PathLike)):
            module._aitk_park_source = str(source)
            module._aitk_park_source_pread = None  # reopen on the standard
        else:
            raise ValueError(
                f"park {type(module).__name__}: source must be a safetensors "
                f"path or WeightSource, got {type(source).__name__}; pass "
                "source= to refill() directly to stream from an open source"
            )

    t0 = time.perf_counter()
    _strip_memory_management(module, restore_class=True)

    from toolkit.util.comfy_quant_import import ConvRotInt8Embedding, Int8Embedding

    manifest = getattr(module, "_aitk_park_manifest", None)
    if manifest is None:
        manifest = {"tensors": {}, "embeddings": {}, "ignore": []}
        module._aitk_park_manifest = manifest

    ignore_modules, ignore_tensors = _ignore_sets(module)

    # frozen-only contract: a trainable parameter the checkpoint file cannot
    # restore is not parkable state, and a silent skip would leave it holding
    # device memory under a module whose weights are gone
    trainable = []
    for mod_name, sub in module.named_modules():
        if sub in ignore_modules:
            continue
        for pname, param in sub._parameters.items():
            if param is None or param.is_meta or id(param) in ignore_tensors:
                continue
            if param.requires_grad:
                trainable.append(f"{mod_name}.{pname}" if mod_name else pname)
    if trainable:
        listed = ", ".join(trainable[:16])
        more = f" (+{len(trainable) - 16} more)" if len(trainable) > 16 else ""
        raise ValueError(
            f"park {type(module).__name__}: {len(trainable)} trainable "
            f"(requires_grad=True) parameter(s) outside the ignore set: "
            f"{listed}{more}; park() is for frozen checkpoint-backed weights "
            "-- a trainable parameter in the parked tree belongs under "
            "get_offload_ignore_modules() or in a module that stays resident"
        )

    parked = 0
    nbytes = 0
    for mod_name, sub in module.named_modules():
        if sub in ignore_modules:
            if mod_name:
                manifest["ignore"].append(mod_name)
            continue
        quantized = bool(getattr(sub, "is_ostris_quantized", False))
        int8_embedding = isinstance(sub, (Int8Embedding, ConvRotInt8Embedding))
        for pname, param in list(sub._parameters.items()):
            if param is None or param.is_meta:
                continue
            if pname not in ("weight", "bias") or id(param) in ignore_tensors:
                continue
            nbytes += _park_param(sub, pname, param)
            manifest["tensors"][f"{mod_name}.{pname}"] = {
                "kind": "param",
                "shape": tuple(param.shape),
                "dtype": param.dtype,
            }
            parked += 1
        if not (quantized or int8_embedding):
            continue
        for bname, buf in list(sub._buffers.items()):
            if buf is None or buf.is_meta or id(buf) in ignore_tensors:
                continue
            nbytes += buf.numel() * buf.element_size()
            sub._buffers[bname] = buf.to("meta")
            manifest["tensors"][f"{mod_name}.{bname}"] = {
                "kind": "buffer",
                "shape": tuple(buf.shape),
                "dtype": buf.dtype,
            }
            parked += 1
        if int8_embedding and mod_name:
            manifest["embeddings"][mod_name] = sub.__class__.__name__

    flush()
    MemoryManager.release_cached_memory()
    print(
        f"[park] {type(module).__name__}: parked {parked} tensors, "
        f"{nbytes / 1e6:.1f} MB to meta in {time.perf_counter() - t0:.1f}s "
        f"({reason})"
    )
    return parked


def _infer_device(module: nn.Module) -> torch.device:
    """The device the surviving (non-meta) tensors live on -- where refill's
    re-streamed weights must land to join them."""
    for sub in module.modules():
        for param in sub._parameters.values():
            if param is not None and not param.is_meta:
                return param.device
        for buf in sub._buffers.values():
            if buf is not None and not buf.is_meta:
                return buf.device
    raise ValueError(
        f"refill {type(module).__name__}: every tensor is parked, no live "
        "tensor names the target device; pass device= explicitly"
    )


def _refill_int8_embeddings(module: nn.Module, manifest: dict, plan: dict, device):
    """Re-attach the comfy int8 embedding tables in place from their file
    group. The comfy importer only accepts nn.Linear/nn.Embedding targets
    and re-creating these modules would replace parked skeleton objects;
    the assignment mirrors the embedding class constructors exactly
    (contiguous int8 rows, fp32 scales reinterpreted as uint8) so the
    buffers come back bitwise identical. Returns the plan with those group
    keys consumed."""
    from toolkit.util.comfy_quant_import import parse_comfy_quant_blob

    for path in manifest["embeddings"]:
        group = {
            key: entry
            for key, entry in plan.items()
            if key == path or key.startswith(path + ".")
        }
        marker_key = f"{path}.comfy_quant"
        for key in (marker_key, f"{path}.weight", f"{path}.weight_scale"):
            if key not in group:
                raise ValueError(
                    f"refill {type(module).__name__}: parked int8 embedding "
                    f"{path} has no {key} in the source file"
                )
        embedding = module.get_submodule(path)
        source, file_key = group[marker_key]
        conf = parse_comfy_quant_blob(source.get(file_key, device))
        if conf.get("format") != "int8_tensorwise":
            raise ValueError(
                f"refill {type(module).__name__}: embedding {path} carries "
                f"{conf.get('format')!r}, expected 'int8_tensorwise'"
            )
        source, file_key = group[f"{path}.weight"]
        weight = source.get(file_key, device)
        source, file_key = group[f"{path}.weight_scale"]
        scales = source.get(file_key, device)
        with torch.no_grad():
            embedding._buffers["qweight"] = weight.contiguous()
            embedding._buffers["scales"] = (
                scales.detach().float().reshape(-1).contiguous().view(torch.uint8)
            )
        plan = {key: entry for key, entry in plan.items() if key not in group}
    return plan


def _align_restored(module: nn.Module, manifest: dict, name: str) -> int:
    """Verify every parked tensor against its manifest record after the
    stream: present, off meta, exact shape, exact dtype. A float dtype
    difference is the original load's explicit cast (aitk_cast_on_load /
    aitk_cast_quantized_load ran before the first assign, the file carries
    the stored precision); the recorded dtype is authoritative and the
    tensor is cast to it, reproducing that cast. Anything else -- a missing
    tensor, a still-meta tensor, a shape or non-float dtype mismatch --
    raises: refill restores through the ordinary load rail and this is that
    rail's completeness check."""
    restored = 0
    for qname, record in manifest["tensors"].items():
        parent_path, _, attr = qname.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        if record["kind"] == "param":
            tensor = parent._parameters.get(attr)
        else:
            tensor = parent._buffers.get(attr)
        if tensor is None:
            raise KeyError(
                f"refill {name}: {qname} is gone from the skeleton after the "
                "stream; the module changed shape between park and refill"
            )
        if tensor.is_meta:
            raise ValueError(
                f"refill {name}: {qname} is still on meta after the stream; "
                "the plan missed its source tensor"
            )
        if tuple(tensor.shape) != record["shape"]:
            raise ValueError(
                f"refill {name}: {qname} came back {tuple(tensor.shape)}, "
                f"parked as {record['shape']}"
            )
        if tensor.dtype != record["dtype"]:
            if not tensor.is_floating_point():
                raise ValueError(
                    f"refill {name}: {qname} came back {tensor.dtype}, "
                    f"parked as {record['dtype']}"
                )
            cast = tensor.to(record["dtype"])
            if record["kind"] == "param" and isinstance(tensor, nn.Parameter):
                tensor.data = cast
            else:
                store = (
                    parent._parameters
                    if record["kind"] == "param"
                    else parent._buffers
                )
                store[attr] = cast
                tensor = cast
        restored += 1
    return restored


def _move_survivors(module: nn.Module, dev: torch.device):
    """Move the module's remaining float parameters and buffers onto the
    refill device so a refilled module comes back device-uniform.

    The parked set is streamed to ``dev`` by stream_assign; the survivors
    park() left in place -- the get_offload_ignore_modules() residents, the
    frozen params outside the weight/bias name filter (scale_shift_table-class
    modulation tables), and init-computed float buffers (rotary freqs) -- keep
    the device the module was loaded onto. A host-side (device="cpu") load
    parked from CPU would otherwise refill with weights on the compute device
    and fp32 modulation tables on CPU: the forward faults on the first
    table-versus-activation add. This move is the rail's own device policy for
    a refilled module, not a raw .to() component park outside the machinery.

    It runs on the memory manager's own movers, the same pair attach()'s
    resident-move loop uses for the identical host-resident fault:
    _storage_device() compares a parameter against the target (it walks
    tensor-subclass wrappers down to the leaf storage, which is what a
    ``.device`` read gets wrong for a torchao wrapper), and _move_own_param()
    performs the move -- through ``param.data = moved``, so the Parameter
    OBJECT survives and every optimizer/EMA reference to it stays live; the
    quantized tensor subclass branch that replaces the whole Parameter is the
    mover's own special case. The target is resolved to a concrete indexed
    device first (_resolved_device): torch.device("cuda") and
    torch.device("cuda:0") compare unequal, so an index-free refill target
    must not be compared raw or every survivor reads as foreign.

    Only float tensors move: the int8/uint8 quant storages are policy-owned by
    the comfy backends and the manifest set is already on ``dev`` (streamed
    there), so it is skipped by the already-on-device test. Buffers are
    replaced in the store, as in attach()'s buffer loop. Returns
    ``(moved_count, moved_bytes)``.
    """
    target = _resolved_device(dev)
    moved = 0
    nbytes = 0
    for sub in module.modules():
        for pname, param in list(sub._parameters.items()):
            if param is None or param.is_meta or not param.is_floating_point():
                continue
            if _storage_device(param) == target:
                continue
            nbytes += param.numel() * param.element_size()
            _move_own_param(sub, pname, param, target)
            moved += 1
        for bname, buf in list(sub._buffers.items()):
            if buf is None or buf.is_meta or not buf.is_floating_point():
                continue
            if buf.device == target:
                continue
            nbytes += buf.numel() * buf.element_size()
            sub._buffers[bname] = buf.to(target)
            moved += 1
    return moved, nbytes


def refill_module(
    module: nn.Module,
    reason: str,
    *,
    source=None,
    plan=None,
    device=None,
    orig_dtype=None,
) -> int:
    """Re-stream a parked module's weights into the live skeleton.

    ``source`` is the SAME already-resolved safetensors file (path or
    WeightSource, or a list of them) the module was loaded from; tensors
    fault through WeightSource one key at a time (peak host ram: the largest
    tensor, never the file). Assignment runs on the existing load rail --
    weight_stream.stream_assign with the comfy_quant per-module group
    attach -- so quantized layers re-attach their backend buffers through
    the importer exactly as the original load did. The loading machinery
    records no originating file on the module, so the source comes from the
    path park(source=...) stored on the module; with neither a passed
    source nor a stored one this raises.

    ``plan`` (module key -> (WeightSource, file key), built with
    weight_stream.build_stream_plan) overrides the default plan. The default
    derives every checkpoint key's module name through the component's own
    ``convert_state_dict_on_load`` (the rename the load rail ran before
    assigning, identity when the class defines none), so a file in a
    different key layout than the module (comfy/original wan keys against
    the diffusers module) refills the same way it first loaded. Either way
    the plan covers the manifest's members only -- the tensors park()
    recorded plus the comfy quantization groups that re-attach them; keys
    outside that set belong to residents park() left in place and are
    dropped from the auto plan or rejected from an explicit one, so refill
    never replaces a resident's Parameter object. ``device`` is the stream
    target; the default infers it from the live (non-parked) tensors.
    ``orig_dtype`` is the quantization group's orig_dtype the class loaded
    with (mirrors the load_from_state_dict argument); default bfloat16, the
    stream_assign default.

    Every parked tensor is verified against the park manifest -- presence,
    shape and dtype -- and the module must come back
    complete (stream_meta_check). Non-parked float survivors are then
    relocated to the refill device with manager_modules._storage_device /
    _move_own_param, the movers attach() uses for the same fault; a moved
    parameter keeps its Parameter object, so optimizer and EMA references
    survive the refill. Int8 embedding tables re-attach in place (identities
    preserved). The module keeps its identity, OstrisLinear wrappers and
    patched forwards throughout.
    """
    from toolkit.util.weight_source import WeightSource
    from toolkit.util.weight_stream import stream_assign, stream_meta_check

    name = type(module).__name__
    manifest = getattr(module, "_aitk_park_manifest", None)
    if manifest is None:
        raise ValueError(
            f"refill {name}: no park manifest on the module; refill() only "
            "follows park()"
        )
    if hasattr(module, "_memory_manager"):
        raise ValueError(
            f"refill {name}: module is memory-managed; park() detaches the "
            "manager, refill expects the state park() left behind"
        )
    if source is None:
        source = getattr(module, "_aitk_park_source", None)
        if source is None:
            raise ValueError(
                f"refill {name}: no source given and none recorded on the "
                "module; pass source= to refill() or source= to the park() "
                "that parked it (the loading machinery records no "
                "originating file)"
            )

    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else _infer_device(module)

    recorded_pread = getattr(module, "_aitk_park_source_pread", None)

    def _reopen(path):
        # same backend the weights were loaded with -- a refill must not
        # silently switch rails underneath a pread-loaded module
        if recorded_pread is None:
            return WeightSource.open(str(path))
        return WeightSource.open(str(path), pread=recorded_pread)

    if isinstance(source, (str, os.PathLike)):
        sources = [_reopen(source)]
    elif isinstance(source, WeightSource):
        sources = [source]
    else:
        sources = [
            item
            if isinstance(item, WeightSource)
            else _reopen(item)
            for item in source
        ]

    # ownership rule: refill re-streams exactly what park() recorded.
    # stream_assign assigns through fresh nn.Parameter objects, so a key
    # outside the manifest set -- a resident park() left in place, e.g. a
    # checkpoint-backed per-block .scale param -- would replace the Parameter
    # object the survivor contract (_move_survivors/_move_own_param) preserves
    # for optimizer/EMA references. The manifest members are refill's, plus
    # the comfy quantization groups that re-attach the parked quant buffers
    # (the group keys .weight/.weight_scale/.comfy_quant are not manifest
    # members themselves; they are consumed by _refill_int8_embeddings or the
    # stream_assign marker loop to re-attach the parked buffers). The
    # manifest, those group prefixes and the ignore-subtree filter below all
    # address the MODULE, so every ownership test runs in one converted view:
    # file keys go through the class's own load converter (identity for
    # classes whose checkpoint keys already name their members) and plan
    # entries are {module_key: (source, file_key)} -- module names key the
    # tests and the assignment, file keys name the WeightSource reads.
    owned = set(manifest["tensors"])

    def _owned_groups(keys):
        # keys are MODULE-side names (the converted view); a comfy quant
        # group is refill's when a parked member lives under its prefix (the
        # quantized layer's bias/cr8 storages park() meta'ed) or it is a
        # parked int8 embedding
        prefixes = set(manifest["embeddings"])
        for key in keys:
            if not key.endswith(".comfy_quant"):
                continue
            prefix = key[: -len(".comfy_quant")]
            if prefix in prefixes:
                continue
            if any(k == prefix or k.startswith(prefix + ".") for k in owned):
                prefixes.add(prefix)
        return prefixes

    def _in_group(key, prefixes):
        return any(key == p or key.startswith(p + ".") for p in prefixes)

    if plan is None:
        file_keys = {}
        for src in sources:
            for file_key in src.keys():
                if file_key.endswith(".comfy_attention.config"):
                    # comfy runtime attention hints, not weights (the same
                    # filter the original single-file load applies)
                    continue
                if file_key in file_keys:
                    raise ValueError(
                        f"refill {name}: key {file_key} appears in more than "
                        "one source; pass an explicit plan"
                    )
                file_keys[file_key] = src
        module_key_of = _file_to_module_keys(module, file_keys)
        groups = _owned_groups(module_key_of.values())
        # checkpoint keys with no module side (dropped by the converter, or
        # converted onto a member park() left in place) belong to residents:
        # dropping them is the churn cure. A manifest member no source maps
        # onto stays on its meta placeholder and _align_restored raises on it
        # (the stream_meta_check fail-loud path).
        plan = {}
        for file_key, src in file_keys.items():
            module_key = module_key_of.get(file_key)
            if module_key is None:
                continue
            if module_key not in owned and not _in_group(module_key, groups):
                continue
            if module_key in plan:
                raise ValueError(
                    f"refill {name}: checkpoint keys {plan[module_key][1]} "
                    f"and {file_key} both map onto module member {module_key}; "
                    "pass an explicit plan"
                )
            plan[module_key] = (src, file_key)
    else:
        # an explicit plan is bound by the same ownership rule: naming a key
        # refill does not own is a plan bug, not a resident re-assign. Plan
        # keys are module names (stream_assign's contract), so the tests run
        # in the module view the manifest is keyed by.
        groups = _owned_groups(plan)
        for key in plan:
            if key not in owned and not _in_group(key, groups):
                raise ValueError(
                    f"refill {name}: plan key {key} is not a parked manifest "
                    "member or part of a parked quantization group; refill "
                    "re-streams only the tensors park() recorded"
                )

    plan = _refill_int8_embeddings(module, manifest, plan, dev)
    # ignore-subtree residents were left in place by park and must not be
    # re-assigned underneath the objects that own those storages
    for prefix in manifest["ignore"]:
        plan = {
            key: entry
            for key, entry in plan.items()
            if key != prefix and not key.startswith(prefix + ".")
        }

    with torch.no_grad():
        num_quantized = stream_assign(
            module, plan, dev, name, orig_dtype=orig_dtype
        )
        restored = _align_restored(module, manifest, name)
        stream_meta_check(module, name)
        # park left the non-manifest residents on the load device; pull them
        # onto the refill device so the module is device-uniform after refill
        # (manager's own movers; Parameters keep their objects)
        moved, moved_bytes = _move_survivors(module, dev)

    del module._aitk_park_manifest
    from toolkit.basic import flush

    flush()
    tail = (
        f"; aligned {moved} non-parked survivors to {dev} "
        f"({moved_bytes / 1e6:.1f} MB)" if moved else ""
    )
    print(
        f"[refill] {name}: streamed {restored} parked tensors "
        f"({num_quantized} quantized layers attached) to {dev} in "
        f"{time.perf_counter() - t0:.1f}s ({reason}){tail}"
    )
    return restored
