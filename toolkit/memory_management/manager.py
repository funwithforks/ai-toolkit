import ctypes
import gc
from typing import Optional

import torch
from .manager_modules import (
    LinearLayerMemoryManager,
    ConvLayerMemoryManager,
    OstrisLinearLayerMemoryManager,
    EmbeddingLayerMemoryManager,
    _DEVICE_STATE,
    _move_own_param,
    _storage_device,
)
import random

LINEAR_MODULES = [
    "Linear",
    "LoRACompatibleLinear",
    "QLinear",
    'OstrisLinear',
]
CONV_MODULES = [
    "Conv2d",
    "LoRACompatibleConv",
    "QConv2d",
]

UNMANAGED_MODULES = [
    "LayerNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "GroupNorm",
    "InstanceNorm1d",
    "InstanceNorm2d",
    "InstanceNorm3d",
    "Embedding",
    "EmbeddingBag",
    "RNNBase",
    "LSTM",
    "GRU",
    "RNN",
    "Conv3d"
]

UNMANAGED_MODULES_INCLUDES = ["RotaryEmbedding", "Norm", "RotaryPosEmbed"]


def _layer_offload_bytes(module: torch.nn.Module) -> int:
    """
    Bytes layer offloading would stage for one layer: the storages the layer
    manager moves to pinned host memory and bounces H2D per forward. An
    OstrisLinear bounces its quantized buffers (module.weight is a property
    that materializes the dequantized weight on access), so those are counted;
    every other layer counts its weight/bias parameters.
    """
    if getattr(module, "is_ostris_quantized", False):
        return sum(
            b.numel() * b.element_size()
            for b in module._buffers.values()
            if isinstance(b, torch.Tensor)
        )
    total = 0
    for param_name in ("weight", "bias"):
        param = module._parameters.get(param_name, None)
        if param is None:
            continue
        total += param.numel() * param.element_size()
    return total


def _strip_memory_management(module: torch.nn.Module, restore_class: bool = False):
    """
    Remove attach()'s management layer without touching tensor data: the
    child forwards the layer managers hijacked are restored, layer-manager
    state is dropped, and the CUDA transfer-ring state is cleared. This is
    the data-neutral half shared by free() (module about to be destroyed,
    class swap left alone) and park() (module lives on, so the in-place
    subclass swap is restored as detach() does). The unmanaged resident set
    is left where it is -- park() and free() decide what happens to weights.
    """
    if not hasattr(module, "_memory_manager"):
        return

    if restore_class and getattr(module, "_mm_orig_class", None) is not None:
        module.__class__ = module._mm_orig_class
    if hasattr(module, "_mm_orig_class"):
        del module._mm_orig_class

    if hasattr(module, "_mm_to"):
        module.to = module._mm_to
        del module._mm_to

    del module._memory_manager

    for child in module.modules():
        lmm = getattr(child, "_layer_memory_manager", None)
        if lmm is None:
            continue

        original_forward = getattr(lmm, "_original_forward", None)
        if original_forward is not None:
            if hasattr(child, "ara_lora_ref"):
                ara = child.ara_lora_ref()
                if ara is not None:
                    ara.org_forward = original_forward
            else:
                child.forward = original_forward

        del child._layer_memory_manager
        if hasattr(child, "_memory_management_device"):
            del child._memory_management_device
        if hasattr(child, "_is_memory_managed"):
            del child._is_memory_managed

    keys_to_delete = [
        dev for dev in _DEVICE_STATE
        if isinstance(dev, torch.device) and dev.type == "cuda"
    ]
    for key in keys_to_delete:
        del _DEVICE_STATE[key]


class MemoryManager:
    def __init__(
        self,
        module: torch.nn.Module,
        process_device: torch.device = torch.device("cpu"),
    ):
        self.module: torch.nn.Module = module
        self.process_device: torch.device = process_device
        self.unmanaged_modules: list[torch.nn.Module] = []

    def memory_managed_to(self, *args, **kwargs):
        # the manager owns placement: the resident (unmanaged/ignore) set must
        # live on the compute device for forwards to work. Legacy parking
        # gestures (.to("cpu") between phases) would strand it there — the
        # swapped .device property keeps reporting the compute device, so no
        # holder heal ever brings it back. Honor device moves only TO the
        # compute device; skip the device part of anything else (dtype
        # handling below is unaffected).
        target_device = kwargs.get("device", None)
        for arg in args:
            if isinstance(arg, (torch.device, str)) and not isinstance(arg, torch.dtype):
                try:
                    target_device = torch.device(arg)
                except (TypeError, RuntimeError):
                    pass
            elif isinstance(arg, torch.device):
                target_device = arg
        move_resident = target_device is not None and (
            torch.device(target_device) == torch.device(self.process_device)
        )
        if target_device is None or move_resident:
            # first move all the unmanaged modules
            for module in self.unmanaged_modules:
                if isinstance(module, torch.Tensor):
                    # Parameters and bare tensor buffers cannot move this way
                    module.data = module.data.to(*args, **kwargs)
                else:
                    module.to(*args, **kwargs)
        # check for a dtype argument
        dtype = None
        if "dtype" in kwargs:
            dtype = kwargs["dtype"]
        elif len(args) > 0:
            for i, arg in enumerate(args):
                if isinstance(arg, torch.dtype):
                    dtype = arg
                    break
        if dtype is not None:
            return self.module._mm_to(dtype=dtype)
        return self.module

    @classmethod
    def attach(
        cls,
        module: torch.nn.Module,
        device: torch.device,
        offload_percent: float = 1.0,
        offload_gb: Optional[float] = None,
        ignore_modules: list[torch.nn.Module] = []
    ):
        """
        Attach layer offloading: managed Linear/Conv layers keep their weights
        in pinned host memory and bounce them H2D per forward; everything else
        stays resident on the compute device.

        Which layers get managed is selected one of two ways:
        - offload_percent (default): a fully-offloaded module manages every
          candidate; a fraction < 1.0 randomly skips layers.
        - offload_gb: a byte budget that replaces the percent selection for
          this call (pass it with the default percent). Linear/Conv candidates
          are walked in module.modules() order -- depth-first registration
          order, which for transformer blocks (nn.Sequential / ModuleList
          iterated in order) is execution order, so head layers are the ones
          that run first. The largest TAIL of candidates whose storages fit
          the budget is managed; the head stays on the compute device. The cut
          rounds DOWN to whole layers (a layer is never partially managed) and
          is deterministic -- no randomness. The printed summary reports the
          selected count, the exact offloaded bytes, and the requested budget.

        Both channels govern the Linear/Conv candidate set only: the
        large-embedding cpu-resident route (>64 MB vocab tables) and the
        embedding-tied skip are unconditional as they have always been.
        A budget of 0 (or negative) manages no candidates; a budget >= the
        candidate total manages all of them.

        This knob chooses which layers leave the GPU, not where they land:
        the GB budget pages them through pinned host memory. Dumping weights
        to disk is the separate module-granularity tier, park()/refill()
        below (generalized per-layer disk backing is a later project).
        """
        if hasattr(module, "_memory_manager"):
            # already attached
            return

        module._memory_manager = cls(module, device)

        # override the to method to handle memory management
        module._mm_to = module.to
        module.to = module._memory_manager.memory_managed_to

        # a fully offloaded module's parameters all live on cpu, which makes
        # ModelMixin.device (and pipelines deriving their execution device
        # from it) report "cpu" and plant latents/timesteps there. Report the
        # compute device instead via an in-place subclass (same class-swap
        # pattern as OstrisLinear/adopt_component); detach() restores it.
        try:
            module._mm_orig_class = module.__class__
            managed_cls = type(
                module.__class__.__name__,
                (module.__class__,),
                {
                    "device": property(
                        lambda self: self._memory_manager.process_device,
                        lambda self, value: self.__dict__.__setitem__(
                            "_mm_device_shadow", value
                        ),
                    )
                },
            )
            # transformers keys per-class registries (e.g. the hidden-states
            # capture specs) by str(model.__class__); make the subclass
            # stringify identically so those lookups still hit
            managed_cls.__module__ = module.__class__.__module__
            managed_cls.__qualname__ = module.__class__.__qualname__
            module.__class__ = managed_cls
        except TypeError:
            # exotic class layouts (__slots__ etc.): keep the original class
            module._mm_orig_class = None

        # add ignore modules to unmanaged list; they must stay RESIDENT on the
        # compute device (fp32 tables, pad tokens) — a model attached while
        # parked on cpu would otherwise feed cpu tensors into gpu math
        for im in ignore_modules:
            module._memory_manager.unmanaged_modules.append(im)
            try:
                if isinstance(im, torch.Tensor):
                    im.data = im.data.to(device)
                elif isinstance(im, torch.nn.Module):
                    im.to(device)
            except Exception:
                pass

        # count ignore modules as processed — including their whole subtree: an
        # ignored module stays resident, so none of its children may get a
        # layer manager (a managed child would pin its weight back to cpu
        # behind the parent's back)
        modules_processed = [x for x in ignore_modules]
        for im in ignore_modules:
            if isinstance(im, torch.nn.Module):
                modules_processed.extend(im.modules())

        # GB byte-budget selection (see the docstring): walk the Linear/Conv
        # candidates in named_modules order — the root's subtree pass runs
        # first in the nested walk below, so first-encounter order there is
        # exactly this order — and mark the largest storage-fitting tail.
        # The main loop then manages marked candidates and leaves the head
        # resident; the embedding-tied skip still applies inside the tail.
        gb_mode = offload_gb is not None
        gb_selected_ids = set()
        gb_candidate_bytes = {}
        gb_candidate_count = 0
        gb_managed_count = 0
        gb_managed_bytes = 0
        if gb_mode:
            ignore_ids = {id(m) for m in modules_processed}
            seen_ids = set()
            candidates = []
            for _, sub_module in module.named_modules():
                cls_name = sub_module.__class__.__name__
                if (
                    cls_name not in LINEAR_MODULES
                    and cls_name not in CONV_MODULES
                ):
                    continue
                if id(sub_module) in seen_ids:
                    continue
                seen_ids.add(id(sub_module))
                if id(sub_module) in ignore_ids:
                    continue
                candidates.append((sub_module, _layer_offload_bytes(sub_module)))
            gb_candidate_count = len(candidates)
            for sub_module, size in candidates:
                gb_candidate_bytes[id(sub_module)] = size
            budget = int(offload_gb * 1024**3)
            running = 0
            for sub_module, size in reversed(candidates):
                # round DOWN: stop at the first tail layer that does not fit
                if running + size > budget:
                    break
                running += size
                gb_selected_ids.add(id(sub_module))

        # weights tied to an embedding (lm_head <-> embed_tokens) must not be
        # managed: pinning the linear's weight to cpu strands the (unmanaged)
        # embedding that shares the same tensor
        embedding_weight_ptrs = {
            m.weight.data_ptr()
            for m in module.modules()
            if isinstance(m, torch.nn.Embedding)
        }
        # weights of embeddings that get MANAGED (cpu-resident bouncing): a
        # linear sharing one of these must be managed too, not left resident
        managed_embedding_ptrs = set()
        # attach to all modules
        for name, sub_module in module.named_modules():
            for child_name, child_module in sub_module.named_modules():
                if (
                    child_module.__class__.__name__ in LINEAR_MODULES
                    and child_module not in modules_processed
                ):
                    skip = False
                    if gb_mode:
                        # byte budget: only the selected tail offloads, the
                        # head layers stay resident
                        if id(child_module) not in gb_selected_ids:
                            skip = True
                    elif offload_percent < 1.0:
                        # randomly skip some modules
                        if random.random() > offload_percent:
                            skip = True
                    if (
                        not getattr(child_module, "is_ostris_quantized", False)
                        and isinstance(getattr(child_module, "weight", None), torch.Tensor)
                        and child_module.weight.data_ptr() in embedding_weight_ptrs
                        and child_module.weight.data_ptr()
                        not in managed_embedding_ptrs
                    ):
                        skip = True
                    if skip:
                        module._memory_manager.unmanaged_modules.append(child_module)
                    else:
                        # linear; OstrisLinear bounces its quantized buffers instead
                        # of a dequantized weight (module.weight is a property)
                        if getattr(child_module, "is_ostris_quantized", False):
                            OstrisLinearLayerMemoryManager.attach(
                                child_module, module._memory_manager
                            )
                        else:
                            LinearLayerMemoryManager.attach(
                                child_module, module._memory_manager
                            )
                        if gb_mode:
                            gb_managed_count += 1
                            gb_managed_bytes += gb_candidate_bytes[
                                id(child_module)
                            ]
                        # attach to ARA as well
                        if hasattr(child_module, "ara_lora_ref"):
                            ara = child_module.ara_lora_ref()
                            if ara not in modules_processed:
                                MemoryManager.attach(
                                    ara,
                                    device,
                                )
                    modules_processed.append(child_module)
                elif (
                    child_module.__class__.__name__ in CONV_MODULES
                    and child_module not in modules_processed
                ):
                    skip = False
                    if gb_mode:
                        # byte budget: only the selected tail offloads, the
                        # head layers stay resident
                        if id(child_module) not in gb_selected_ids:
                            skip = True
                    elif offload_percent < 1.0:
                        # randomly skip some modules
                        if random.random() > offload_percent:
                            skip = True
                    if skip:
                        module._memory_manager.unmanaged_modules.append(child_module)
                    else:
                        # conv
                        ConvLayerMemoryManager.attach(
                            child_module, module._memory_manager
                        )
                        if gb_mode:
                            gb_managed_count += 1
                            gb_managed_bytes += gb_candidate_bytes[
                                id(child_module)
                            ]
                        # attach to ARA as well
                        if hasattr(child_module, "ara_lora_ref"):
                            ara = child_module.ara_lora_ref()
                            if ara not in modules_processed:
                                MemoryManager.attach(
                                    ara,
                                    device,
                                )
                            modules_processed.append(ara)
                    modules_processed.append(child_module)
                elif (
                    isinstance(child_module, torch.nn.Embedding)
                    and child_module not in modules_processed
                    and child_module.weight.numel()
                    * child_module.weight.element_size()
                    > 64 * 1024 * 1024
                ):
                    # (the cpu gather is autograd-transparent, so a trainable
                    # embedding still gets grads — they just land on cpu)
                    # large frozen vocab table: cpu-resident, rows gathered on
                    # cpu (only the looked-up tokens cross the bus)
                    EmbeddingLayerMemoryManager.attach(
                        child_module, module._memory_manager
                    )
                    # a tied lm_head must bounce the (now cpu-resident) shared
                    # weight rather than stay resident; record both the pre-
                    # and post-move ptrs (a cpu->cpu move keeps the tensor)
                    managed_embedding_ptrs.add(child_module.weight.data_ptr())
                    embedding_weight_ptrs.add(child_module.weight.data_ptr())
                    modules_processed.append(child_module)
                elif child_module.__class__.__name__ in UNMANAGED_MODULES or any(
                    inc in child_module.__class__.__name__
                    for inc in UNMANAGED_MODULES_INCLUDES
                ):
                    # unmanaged — but never re-list a module the nested walk
                    # already managed (a managed Embedding landing here would
                    # get hauled back to the gpu by memory_managed_to), and
                    # don't append duplicates
                    if (
                        child_module not in modules_processed
                        and not hasattr(child_module, "_layer_memory_manager")
                        and child_module
                        not in module._memory_manager.unmanaged_modules
                    ):
                        module._memory_manager.unmanaged_modules.append(child_module)
                else:
                    continue

        # everything NOT managed is the resident set and must live on the
        # compute device. A model attached while parked on cpu (the offload
        # load flow) otherwise keeps its rotary buffers / norms / conv towers
        # on cpu and the first forward explodes on a device mismatch. Managed
        # layers (pinned-cpu weights, cpu-resident bouncing embeddings) are
        # skipped via their _layer_memory_manager.
        for sub in module.modules():
            if hasattr(sub, "_layer_memory_manager"):
                continue
            # quantized tensor subclasses (torchao) ignore `p.data = ...` -- an unmanaged
            # quantized linear (offload_percent < 1) would stay on cpu; _move_own_param
            # swaps the Parameter in that case
            for name, p in list(sub.named_parameters(recurse=False)):
                if p is not None and _storage_device(p) != device:
                    _move_own_param(sub, name, p, device)
            for name, b in sub._buffers.items():
                if b is not None and b.device != device:
                    sub._buffers[name] = b.to(device)

        if gb_mode:
            print(
                f"[MemoryManager.attach] {module.__class__.__name__}: "
                f"offload_gb={offload_gb:g} managed {gb_managed_count} of "
                f"{gb_candidate_count} candidate layers, offloaded "
                f"{gb_managed_bytes:,} bytes (requested "
                f"{int(offload_gb * 1024 ** 3):,} bytes); "
                f"{gb_candidate_count - gb_managed_count} head layers kept "
                f"resident"
            )

    @classmethod
    def detach(cls, module: torch.nn.Module):
        """
        Reverse of attach(). Moves unmanaged modules back to CPU, restores the
        original .to() and forward methods on all child layers, unpins CPU weight
        tensors, and clears the global CUDA device state.

        Call this before unloading/replacing a module that had attach() applied.
        """
        if not hasattr(module, "_memory_manager"):
            return

        if getattr(module, "_mm_orig_class", None) is not None:
            module.__class__ = module._mm_orig_class
            del module._mm_orig_class

        for unmanaged in module._memory_manager.unmanaged_modules:
            try:
                if isinstance(unmanaged, torch.Tensor):
                    unmanaged.data = unmanaged.data.to('cpu')
                else:
                    unmanaged.to('cpu')
            except Exception:
                pass

        if hasattr(module, "_mm_to"):
            module.to = module._mm_to
            del module._mm_to

        del module._memory_manager

        for child in module.modules():
            lmm = getattr(child, "_layer_memory_manager", None)
            if lmm is None:
                continue

            original_forward = getattr(lmm, "_original_forward", None)
            if original_forward is not None:
                if hasattr(child, "ara_lora_ref"):
                    ara = child.ara_lora_ref()
                    if ara is not None:
                        ara.org_forward = original_forward
                else:
                    child.forward = original_forward

            for param_name in ("weight", "bias"):
                # read _parameters directly: OstrisLinear.weight is a property that
                # materializes a full dequantized weight on access
                param = child._parameters.get(param_name, None)
                if param is None or not isinstance(param, torch.nn.Parameter):
                    continue
                try:
                    if param.data.is_pinned():
                        object.__setattr__(
                            child,
                            param_name,
                            torch.nn.Parameter(
                                param.data.clone(),
                                requires_grad=param.requires_grad,
                            ),
                        )
                except Exception:
                    pass

            if getattr(child, "is_ostris_quantized", False):
                # move quantized buffers home and unpin them (clone drops pinning)
                for buf_name, buf in list(child._buffers.items()):
                    if buf is None:
                        continue
                    try:
                        if buf.device.type != "cpu":
                            buf = buf.to("cpu")
                        if buf.is_pinned():
                            buf = buf.clone()
                        child._buffers[buf_name] = buf
                    except Exception:
                        pass

            del child._layer_memory_manager
            if hasattr(child, "_memory_management_device"):
                del child._memory_management_device
            if hasattr(child, "_is_memory_managed"):
                del child._is_memory_managed

        keys_to_delete = [
            dev for dev in _DEVICE_STATE
            if isinstance(dev, torch.device) and dev.type == "cuda"
        ]
        for key in keys_to_delete:
            del _DEVICE_STATE[key]

        torch.cuda.empty_cache()

    @classmethod
    def free(cls, module: torch.nn.Module):
        """
        Detach memory management (if attached) and destroy the module's weights
        by moving them to the meta device.

        Unlike detach(), nothing is staged back to CPU first: to('meta') frees
        each storage from wherever it currently lives, so no transient host
        allocation is made for data that is about to be discarded, and pinned
        tensors are freed without the clone that unpinning requires. Freed
        pinned storages land in torch's caching host allocator, not the OS;
        call release_cached_memory() afterward to get the RSS back.
        """
        _strip_memory_management(module)

        # bypass any overridden/nopped-out .to() so the storages are actually freed
        torch.nn.Module.to(module, "meta")
        torch.cuda.empty_cache()

    @classmethod
    def park(cls, module: torch.nn.Module, reason: str, *, source=None) -> int:
        """
        Park a module's checkpoint-backed frozen weights to the meta device.

        Meta-outs the managed weight set -- frozen weight/bias parameters and
        the quantization-backend buffers (the storages on OstrisLinear layers
        and comfy int8 embeddings) that the resolved safetensors file can
        restore -- while the live skeleton survives intact: module objects and
        identity, class swaps (OstrisLinear), patched forwards and the
        get_offload_ignore_modules() residents (their trainable parameters,
        LoRA adapters, included) stay resident. A trainable
        (requires_grad=True) parameter outside the ignore set raises: the
        checkpoint file is the copy, so only frozen state may be parked. Meta
        tensors keep their shape and dtype
        (free() semantics) and the park manifest records shape and dtype so
        refill() verifies the restore comes back complete. A MemoryManager on the module is
        stripped first; freed pinned storages go back through
        release_cached_memory(), the same path free() uses. The reason is
        printed: a park is a weight-lifecycle event and is never silent.

        The checkpoint file is the copy -- for frozen, checkpoint-backed
        weights only. For whole-module destruction use free() instead.
        ``source`` records the safetensors path on the module so a later
        refill() finds its file without being handed it (the loading
        machinery records no originating file itself).
        """
        from .park import park_module

        return park_module(module, reason, source=source)

    @classmethod
    def refill(
        cls,
        module: torch.nn.Module,
        reason: str,
        *,
        source=None,
        plan=None,
        device=None,
        orig_dtype=None,
    ) -> int:
        """
        Re-stream a parked module's weights through the existing load rail.

        Reads the SAME already-resolved safetensors source park() left behind
        (path or WeightSource, or a list), faulting tensors one key at a time
        through WeightSource, and assigns them into the live skeleton with
        weight_stream.stream_assign -- including the comfy_quant per-module
        group attach, so convrot8/int8 (and the other comfy backends')
        quantized buffers re-attach exactly as at load. ``source`` overrides
        the path park(source=...) recorded on the module; with neither, the
        refill raises. A plain
        load_state_dict is not equivalent: it skips buffer re-registration
        and the importer's re-keying. Every restored tensor is checked
        against the park manifest (shape, dtype) and the module must
        come back complete (stream_meta_check) -- a half-loaded refill
        raises.
        The module keeps its identity, OstrisLinear wrappers and patched
        forwards throughout.

        ``plan`` (module key -> (WeightSource, file key), as built by
        weight_stream.build_stream_plan) overrides the default plan, which
        derives each checkpoint key's module name through the component's own
        ``convert_state_dict_on_load`` (the rename the load rail applied
        before assigning; identity when the class defines none), so classes
        whose load renames checkpoint keys refill their members instead of
        leaving them on meta.
        ``device`` is the stream target (default: inferred from the live
        tensors); after the stream the module's remaining float parameters and
        buffers (the non-parked residents -- offload-ignore entries,
        scale_shift_table-class frozen tables, init-computed float buffers) are
        moved onto it too with manager_modules._storage_device/_move_own_param,
        attach()'s own movers for the identical host-resident fault, so a
        moved parameter keeps its Parameter object and optimizer/EMA
        references survive; the target is resolved to a concrete indexed
        device before the comparison. A module parked from a host-side load
        therefore refills device-uniform. ``orig_dtype`` mirrors the
        load_from_state_dict argument for the quantization groups. Prints its
        reason and timing.
        """
        from .park import refill_module

        return refill_module(
            module, reason, source=source, plan=plan, device=device, orig_dtype=orig_dtype
        )

    @classmethod
    def release_cached_memory(cls):
        """
        Return freed memory to the OS. Freed pinned-host storages sit in
        torch's caching host allocator and freed pageable memory sits in
        glibc's arenas; neither shows up as reclaimed RSS without an
        explicit flush. Call after free()ing a large module.
        """
        gc.collect()
        # the convrot forward memos hold re-derivable activation payloads on
        # device; drain them first so empty_cache below returns their blocks
        from toolkit.util.convrot_quant import clear_act_memo

        clear_act_memo()
        torch.cuda.empty_cache()

        # torch's pinned-host cache; private API, name varies by torch version
        for fn_name in ("_accelerator_emptyHostCache", "_host_emptyCache"):
            fn = getattr(torch._C, fn_name, None)
            if fn is not None:
                try:
                    fn()
                    break
                except Exception:
                    pass

        # glibc keeps freed arenas mapped; CDLL(None) resolves malloc_trim in
        # the running process where glibc is present and fails cleanly on
        # macOS/musl
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except Exception:
            pass
