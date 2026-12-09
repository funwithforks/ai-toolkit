"""MAGI-2 expert tier: row-addressable access to the checkpoint's packed
nvfp4 expert tables.

The MoE expert weights are ~56.95 GiB of the 66.90 GiB file (85.1%), and
under the resident-set program only a dataset-selected subset should ever
touch the card. This module is the addressing + fault layer that makes an
expert a first-class, individually-fetchable object: expert id is the
leading-dimension row index of every ``moe_mlp.W_*`` tensor (a shared
``E = num_heads * num_experts = 3072`` row space per MoE layer), so a router
hit is one ``get_rows`` read -- not a whole-tensor load.

Addressing is pure byte arithmetic on the safetensors header: each of the
nine packed tensors per MoE layer is a separate region, and expert row r of
tensor T sits at ``header[T].data_start + r * row_bytes`` -- nine disjoint
ranges per expert. This checkpoint has no per-expert contiguous packing
(gate|up|down and their scales are separate tensors), and this tier does not
pretend there is one. The read primitive is ``WeightSource.get_rows`` (seek
reads of contiguous row ranges, no whole-file mmap, short reads fail loud).
This is deliberately quant-agnostic: the bytes are opaque to the tier --
codes/scales are interpreted only by the kernel layer.

This file holds no GPU residency policy -- it only answers
"give me expert row(s) r of layer L on device D"
and "how big is the static vs expert split", plus a loud refusal when a
resident load cannot fit the detected card.
"""

from __future__ import annotations

import json
import os

import torch

from toolkit.util.weight_source import _SFT_DTYPES, WeightSource

# The expert code/scale tensors inside each CoreMultiHeadMoE. ``gate`` and
# ``router.expert_bias*`` are NOT here: the router must stay resident
# (predicting a hit needs it), so only the big per-expert-row tensors are
# tiered. W_* are Parameters; W_*_bscale / W_*_scale are non-persistent
# buffers -- the tier treats them uniformly by name.
_EXPERT_BASES = ("W_gate", "W_up", "W_down")
_EXPERT_SUFFIXES = ("", "_bscale", "_scale")

# leaf name of the expert-major blob tensor written by
# tools/repack_magi2_experts.py (see plans/expert_repack_blob.md); the
# loader's static/expert split MUST treat it as tier-side, or a 1.7 GiB
# blob per layer would be materialized as a "static" tensor
BLOB_LEAF = "EXPERT_BLOB"


def is_expert_key(key: str) -> bool:
    """True for the tiered per-expert-row tensors (codes + block + global
    scales, or the packed expert-major blob). Matches
    ``block.layers.N.mlp.moe_mlp.{W_gate,W_up,W_down}[_bscale|_scale]``
    and ``...moe_mlp.EXPERT_BLOB``; leaves the router gate/bias
    resident."""
    if ".moe_mlp." not in key:
        return False
    leaf = key.rsplit(".", 1)[-1]
    if leaf == BLOB_LEAF:
        return True
    return any(leaf == f"{base}{suf}"
               for base in _EXPERT_BASES for suf in _EXPERT_SUFFIXES)


def _GiB(n: int) -> float:
    return n / 2**30


# supply-side counters: the expert mirror of the kernel module's host-launch
# surface (magi2_moe_kernels._host_launches), so one graded step can show the
# pull census next to the launch census instead of inferring it from the call
# graph. Incremented on the host per call; no hot-path work beyond an int add.
_supply_counters = {"prefetch_calls": 0, "staged_rows": 0, "hold_fires": 0,
                    "release_held_calls": 0, "held_dropped": 0,
                    "release_layer_calls": 0, "supersede_discards": 0}


def reset_supply_counters() -> None:
    for k in _supply_counters:
        _supply_counters[k] = 0


def supply_counters() -> dict:
    return dict(_supply_counters)


class Magi2ExpertSource:
    """Row-addressable, lazily-opened view of the checkpoint's expert tier.

    Holds the file path and a cached header; opens the safetensors reader
    only when a fetch asks for bytes. The architecture module owns parameter
    assignment; this class is consumed by the offload-mode row supply
    (and the T3 kernel) to fault selected expert rows onto a device."""

    def __init__(self, file_path: str):
        self.file_path = file_path
        # engine path (toolkit/util/expert_io): the holder sets this from
        # model_kwargs before any forward; off means the sequential
        # get_rows caller shape below. Unproven paths do not self-enable.
        self.engine_enabled = False
        # in-flight layer staging: {prefix: {(row, device_str): {name: tensor}}}
        # tensors hold their slab references; release_layer drops the dict,
        # bytes die with the last tensor. No cross-layer retention.
        self._staged: dict = {}
        # engine placement tables for staged layers:
        # {prefix: (int64 cpu [n,4] key_id,row,addr,len, {key_id: key})}
        # -- the kernel pass T3 addressing source for layer_row_table;
        # populated only by prefetch_layer (engine path), released with the
        # staging dict.
        self._staged_tables: dict = {}
        # prefixes whose staging release_layer must not drop: a hold is
        # released by its consumer through release_held, not at the
        # forward loop boundary.
        self._held: set = set()
        # pread standard (the WeightSource default): one library handle per
        # device, no mmap; expert rows are addressed straight from the file
        # at fetch time.
        self._ws = WeightSource.open(file_path)  # validates only; reads on fetch
        self._keys: list[str] = None
        self._expert_bytes = None
        self._static_bytes = None

    # -- split accounting (drives the fit decision + load prints) ----------

    def _sizes(self):
        if self._expert_bytes is None:
            exp = sta = 0
            keys = self._ws.keys()
            for k in keys:
                start, end = self._ws.tensor_meta(k).data_offsets
                n = end - start
                if is_expert_key(k):
                    exp += n
                else:
                    sta += n
            self._expert_bytes, self._static_bytes = exp, sta
        return self._expert_bytes, self._static_bytes

    @property
    def expert_bytes(self) -> int:
        return self._sizes()[0]

    @property
    def static_bytes(self) -> int:
        return self._sizes()[1]

    def expert_keys(self) -> list[str]:
        if self._keys is None:
            self._keys = [k for k in list(self._ws.keys()) if is_expert_key(k)]
        return self._keys

    # -- layout detection (frag9 = nine tensors per layer; blob = one
    # expert-major tensor per layer; see plans/expert_repack_blob.md) --

    def _blob_layout(self):
        if not hasattr(self, "_blob_lay"):
            self._blob_lay = self._parse_blob_layout()
        return self._blob_lay

    def _parse_blob_layout(self):
        meta = self._ws._open_handle("cpu").metadata()
        raw = (meta or {}).get("aitk_expert_layout")
        if raw is None:
            return None
        try:
            lay = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"magi2: {os.path.basename(self.file_path)} has an "
                f"aitk_expert_layout metadata entry that is not valid "
                f"JSON: {e}") from e
        for k in ("align", "n_rows", "total_row_bytes", "slot_bytes",
                  "fields", "layer_prefixes"):
            if k not in lay:
                raise ValueError(f"magi2: blob layout missing {k!r}")
        if lay["slot_bytes"] != -(-lay["total_row_bytes"] // lay["align"]) \
                * lay["align"]:
            raise ValueError(
                f"magi2: blob layout slot_bytes {lay['slot_bytes']} is not "
                f"total_row_bytes {lay['total_row_bytes']} rounded to "
                f"align {lay['align']}")
        off = 0
        for f in lay["fields"]:
            if f["offset"] != off:
                raise ValueError(
                    f"magi2: blob field {f['name']} offset {f['offset']} "
                    f"!= packed position {off}")
            off += f["length"]
        if off != lay["total_row_bytes"]:
            raise ValueError(
                f"magi2: blob field lengths sum {off} != total_row_bytes")
        return lay

    def _blob_fields(self, slot_tensor, lay) -> dict:
        """Slice the nine one-row tensors out of one fetched slot (U8
        views; no copy -- the slot's slab reference keeps the bytes
        alive exactly as the nine-key contract does)."""
        slot = slot_tensor.reshape(-1)  # fault hands [1, SLOT]; slice flat
        out = {}
        for f in lay["fields"]:
            raw = slot[f["offset"]:f["offset"] + f["length"]]
            out[f["name"]] = raw.view(
                _SFT_DTYPES[f["dtype"]]).reshape([1] + f["shape"][1:])
        return out

    def expert_field_names(self) -> list[str]:
        """The nine buffer names one expert row delivers (same order
        for both layouts; layout metadata drives the blob side)."""
        lay = self._blob_layout()
        if lay is not None:
            return [f["name"] for f in lay["fields"]]
        return [f"{b}{x}" for b in _EXPERT_BASES for x in _EXPERT_SUFFIXES]

    @property
    def layout(self) -> str:
        return "blob" if self._blob_layout() is not None else "frag9"

    # -- faults (what the offload-mode row supply / T3 kernel calls) -----

    def load_rows(self, key: str, rows, device) -> torch.Tensor:
        """Selected rows of one expert tensor, with its shipped dtype and
        leading dim = len(rows). ``rows`` is a slice or a sequence of row
        indices along the E axis."""
        if not is_expert_key(key):
            raise ValueError(
                f"load_rows: {key!r} is not a tiered expert tensor; the "
                "router gate and biases are resident, not fetched here")
        return self._ws.get_rows(key, rows, device)

    def load_expert(self, moe_prefix: str, expert_id: int,
                    device) -> dict[str, torch.Tensor]:
        """All nine packed tensors of one expert (codes + block scales +
        global scales for gate/up/down) as single-row tensors, keyed by
        buffer name. This is the disk tier's fault unit: one
        expert = one set of nine row faults, ~540 KiB total.

        With the engine enabled, a staged layer hit returns from the
        prefetched slabs; a miss issues one batched engine fault (one
        slot read on the blob layout, nine ranges on frag9). Without
        the engine, the sequential get_rows shape below."""
        if self.engine_enabled:
            hit = self._staged.get(moe_prefix, {}).get(
                (int(expert_id), str(device)))
            if hit is not None:
                return dict(hit)
            lay = self._blob_layout()
            if lay is not None:
                blob_key = f"{moe_prefix}.{BLOB_LEAF}"
                by_key = self._ws.fault([blob_key], [int(expert_id)],
                                        device)
                return self._blob_fields(by_key[blob_key][0], lay)
            keys = [f"{moe_prefix}.{b}{x}"
                    for b in _EXPERT_BASES for x in _EXPERT_SUFFIXES]
            by_key = self._ws.fault(keys, [int(expert_id)], device)
            return {f"{b}{x}": by_key[f"{moe_prefix}.{b}{x}"][0]
                    for b in _EXPERT_BASES for x in _EXPERT_SUFFIXES}
        out: dict[str, torch.Tensor] = {}
        for base in _EXPERT_BASES:
            for suf in _EXPERT_SUFFIXES:
                name = f"{base}{suf}"
                out[name] = self.load_rows(
                    f"{moe_prefix}.{name}", [expert_id], device)
        return out

    # -- layer staging (engine path; called by the MoE forward) ----------

    def prefetch_layer(self, moe_prefix: str, rows, device,
                       hold: bool = False) -> None:
        """Stage a layer's active experts with ONE batched engine fault.
        Called by CoreMultiHeadMoE.forward once the router CSR has
        deduplicated the set; bytes live in transfer slabs held by the
        returned tensors until release_layer drops this dict.

        The prefix's staging dict is replaced wholesale, never merged
        into, so a hold left over from an earlier step cannot survive
        into the new one. ``hold=True`` records the prefix as held:
        release_layer then no-ops on it and the consumer drops it via
        release_held once its row loop has consumed the slabs. The hold
        governs transfer-slab lifetime only (consumer-released, keyed by
        prefix); it is not component residency."""
        lay = self._blob_layout()
        if lay is not None:
            names = [f["name"] for f in lay["fields"]]
            keys = [f"{moe_prefix}.{BLOB_LEAF}"]
        else:
            names = [f"{b}{x}" for b in _EXPERT_BASES
                     for x in _EXPERT_SUFFIXES]
            keys = [f"{moe_prefix}.{n}" for n in names]
        rows_n = sorted({int(r) for r in rows})
        if not rows_n:
            return
        table, by_key, kid_map = self._ws.fault_table(keys, rows_n, device)
        _supply_counters["prefetch_calls"] += 1
        _supply_counters["staged_rows"] += len(rows_n)
        dev_tag = str(device)
        staged: dict = {}
        if lay is not None:
            for i, r in enumerate(rows_n):
                staged[(r, dev_tag)] = self._blob_fields(
                    by_key[f"{moe_prefix}.{BLOB_LEAF}"][i], lay)
        else:
            for i, r in enumerate(rows_n):
                staged[(r, dev_tag)] = {
                    n: by_key[f"{moe_prefix}.{n}"][i] for n in names}
        self._staged[moe_prefix] = staged
        self._staged_tables[moe_prefix] = (table, kid_map)
        if hold:
            self._held.add(moe_prefix)
            _supply_counters["hold_fires"] += 1
        else:
            # a fresh unheld stage supersedes any hold still outstanding
            # for this prefix (a step that died between recompute and
            # its backward), so a stale mark cannot pin the set forever
            if moe_prefix in self._held:
                _supply_counters["supersede_discards"] += 1
            self._held.discard(moe_prefix)

    def release_layer(self, moe_prefix: str) -> None:
        """Drop the layer's staging references (end of one row loop).
        A held prefix is left in place: its consumer owns the release
        through release_held."""
        if moe_prefix in self._held:
            return
        self._staged.pop(moe_prefix, None)
        self._staged_tables.pop(moe_prefix, None)
        _supply_counters["release_layer_calls"] += 1

    def release_held(self, moe_prefix: str) -> None:
        """Release a hold and drop the layer's staging references. The
        consumer of a held prefetch calls this once its row loop is
        done; a no-op when the prefix holds nothing, so it is safe to
        call unconditionally."""
        was_held = moe_prefix in self._held
        self._held.discard(moe_prefix)
        self._staged.pop(moe_prefix, None)
        self._staged_tables.pop(moe_prefix, None)
        _supply_counters["release_held_calls"] += 1
        if was_held:
            _supply_counters["held_dropped"] += 1

    # -- tier address table (kernel pass T2) --------------------------------

    def layer_row_table(self, moe_prefix: str, rows, device,
                        attached: dict | None = None):
        """Device int64 (row, field) -> (address, byte length) table: the
        ONLY addressing interface the expert kernels see, tier-agnostic by
        construction. Holds no policy: it never fetches, caches, or extends
        any lifetime -- a missing staged row raises instead of re-faulting.

        Supplies: engine-staged slab row units (the ``_staged`` entries
        after ``prefetch_layer``), or the nine attached module tensors of
        resident mode passed in ``attached`` (whole [E, ...] tensors; the
        row address is header-derived stride arithmetic, never a constant).
        Returns ``(table, rows_n, names, keepalive)`` -- keepalive pins the
        tensors whose addresses the table carries; slabs stay owned by
        ``_staged``/the module exactly as before."""
        rows_n = sorted({int(r) for r in rows})
        if not rows_n:
            raise ValueError("magi2: layer_row_table called with no rows")
        names = self.expert_field_names()
        dev_tag = str(device)
        ent: list[int] = []
        keep: list[torch.Tensor] = []
        if attached is not None:
            if sorted(attached) != sorted(names):
                raise ValueError(
                    f"magi2: attached table supply must carry exactly the "
                    f"nine tier fields; got {sorted(attached)}")
            for r in rows_n:
                if r < 0 or r >= self._E_from(attached[names[0]]):
                    raise ValueError(
                        f"magi2: row {r} outside the leading E axis")
                for n in names:
                    t = attached[n]
                    if not t.is_cuda:
                        raise ValueError(
                            f"magi2: attached field {n} is not on device; "
                            "the table addresses device bytes only")
                    row_bytes = (t.numel() // t.shape[0]) * t.element_size()
                    ent += [t.data_ptr() + r * row_bytes, row_bytes]
                    keep.append(t)
        else:
            staged = self._staged.get(moe_prefix, {})
            st = self._staged_tables.get(moe_prefix)
            if st is None:
                raise RuntimeError(
                    f"magi2: layer_row_table: no engine placement table for "
                    f"{moe_prefix}; prefetch_layer (engine path) must have "
                    "staged this layer -- the table never triggers a fetch "
                    "and there is no silent re-fault or pointer-guess path")
            table, kid_map = st
            name_to_kid = {k.rsplit(".", 1)[-1]: kid
                           for kid, k in kid_map.items()}
            placed = {(int(r), int(kid)): (int(a), int(l))
                      for kid, r, a, l in table.tolist()}
            for r in rows_n:
                hit = staged.get((r, dev_tag))
                if hit is None:
                    raise RuntimeError(
                        f"magi2: layer_row_table: row {r} of {moe_prefix} "
                        f"is not staged on {dev_tag}; prefetch_layer must "
                        "deliver the bytes -- the table never triggers a "
                        "fetch and there is no silent re-fault path")
                for n in names:
                    placed_ent = placed.get((r, name_to_kid.get(n)))
                    if placed_ent is None:
                        raise RuntimeError(
                            f"magi2: layer_row_table: engine table has no "
                            f"entry for row {r} field {n} of {moe_prefix} "
                            f"(key_id {name_to_kid.get(n)}) -- placement "
                            "mismatch, refusing to address")
                    addr, nbytes = placed_ent
                    t = hit[n]
                    tensor_bytes = t.numel() * t.element_size()
                    if tensor_bytes != nbytes:
                        raise RuntimeError(
                            f"magi2: layer_row_table: engine length "
                            f"{nbytes} != delivered tensor length "
                            f"{tensor_bytes} for row {r} field {n} -- "
                            "placement disagrees with delivery, refusing")
                    ent += [addr, nbytes]
                    keep.append(t)
        table = torch.tensor(ent, dtype=torch.int64,
                             device=device).reshape(len(rows_n) * len(names), 2)
        return table, rows_n, names, keep

    @staticmethod
    def _E_from(t: torch.Tensor) -> int:
        if t.dim() == 0:
            raise ValueError("magi2: attached tier field must have an E axis")
        return t.shape[0]

    # -- fit decision ------------------------------------------------------

    def refuse_if_no_fit(self, device, *, want_resident: bool) -> None:
        """Loud refusal when a whole-model RESIDENT load cannot fit the
        detected card. Uses only runtime-reported total memory (no hardcoded
        machine capacity). Offload mode always fits (static resident +
        experts on disk), so it is not gated here; neither is a non-CUDA
        device -- the fit question is about VRAM, and there is none."""
        if not want_resident:
            return
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return
        total_bytes, _ = torch.cuda.mem_get_info(dev)
        cap = torch.cuda.get_device_properties(dev).total_memory
        need = self.expert_bytes + self.static_bytes
        # leave headroom for activations/optimizer: this gate is only about
        # the WEIGHTS fitting at all; anything tighter is a live-run OOM.
        if need > cap:
            raise RuntimeError(
                f"magi2: resident transformer load needs {_GiB(need):.1f} GiB "
                f"of weights ({_GiB(self._expert_bytes):.1f} GiB experts + "
                f"{_GiB(self._static_bytes):.1f} GiB static) but the detected "
                f"device has only {_GiB(cap):.1f} GiB total "
                f"({_GiB(total_bytes):.1f} GiB free). Set "
                "model_kwargs.expert_offload=true to keep the static portion "
                "resident and address experts from disk.")
