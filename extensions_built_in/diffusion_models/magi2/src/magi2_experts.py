"""MAGI-2 expert tier: row-addressable access to the checkpoint's packed
nvfp4 expert tables.

The MoE expert weights are ~56.95 GiB of the 66.90 GiB file (85.1%); a
training step touches only the expert rows the router hits. This module is
the addressing + fault layer that makes an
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

This file answers "give me expert row(s) r of layer L on device D" and
"how big is the static vs expert split" and holds the per-layer staging
dicts; the engine owns the residency pool arenas and state (membership,
slots, admission -- see setup_pools). It also refuses, loudly, when a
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
# tools/repack_magi2_experts.py; the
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


class Magi2ExpertSource:
    """Row-addressable, lazily-opened view of the checkpoint's expert tier.

    Holds the file path and a cached header; opens the safetensors reader
    only when a fetch asks for bytes. The architecture module owns parameter
    assignment; this class is consumed by the offload-mode row supply
    (and the grouped expert kernels) to fault selected expert rows onto a
    device."""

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
        # -- the addressing source for layer_row_table;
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
        self._prefix_keys: dict = None
        self._expert_bytes = None
        self._static_bytes = None
        # residency pools (gpu/cpu tiers): {prefix: pool_handle | None} once
        # setup_pools ran; None = pools off. The engine allocates and owns
        # both arenas plus every dynamic part -- membership, slot cursors,
        # sticky admission (see ei_pool_attach).
        self._pools: dict = None
        self._layer_handles: dict = {}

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

    def register_engine_keys(self) -> None:
        """Register the whole expert key set with the engine once, before
        any fault; the engine owns the name/geometry registry."""
        keys = self.expert_keys()
        if keys:
            self._ws._engine_register_many(keys)
        n = int(getattr(self, "debug_max_active", 0) or 0)
        if n:
            self._ws._engine().set_debug_max_active(n)
        self._register_engine_layers()

    def _register_engine_layers(self) -> None:
        prefixes = self._layer_prefixes()
        if not prefixes:
            return
        lay = self._blob_layout()
        specs = []
        meta = []
        for p in prefixes:
            fields, _slot = self._field_geometry(p)
            key_ids = [self._ws._engine_register(k)[0]
                       for (k, _n, _o, _b) in fields]
            if lay is not None:
                foff = [int(f["offset"]) for f in lay["fields"]]
                flen = [int(f["length"]) for f in lay["fields"]]
                n_fields = len(foff)
            else:
                foff = []
                flen = []
                n_fields = len(key_ids)
            specs.append((p, key_ids, foff, flen))
            meta.append((p, n_fields))
        ids = self._ws._engine().register_layers(specs)
        self._layer_handles = {
            p: (int(lid), nf) for (p, nf), lid in zip(meta, ids)}

    # -- layout detection (frag9 = nine tensors per layer; blob = one
    # expert-major tensor per layer) --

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

    # -- faults (what the offload-mode row supply / grouped kernels call) -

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
        else:
            # a fresh unheld stage supersedes any hold still outstanding
            # for this prefix (a step that died between recompute and
            # its backward), so a stale mark cannot pin the set forever
            self._held.discard(moe_prefix)

    def prefetch_layer_csr(self, moe_prefix: str, gather_ids,
                           expert_offsets, device,
                           hold: bool = False, lease: bool = False) -> int:
        """Stage a layer's active experts straight from the router's CSR
        pair: the active-row derivation, the fault, and the kernel
        addressing table all happen in the engine (``ei_fault_from_csr_
        tables``), so no host-side sync or accounting precedes the row
        supply. Same staging contract as ``prefetch_layer`` (wholesale
        replace, hold handshake) and the same residency behaviour: gpu-pool
        rows serve as descriptors, cpu-pool rows serve by memcpy from
        pinned RAM into a transient slab, and only rows in neither pool
        read the fd. Returns the staged row count."""
        if lease:
            lh = self._layer_handles.get(moe_prefix)
            if lh is not None:
                layer_id, n_fields = lh
                table, rowmap, n_active, batch_lease = (
                    self._ws.fault_from_csr_layer_tables_lease_async(
                        layer_id, gather_ids, expert_offsets, device, n_fields,
                        streaming=(self._pools is None)))
                self._staged.pop(moe_prefix, None)
                self._staged_tables[moe_prefix] = (table, rowmap, n_active,
                                                   batch_lease)
                if hold:
                    self._held.add(moe_prefix)
                else:
                    self._held.discard(moe_prefix)
                return n_active
        lay = self._blob_layout()
        if lay is not None:
            names = [f["name"] for f in lay["fields"]]
            keys = [f"{moe_prefix}.{BLOB_LEAF}"]
        else:
            names = [f"{b}{x}" for b in _EXPERT_BASES
                     for x in _EXPERT_SUFFIXES]
            keys = [f"{moe_prefix}.{n}" for n in names]
        if lay is not None and lease:
            fields = lay["fields"]
            table, rowmap, n_active, batch_lease = (
                self._ws.fault_from_csr_device_tables_blob_lease(
                    keys[0], [f["offset"] for f in fields],
                    [f["length"] for f in fields], gather_ids,
                    expert_offsets, device))
            self._staged.pop(moe_prefix, None)
            self._staged_tables[moe_prefix] = (table, rowmap, n_active,
                                               batch_lease)
            if hold:
                self._held.add(moe_prefix)
            else:
                self._held.discard(moe_prefix)
            return n_active
        if lay is not None:
            # blob layout legacy non-kernel path: one key carries the whole
            # slot; keep the host placement table (2-tuple) for layer_row_table
            table, by_key, kid_map = self._ws.fault_from_csr_table(
                keys, gather_ids, expert_offsets, device)
            staged_tables = (table, kid_map)
        elif lease:
            table, rowmap, n_active, batch_lease = (
                self._ws.fault_from_csr_device_tables_lease(
                    keys, gather_ids, expert_offsets, device))
            self._staged.pop(moe_prefix, None)
            self._staged_tables[moe_prefix] = (table, rowmap, n_active,
                                               batch_lease)
            if hold:
                self._held.add(moe_prefix)
            else:
                self._held.discard(moe_prefix)
            return n_active
        else:
            table, rowmap, n_active, by_key = (
                self._ws.fault_from_csr_device_tables(
                    keys, gather_ids, expert_offsets, device))
            # engine-written device addressing (table pass); the delivered
            # tensors in _staged pin the slabs the table addresses
            staged_tables = (table, rowmap, n_active)
        rows_d = by_key[keys[0]]
        dev_tag = str(device)
        staged: dict = {}
        if lay is not None:
            for r in sorted(int(x) for x in rows_d):
                staged[(r, dev_tag)] = self._blob_fields(
                    rows_d[r], lay)
        else:
            field_dicts = {n: by_key[f"{moe_prefix}.{n}"] for n in names}
            for r in sorted(int(x) for x in field_dicts[names[0]]):
                staged[(r, dev_tag)] = {n: field_dicts[n][r] for n in names}
        self._staged[moe_prefix] = staged
        # sticky-on-use admission runs INSIDE the engine fault (ei_pool_attach
        # cursors): rows this fault read from the fd landed in the layer's
        # arenas and were marked resident there -- nothing to do per step.
        self._staged_tables[moe_prefix] = staged_tables
        if hold:
            self._held.add(moe_prefix)
        else:
            self._held.discard(moe_prefix)
        return len(rows_d)

    def kernel_tables(self, moe_prefix: str, device):
        """The grouped kernels' addressing, as the engine wrote it:
        ``(table, rowmap, n_active, keep)``. table is the device int64
        ``(n_active*9, 2)`` placement the CSR fault emitted (slice of the
        engine-filled buffer); keep pins the delivered tensors (and with
        them the slabs) across the launches. Raises when the layer was
        not staged through the table pass -- this never fetches."""
        st = self._staged_tables.get(moe_prefix)
        if st is None or len(st) not in (3, 4):
            raise RuntimeError(
                f"magi2: kernel_tables: no engine table for {moe_prefix}; "
                "prefetch_layer_csr (table pass) must have staged this "
                "layer -- there is no silent re-fault path")
        if len(st) == 4:
            table, rowmap, n_active, lease = st
            keep = lease
        else:
            table, rowmap, n_active = st
            keep = [t for d in self._staged.get(moe_prefix, {}).values()
                    for t in (d.values() if isinstance(d, dict) else [d])]
        nf = len(self.expert_field_names())
        return table[:n_active * nf], rowmap, n_active, keep

    def drain_census(self) -> dict:
        """All layer census records of the last forward, drained in one
        call from the engine (prefix -> active rows)."""
        eng = getattr(self._ws, "_ei_engine", None)
        if eng is None:
            return {}
        out = {}
        for key_name, rows in eng.drain_census():
            prefix = key_name.rsplit(".", 1)[0] if "." in key_name else key_name
            out[prefix] = [int(r) for r in rows]
        return out

    def set_census(self, on: bool) -> None:
        """Arm/disarm the engine's CSR census recording (the routing-trace
        feed; the fault path pays nothing while disarmed). Called from the
        trainer's trace block before the first fault of the step, so it
        brings the engine up: an arm that skipped a not-yet-created engine
        would leave the traced steps with no record."""
        if not on:
            eng = getattr(self._ws, "_ei_engine", None)
            if eng is not None:
                eng.set_census(False)
            return
        self._ws._engine().set_census(True)

    def release_layer(self, moe_prefix: str) -> None:
        """Drop the layer's staging references (end of one row loop).
        A held prefix is left in place: its consumer owns the release
        through release_held."""
        if moe_prefix in self._held:
            return
        self._staged.pop(moe_prefix, None)
        self._staged_tables.pop(moe_prefix, None)

    def release_held(self, moe_prefix: str) -> None:
        """Release a hold and drop the layer's staging references. The
        consumer of a held prefetch calls this once its row loop is
        done; a no-op when the prefix holds nothing, so it is safe to
        call unconditionally."""
        self._held.discard(moe_prefix)
        self._staged.pop(moe_prefix, None)
        self._staged_tables.pop(moe_prefix, None)

    # -- residency pools (gpu/cpu tiers) ----------------------------------
    #
    # Two non-overlapping pools hold packed expert rows out of NVMe's way:
    # the gpu pool keeps rows resident in VRAM (the only expert bytes that
    # occupy the card permanently); the cpu pool keeps them in a pinned host
    # arena, and faults stage those rows through transient slabs while in
    # use. Rows in neither pool fault from the fd as before. The engine owns
    # all pool state, arenas, slot assignment, sticky admission and handles
    # (see ei_pool_attach); this section converts GB to per-layer row
    # budgets and calls the engine. Budgets arrive in GB (float) and divide
    # evenly across the model's MoE layers, with the whole-row remainder
    # landing on the last layer.

    _GiB = 2**30

    def _layer_prefixes(self) -> list[str]:
        prefixes = {k.rsplit(".", 1)[0] for k in self.expert_keys()}

        def _order(p: str):
            # forward layer order: the trailing numeric path segment, so
            # block.layers.10... follows block.layers.9... (a lexicographic
            # sort ends at .9 and misplaces the budget remainder)
            for seg in reversed(p.split(".")):
                if seg.isdigit():
                    return (int(seg), p)
            return (float("inf"), p)

        return sorted(prefixes, key=_order)

    def _prefix_keys_index(self) -> dict:
        if self._prefix_keys is None:
            idx: dict = {}
            for k in self.expert_keys():
                idx.setdefault(k.rsplit(".", 1)[0], []).append(k)
            self._prefix_keys = idx
        return self._prefix_keys

    def _field_geometry(self, prefix: str):
        """[(key, name, offset, row_bytes)] for one layer in field order,
        plus the packed slot size. Blob: one key holding the whole slot;
        frag9: nine keys packed into one contiguous slot."""
        if prefix not in self._prefix_keys_index():
            raise ValueError(
                f"magi2: {prefix!r} has no tiered expert keys in "
                f"{os.path.basename(self.file_path)}")
        lay = self._blob_layout()
        if lay is not None:
            key = f"{prefix}.{BLOB_LEAF}"
            _kid, _meta, row_bytes = self._ws._engine_register(key)
            return [(key, BLOB_LEAF, 0, row_bytes)], row_bytes
        fields = []
        off = 0
        for name in self.expert_field_names():
            key = f"{prefix}.{name}"
            _kid, _meta, row_bytes = self._ws._engine_register(key)
            fields.append((key, name, off, row_bytes))
            off += row_bytes
        return fields, off

    def _pool_budget(self, gb: float, n_layers: int, slot_bytes: int) -> list[int]:
        """Rows per layer for a GB budget, remainder whole rows to the last
        layer in forward order (so the backward reaches them first)."""
        if gb <= 0:
            return [0] * n_layers
        total_rows = int(gb * self._GiB) // slot_bytes
        per = total_rows // n_layers
        rows = [per] * n_layers
        if rows:
            rows[-1] += total_rows - per * n_layers
        return rows

    def setup_pools(self, gpu_gb: float, cpu_gb: float, device) -> bool:
        """Size and enable the two pools for this file's MoE layers. Zero
        budget on both sides leaves the tier off. Refuses loudly when the
        engine path is off: residency lives in the engine, so a non-engine
        reader could never consult it."""
        gpu_gb = float(gpu_gb)
        cpu_gb = float(cpu_gb)
        if gpu_gb < 0 or cpu_gb < 0:
            raise ValueError(
                f"magi2: negative pool budget gpu_gb={gpu_gb} cpu_gb={cpu_gb}")
        if self._pools is not None:
            raise RuntimeError("magi2: setup_pools called twice")
        if gpu_gb == 0.0 and cpu_gb == 0.0:
            return False
        if not self.engine_enabled:
            raise RuntimeError(
                "magi2: expert pools need expert_engine=true -- residency is "
                "tracked by the engine and the legacy get_rows path would "
                "silently ignore the pools")
        prefixes = self._layer_prefixes()
        if not prefixes:
            raise RuntimeError(
                "magi2: setup_pools found no tiered expert keys to pool")
        _fields, slot_bytes = self._field_geometry(prefixes[0])
        for p in prefixes[1:]:
            _f2, slot2 = self._field_geometry(p)
            if slot2 != slot_bytes:
                raise RuntimeError(
                    f"magi2: pool slot_bytes mismatch across layers "
                    f"({prefixes[0]}={slot_bytes}, {p}={slot2})")
        gpu_rows = self._pool_budget(gpu_gb, len(prefixes), slot_bytes)
        cpu_rows = self._pool_budget(cpu_gb, len(prefixes), slot_bytes)
        if sum(gpu_rows) == 0 and sum(cpu_rows) == 0:
            raise ValueError(
                f"magi2: pool budgets below one row: gpu_gb={gpu_gb} "
                f"cpu_gb={cpu_gb} slot_bytes={slot_bytes}")
        self._pools = {}
        eng = self._ws._engine()
        for i, p in enumerate(prefixes):
            fields, sb = self._field_geometry(p)
            key_ids = [self._ws._engine_register(k)[0]
                       for (k, _n, _o, _b) in fields]
            handle = None
            if gpu_rows[i] or cpu_rows[i]:
                handle = eng.pool_attach(
                    key_ids, [f[2] for f in fields], sb,
                    gpu_rows[i], cpu_rows[i])
            self._pools[p] = handle
        print(
            f"magi2: expert pools on: layout={self.layout} "
            f"slot_bytes={slot_bytes} layers={len(prefixes)} "
            f"gpu {gpu_gb:g} GB -> {gpu_rows[0]} rows/layer"
            f"{'+' + str(gpu_rows[-1] - gpu_rows[0]) + ' on last' if len(set(gpu_rows)) > 1 else ''}, "
            f"cpu {cpu_gb:g} GB -> {cpu_rows[0]} rows/layer"
            f"{'+' + str(cpu_rows[-1] - cpu_rows[0]) + ' on last' if len(set(cpu_rows)) > 1 else ''}")
        return True

    def add_pool_rows(self, moe_prefix: str, rows, tier: int) -> int:
        """Admit expert rows to a pool now (the expert_residency_list
        pre-load): one batched engine fd read fills the engine-owned arena
        slots and marks them resident -- the same admission the sticky path
        applies inside faults. Rows already resident are refused; pools are
        non-overlapping and static this round (no eviction)."""
        if self._pools is None:
            raise RuntimeError("magi2: add_pool_rows before setup_pools")
        if tier not in (1, 2):
            raise ValueError(f"magi2: bad pool tier {tier}")
        if moe_prefix not in self._pools:
            raise ValueError(f"magi2: {moe_prefix!r} is not a pooled layer")
        handle = self._pools[moe_prefix]
        if handle is None:
            raise RuntimeError(
                f"magi2: tier {tier} pool is off for {moe_prefix} "
                "(budget 0); check the expert_gpu_gb/expert_cpu_gb split")
        rows = [int(r) for r in rows]
        if not rows:
            return 0
        return self._ws._engine().pool_prefill(handle, rows, tier)

    def pool_rows(self, moe_prefix: str, tier: int) -> list[int]:
        """The rows held in one pool of one layer, in admission (slot)
        order (engine record; diagnostics/suites)."""
        if self._pools is None or moe_prefix not in self._pools:
            return []
        handle = self._pools[moe_prefix]
        if handle is None:
            return []
        _rc, rows = self._ws._engine().pool_rows(handle, tier)
        return [int(r) for r in rows]

    def release_pools(self) -> None:
        """Clear the engine's residency and pool state, freeing the
        engine-owned tier arenas."""
        if self._pools is None:
            return
        gpu = sum(len(self.pool_rows(p, 1)) for p in self._pools)
        cpu = sum(len(self.pool_rows(p, 2)) for p in self._pools)
        print(f"magi2: expert pools drained: {gpu} gpu rows / {cpu} cpu rows "
              f"across {len(self._pools)} layers")
        self._ws._engine().residency_clear()
        self._pools = None

    def drain(self) -> None:
        """Job teardown: drop every staging reference first (a delivered
        tensor may still be addressing arena bytes through a resident
        descriptor), then clear marks and release the arenas."""
        self._staged.clear()
        self._staged_tables.clear()
        self._held.clear()
        self.release_pools()
        eng = getattr(self._ws, "_ei_engine", None)
        if eng is not None:
            eng.trim_slabs()

    # -- tier address table --------------------------------------------------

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
            if len(st) == 3:
                raise RuntimeError(
                    f"magi2: layer_row_table: {moe_prefix} was staged by "
                    "the CSR table pass; its addressing lives on device -- "
                    "use kernel_tables(), this host round-trip serves only "
                    "the legacy row-list prefetch")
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
