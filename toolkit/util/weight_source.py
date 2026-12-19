"""Weight placement primitive.

One reader with explicit placement control — on disk until read, cpu, or
gpu — and a queryable location; every new consumer goes through it instead
of growing another bespoke loader.

    src = WeightSource.open(path)        # nothing read yet: tensors stay on disk
    src.get(key, device)                 # fault one tensor where wanted
    src.get_rows(key, rows, device)      # fault selected leading-dim rows
    src.materialize(device) -> dict      # whole file; peak ram = largest
                                         # tensor (gpu) or the whole file
                                         # (cpu -- opt-in allow_cpu=True)
    src.prefetch(plan, device=...)       # library PrefetchLoader (take/names)
    src.tensor_meta(key)                 # dtype/shape/data_offsets, no data

The read path is safetensors with ``backend="pread"``: the file is never
memory-mapped and header meta/keys come from one memoized handle.
Whole-tensor reads stage host-side at exactly one tensor and copy
synchronously to the gpu (the device-handle path's async H2D backlog grew
host use to model size on fast disks -- see get). Row faults read only the
requested ranges with exact-offset pread(2) on a plain fd (the library
pread backend answers slicing with whole-tensor reads and aborts the
process on tensors larger than ram, so row addressing stays fork-side).
Overlapped bulk loads are the library prefetch loader's job -- its pinned
staging pool is bounded by design. Truncated files fail loud before any
read: the library validates header coverage when the handle opens, and the
row path repeats it once per source.

Location is queryable: tensors answer via .device. Dtype is never cast;
storage is exactly as shipped — fp8/E4M3 codes and U8 never round-trip
through float32 at read time.
"""

import os
import struct
from collections import namedtuple

import torch

from toolkit.paths import MODELS_PATH

# safetensors header dtype strings -> torch dtypes (the row path builds its
# tensors straight from header meta)
_SFT_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}

# bytes per element per safetensors header dtype -- element_size() answers
# from this table instead of building a dummy tensor per call; derived from
# _SFT_DTYPES so the two tables cannot drift
_SFT_ELEM_SIZES = {
    name: torch.tensor([], dtype=dt).element_size()
    for name, dt in _SFT_DTYPES.items()
}

# public header record: dtype is the safetensors format string ("F8_E4M3"
# etc.), data_offsets are (start, end) within the data section — the same
# tuple the library's get_tensor_meta answers with.
TensorLayout = namedtuple("TensorLayout", "dtype shape data_offsets")


class WeightSource:
    """A safetensors checkpoint exposed with explicit device placement."""

    def __init__(self, file_path: str):
        self.file_path = file_path
        self._handles = {}  # device string -> safe_open pread handle
        self.engine_backend = "auto"
        self.engine_slab_bytes = 0
        self.engine_ring_depth = 0

    def configure_engine(self, backend="auto", slab_bytes=0, ring_depth=0):
        self.engine_backend = str(backend)
        self.engine_slab_bytes = int(slab_bytes)
        self.engine_ring_depth = int(ring_depth)

    # -- construction ---------------------------------------------------

    @classmethod
    def resolve(cls, ref: str, category: str, token=None) -> "WeightSource":
        """Resolve a weight reference to a local file: an existing local
        path, the settings models path (local_dir layout, then bare
        filename), or the hub -- downloaded into MODELS_PATH/<category>/,
        never the system hf cache. That download policy is the contract for
        every weight fetch in the toolkit: 'settings value if set, system
        cache only when it is not'."""
        if os.path.isfile(ref):
            return cls(ref)
        splits = ref.split("/")
        if len(splits) < 3:
            raise ValueError(
                f"Invalid weight reference: {ref!r}. Must be a local file or "
                "'org/repo/filename.safetensors'."
            )
        rel_path = "/".join(splits[2:])
        filename = splits[-1]
        for candidate in (
            os.path.join(MODELS_PATH, rel_path),
            os.path.join(MODELS_PATH, filename),
        ):
            if os.path.isfile(candidate):
                return cls(candidate)
        import huggingface_hub
        from huggingface_hub import constants as _hub_constants

        # Transport selection belongs to the hub: it downloads through
        # HF_ENDPOINT and uses xet whenever that endpoint advertises xet
        # metadata (X-Xet-Hash on the HEAD response), falling back to plain
        # HTTP when it does not. The 50 GB preflight in http_get exists
        # because huggingface.co's CDN cannot serve files over 50 GB by
        # plain HTTP, so on huggingface.co xet is the only valid transport
        # and the preflight must stay. This machine boxes hub downloads to
        # the mirror: when the endpoint is not huggingface.co and the mirror
        # carries no xet metadata, the plain-HTTP fallback is the correct
        # path, so lift the preflight for the duration of this download.
        # The fallback keeps its own fail-loud guarantees: http_get
        # verifies the received byte count against the HEAD Content-Length
        # and streams into a unique tmp file with atomic move (a partial
        # never lands at the destination).
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        if endpoint.rstrip("/") != "https://huggingface.co":
            print(
                f"WeightSource: downloading {ref} through HF_ENDPOINT "
                f"({endpoint}); xet if the endpoint advertises it, "
                "otherwise plain HTTP (mirror preflight lifted for this "
                "download).")
            _saved_max = _hub_constants.MAX_HTTP_DOWNLOAD_SIZE
            _hub_constants.MAX_HTTP_DOWNLOAD_SIZE = 1000 * 1000 * 1000 * 1000
            try:
                path = huggingface_hub.hf_hub_download(
                    repo_id="/".join(splits[:2]),
                    filename=rel_path,
                    token=token,
                    local_dir=os.path.join(MODELS_PATH, category),
                )
            finally:
                _hub_constants.MAX_HTTP_DOWNLOAD_SIZE = _saved_max
        else:
            path = huggingface_hub.hf_hub_download(
                repo_id="/".join(splits[:2]),
                filename=rel_path,
                token=token,
                local_dir=os.path.join(MODELS_PATH, category),
            )
        return cls(path)

    @classmethod
    def open(cls, file_path: str) -> "WeightSource":
        """Validate the file, read nothing. Tensors stay on disk
        until get()/get_rows()/materialize() asks for them."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(file_path)
        return cls(file_path)

    # -- inspection -----------------------------------------------------

    def keys(self) -> list:
        return list(self._open_handle("cpu").keys())

    @property
    def data_start(self) -> int:
        """Absolute byte offset of the data section (8 + header length).
        Reads only the 8-byte prefix."""
        if getattr(self, "_data_start", None) is None:
            with open(self.file_path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
            self._data_start = 8 + n
        return self._data_start

    def tensor_meta(self, key: str) -> TensorLayout:
        """dtype/shape/data_offsets of one tensor, answered from the header
        with no data read. dtype is the safetensors format string."""
        meta = self._open_handle("cpu").get_tensor_meta(key)
        return TensorLayout(meta.dtype, list(meta.shape),
                            tuple(meta.data_offsets))

    def element_size(self, key: str) -> int:
        """Bytes per element of one tensor, from its header dtype."""
        return _SFT_ELEM_SIZES[self.tensor_meta(key).dtype]

    # -- reading --------------------------------------------------------

    def get(self, key: str, device) -> torch.Tensor:
        """Fault a single tensor onto ``device``.

        Whole-tensor reads go through the fork fd with exact-offset
        pread(2), never the library handle: the pread backend stages every
        tensor it reads into process heap while the handle lives
        (measured: a 9.94 GiB static load held 7+ GiB anon through the
        device handle AND the cpu handle alike; a one-row get_slice read
        the whole 537 MB fixture). The handle serves keys, meta, and
        prefetch only. fd reads bound host use at the largest single
        tensor -- the profile the retired seek reader measured at
        0.59 GiB."""
        t = self._read_tensor(key)
        if device is None:
            return t
        return t.to(self._canon(device))

    def _pread_into(self, fd: int, view, offset: int, what: str) -> None:
        """Fill EXACTLY ``len(view)`` writable bytes at ``offset``, looping:
        a single pread(2) returns at most MAX_RW_COUNT (2**31-2048) bytes,
        so one call silently truncates any range over 2 GiB. readv fills
        the caller's buffer in place -- no second transient copy of a
        multi-GB buffer. Shared by the whole-tensor and row paths."""
        size = len(view)
        got = 0
        while got < size:
            n = os.preadv(fd, [view[got:]], offset + got)
            if n == 0:
                raise OSError(
                    f"pread: {what}: EOF after {got}/{size} bytes at "
                    f"offset {offset} (truncated file?)")
            got += n

    def _read_tensor(self, key: str) -> torch.Tensor:
        """Whole-tensor read: one exact range, pread(2) on the plain fd
        straight into one writable bytearray, wrapped at shipped dtype and
        shape. frombuffer takes the bytearray without a copy, so the
        caller's .to(device) is the only full-size copy past the kernel.
        No mmap, no library heap."""
        meta = self.tensor_meta(key)
        start, end = meta.data_offsets
        self._ensure_covered()
        size = end - start
        buf = bytearray(size)
        self._pread_into(self._row_fd(), memoryview(buf),
                         self.data_start + start, f"get: {key}")
        dtype = _SFT_DTYPES[meta.dtype]
        return torch.frombuffer(buf, dtype=dtype).reshape(meta.shape)

    def get_rows(self, key: str, rows, device) -> torch.Tensor:
        """Fault SELECTED ROWS of a leading-indexable tensor onto ``device``.

        ``rows`` is a slice or a sequence of row indices along dim 0. The
        row bytes are contiguous, so this reads only ``len(rows)`` ranges
        with exact-offset pread(2) on a plain fd -- no whole-tensor
        staging, no mmap of the checkpoint. Each row is pread straight
        into its slot in the destination tensor (one kernel fill per row,
        no per-row host buffer), so the .to(device) is the only full-size
        copy. A truncated file fails loud before any row read (one-time
        header-coverage gate).
        Same bytes and dtype as ``get(key)[rows]``. This is the primitive
        the magi2 expert tier addresses with: expert id IS the row index,
        so a router hit costs one row read, not a tensor read."""
        meta = self.tensor_meta(key)
        shape = meta.shape
        if not shape:
            raise ValueError(f"get_rows: {key} is a scalar, has no rows")
        n_rows = shape[0]
        if isinstance(rows, slice):
            idx = list(range(*rows.indices(n_rows)))
        else:
            idx = [int(r) if int(r) >= 0 else int(r) + n_rows for r in rows]
        for r in idx:
            if not 0 <= r < n_rows:
                raise IndexError(
                    f"get_rows: {key} row {r} out of range [0, {n_rows})")
        self._ensure_covered()
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_bytes = row_elems * _SFT_ELEM_SIZES[meta.dtype]
        base = self.data_start + meta.data_offsets[0]
        dtype = _SFT_DTYPES[meta.dtype]
        out = torch.empty(len(idx), *shape[1:], dtype=dtype)
        if idx:
            fd = self._row_fd()
            dest = memoryview(out.view(torch.uint8).flatten().numpy())
            for i, r in enumerate(idx):
                self._pread_into(fd, dest[i * row_bytes:(i + 1) * row_bytes],
                                 base + r * row_bytes,
                                 f"get_rows: {key} row {r}")
        if device is not None:
            out = out.to(self._canon(device))
        return out

    # -- batched expert faults (toolkit/util/expert_io engine) ---------
    #
    # The engine is the sanctioned batched read path: one call faults N
    # rows x M keys (or derives active rows from a router CSR pair) through
    # io_uring, preadv pool, or direct cuFile; GPU delivery uses staging
    # slabs or direct-device slabs with engine-owned tables/leases. See
    # docs/guide/expert-io--engine-interface.md. get_rows stays for
    # single-tensor consumers. Both answer identical bytes.

    def _engine(self):
        eng = getattr(self, "_ei_engine", None)
        if eng is None:
            from toolkit.util import expert_io
            backend = os.environ.get("AITK_EXPERT_IO_BACKEND",
                                     self.engine_backend)
            slab_bytes = int(os.environ.get("AITK_EXPERT_IO_SLAB_BYTES",
                                            self.engine_slab_bytes))
            ring_depth = int(os.environ.get("AITK_EXPERT_IO_RING_DEPTH",
                                            self.engine_ring_depth))
            eng = expert_io.Engine(self._row_fd(),
                                   os.path.basename(self.file_path),
                                   backend, slab_bytes, ring_depth)
            self._ei_engine = eng
        return eng

    def _engine_register_many(self, keys):
        """Register a whole key set in one engine call; returns
        [(key_id, meta, row_bytes)] in input order."""
        specs = []
        metas = []
        for key in keys:
            meta = self.tensor_meta(key)
            if not meta.shape:
                raise ValueError(f"fault: {key} is a scalar, has no rows")
            row_elems = 1
            for d in meta.shape[1:]:
                row_elems *= d
            row_bytes = row_elems * _SFT_ELEM_SIZES[meta.dtype]
            base_off = self.data_start + meta.data_offsets[0]
            specs.append((key, base_off, row_bytes, meta.shape[0]))
            metas.append((key, meta, row_bytes))
        ids = self._engine().register_keys(specs)
        cache = getattr(self, "_engine_registered", None)
        if cache is None:
            cache = self._engine_registered = {}
        out = []
        for (key, meta, row_bytes), kid in zip(metas, ids):
            entry = (int(kid), meta, row_bytes)
            cache[key] = entry
            out.append(entry)
        return out

    def _engine_register(self, key: str):
        """Register one expert key's geometry; returns
        (key_id, meta, row_bytes)."""
        cache = getattr(self, "_engine_registered", None)
        if cache is not None and key in cache:
            return cache[key]
        meta = self.tensor_meta(key)
        if not meta.shape:
            raise ValueError(f"fault: {key} is a scalar, has no rows")
        row_elems = 1
        for d in meta.shape[1:]:
            row_elems *= d
        row_bytes = row_elems * _SFT_ELEM_SIZES[meta.dtype]
        base_off = self.data_start + meta.data_offsets[0]
        key_id = self._engine().ensure_key(key, base_off, row_bytes,
                                           meta.shape[0])
        return key_id, meta, row_bytes

    def _fault_prepare(self, keys, rows):
        """Shared resolution for the batched front-ends: registers key
        geometry, resolves slice/negative rows against the leading dim,
        enforces the shared-leading-dim rule. Returns
        ``(keys, regs, resolved)``; raises loudly. Behaviour is the one
        ``fault`` has always had."""
        if isinstance(keys, str):
            keys = [keys]
        keys = list(keys)
        if not keys or rows is None or (not isinstance(rows, slice)
                                        and len(rows) == 0):
            raise ValueError("fault: empty keys or rows")
        regs = [self._engine_register(k) for k in keys]
        n0 = regs[0][1].shape[0]
        for k, (_kid, meta, _rb) in zip(keys, regs):
            if meta.shape[0] != n0:
                raise ValueError(
                    f"fault: batch keys must share the leading dim "
                    f"({keys[0]}={n0}, {k}={meta.shape[0]})")
        if isinstance(rows, slice):
            req_rows = list(range(*rows.indices(n0)))
        else:
            req_rows = [int(x) for x in rows]
        resolved = [r + n0 if r < 0 else r for r in req_rows]
        for r in resolved:
            if not 0 <= r < n0:
                raise IndexError(
                    f"fault: row {r} out of range [0, {n0})")
        return keys, regs, resolved

    def fault(self, keys, rows, device):
        """One batched engine fault: every (key, row) pair, all reads
        issued together, delivered as {key: [tensor per row]}.

        Keys and rows arrive as ``get_rows`` accepts them (str/list;
        int/list/slice, negatives and slice bounds resolved against the
        leading dim). Every key in one batch must share that leading
        dimension -- expert-row sets (codes + block scales + global
        scale per projection) do by construction; a mix that doesn't
        raises ValueError. Returned tensors are identical in shape,
        dtype, and bytes to ``get_rows(key, [row], device)`` per row.
        CUDA tensors are stream-ordered on the current stream of
        ``device`` at call time; they keep their staging slab alive
        until freed."""
        keys, regs, resolved = self._fault_prepare(keys, rows)
        key_ids = [r[0] for r in regs]
        eng = self._engine()
        dev = self._canon(device) if device is not None else None
        if dev is not None and dev.type == "cuda":
            import torch
            stream = torch.cuda.current_stream(dev).cuda_stream
            triples = eng.fault(key_ids, sorted(set(resolved)), True,
                                int(stream))
        else:
            triples = eng.fault(key_ids, sorted(set(resolved)), False, 0)
        by_key: dict = {kid: {} for kid in key_ids}
        for kid, row, t in triples:
            by_key[kid][row] = t
        out = {}
        for k, (kid, meta, _rb) in zip(keys, regs):
            dtype = _SFT_DTYPES[meta.dtype]
            out[k] = [by_key[kid][r].view(dtype)
                      .reshape([1] + meta.shape[1:]) for r in resolved]
        return out

    def _csr_validate_pair(self, gather_ids, expert_offsets):
        import torch
        if gather_ids is None or expert_offsets is None:
            raise ValueError("fault_from_csr: keys, gather_ids and "
                             "expert_offsets are required")
        if (not isinstance(gather_ids, torch.Tensor)
                or not isinstance(expert_offsets, torch.Tensor)):
            raise TypeError("fault_from_csr: expected torch tensors")
        if gather_ids.dtype != torch.int32 or gather_ids.ndim != 1:
            raise TypeError("fault_from_csr: gather_ids must be int32 (T,)")
        if expert_offsets.dtype != torch.long or expert_offsets.ndim != 1:
            raise TypeError(
                "fault_from_csr: expert_offsets must be long (E+1,)")
        if not gather_ids.is_cuda or not expert_offsets.is_cuda:
            raise ValueError("fault_from_csr: the CSR pair must be CUDA "
                             "tensors -- device pointers are read on the "
                             "current stream, host pointers are a contract "
                             "violation, not a slow path")
        n_experts = expert_offsets.numel() - 1
        if n_experts <= 0:
            raise ValueError("fault_from_csr: expert_offsets too short")
        return n_experts

    def _csr_validate(self, keys, gather_ids, expert_offsets):
        """Shared fail-loud validation for the CSR front-ends (engine
        contract matches flash_mh_moe_global_sort: int32 (T,) gather ids,
        long (E+1,) CSR offsets, both CUDA); no silent cast. Returns
        (keys, n_experts)."""
        if isinstance(keys, str):
            keys = [keys]
        keys = list(keys)
        if not keys:
            raise ValueError("fault_from_csr: keys, gather_ids and "
                             "expert_offsets are required")
        return keys, self._csr_validate_pair(gather_ids, expert_offsets)

    def fault_from_csr(self, keys, gather_ids, expert_offsets, device):
        """One call per MoE layer from the router's CSR output: faults
        every expert row with nonzero count across ``keys`` onto
        ``device``. Returns {key: {row: tensor}}.

        dtype/shape violations raise immediately (engine contract matches
        flash_mh_moe_global_sort: int32 (T,) gather ids, long (E+1,) CSR
        offsets); no silent cast. Device pointers are read on the current
        stream of ``device``."""
        import torch
        keys, n_experts = self._csr_validate(keys, gather_ids, expert_offsets)
        if device is None:
            raise ValueError("fault_from_csr: a device is required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError("fault_from_csr: a cuda device is required")
        regs = [self._engine_register(k) for k in keys]
        stream = torch.cuda.current_stream(dev).cuda_stream
        triples = self._engine().fault_csr([r[0] for r in regs],
                                           expert_offsets.data_ptr(),
                                           n_experts, gather_ids.numel(),
                                           int(stream))
        by_key: dict = {}
        for kid, row, t in triples:
            by_key.setdefault(kid, {})[row] = t
        out = {}
        for (k, (kid, meta, _rb)) in zip(keys, regs):
            dtype = _SFT_DTYPES[meta.dtype]
            rows_d = {}
            for row, t in by_key.get(kid, {}).items():
                rows_d[row] = t.view(dtype).reshape([1] + meta.shape[1:])
            out[k] = rows_d
        return out

    def fault_from_csr_table(self, keys, gather_ids, expert_offsets, device):
        """CSR fault plus the engine's own placement table: same
        fail-loud validation and delivery as
        ``fault_from_csr``, and the real ``gather_ids`` device pointer is
        forwarded through the reserved ABI argument (validated by the
        front-end, consumed by the contract). Returns
        ``(table, {key: {row: tensor}})`` where ``table`` is an int64
        CPU tensor (n_entries, 4) of ``(key_id, row, address,
        byte_length)`` -- the authoritative slab addresses the delivered
        tensors were built from."""
        import torch
        keys, n_experts = self._csr_validate(keys, gather_ids, expert_offsets)
        if device is None:
            raise ValueError("fault_from_csr_table: a device is required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError("fault_from_csr_table: a cuda device is required")
        regs = [self._engine_register(k) for k in keys]
        stream = torch.cuda.current_stream(dev).cuda_stream
        entries, triples = self._engine().fault_csr_table(
            [r[0] for r in regs], expert_offsets.data_ptr(), n_experts,
            gather_ids.numel(), int(stream), gather_ids.data_ptr())
        by_key: dict = {}
        for kid, row, t in triples:
            by_key.setdefault(kid, {})[row] = t
        out = {}
        for (k, (kid, meta, _rb)) in zip(keys, regs):
            dtype = _SFT_DTYPES[meta.dtype]
            rows_d = {}
            for row, t in by_key.get(kid, {}).items():
                rows_d[row] = t.view(dtype).reshape([1] + meta.shape[1:])
            out[k] = rows_d
        table = (torch.tensor([[e[0], e[1], e[2], e[3]] for e in entries],
                              dtype=torch.int64)
                 if entries else torch.zeros((0, 4), dtype=torch.int64))
        kid_map = {int(kid): k for k, (kid, _m, _rb) in zip(keys, regs)}
        return table, out, kid_map

    def fault_table(self, keys, rows, device):
        """Batched fault plus the engine placement table: identical bytes to
        ``fault`` for the same keys/rows, and an
        int64 (n_entries, 4) CUDA tensor of ``(key_id, row, address,
        byte_length)`` from the engine's own ``ei_handle_info`` entries.
        The tensors pin the slab lifetime exactly as in ``fault``. ONE
        engine read serves both the tensors and the table."""
        import torch
        keys, regs, resolved = self._fault_prepare(keys, rows)
        key_ids = [r[0] for r in regs]
        dev = self._canon(device) if device is not None else None
        if dev is not None and dev.type == "cuda":
            stream = torch.cuda.current_stream(dev).cuda_stream
            entries, triples = self._engine().fault_table(
                key_ids, sorted(set(resolved)), True, int(stream))
        else:
            entries, triples = self._engine().fault_table(
                key_ids, sorted(set(resolved)), False, 0)
        by_key: dict = {kid: {} for kid in key_ids}
        for kid, row, t in triples:
            by_key[kid][row] = t
        out = {}
        for k, (kid, meta, _rb) in zip(keys, regs):
            dtype = _SFT_DTYPES[meta.dtype]
            out[k] = [by_key[kid][r].view(dtype)
                      .reshape([1] + meta.shape[1:]) for r in resolved]
        table = (torch.tensor([[e[0], e[1], e[2], e[3]] for e in entries],
                              dtype=torch.int64)
                 if entries else torch.zeros((0, 4), dtype=torch.int64))
        kid_map = {int(kid): k for k, (kid, _m, _rb) in zip(keys, regs)}
        return table, out, kid_map

    def fault_from_csr_device_tables(self, keys, gather_ids, expert_offsets,
                                     device):
        """Router hand-off fault: one engine call faults the active rows AND
        writes the kernel addressing in the same pass -- placement table
        (device int64 ``(n_active*len(keys), 2)`` of ``(address,
        byte_length)``, fields in ``keys`` order, rows ascending) and dense rowmap (device
        int32 ``(E,)``, ``-1`` = not staged). Nothing about the active set
        is derived on the host: the returned tensors are the same device
        buffers the engine filled, and the delivered per-row tensors pin
        the slabs the table addresses. Returns
        ``(table, rowmap, n_active, {key: {row: tensor}})``.

        Same fail-loud CSR validation as ``fault_from_csr``; ``keys`` are
        the field keys of one layer, in the order the consumer's kernels
        address them."""
        import torch
        keys, n_experts = self._csr_validate(keys, gather_ids, expert_offsets)
        if device is None:
            raise ValueError("fault_from_csr_device_tables: a device is "
                             "required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError("fault_from_csr_device_tables: a cuda device "
                             "is required")
        regs = [self._engine_register(k) for k in keys]
        stream = torch.cuda.current_stream(dev).cuda_stream
        # the engine writes every rowmap slot on a non-empty batch; -1 fills
        # the empty-batch case (nothing staged, kernels skip all experts).
        table = torch.empty((n_experts * len(keys), 2), dtype=torch.int64,
                            device=dev)
        rowmap = torch.full((n_experts,), -1, dtype=torch.int32, device=dev)
        n_active, triples = self._engine().fault_csr_tables(
            [r[0] for r in regs], expert_offsets.data_ptr(), n_experts,
            gather_ids.numel(), int(stream), gather_ids.data_ptr(),
            table.data_ptr(), rowmap.data_ptr())
        by_key: dict = {}
        for kid, row, t in triples:
            by_key.setdefault(kid, {})[row] = t
        out = {}
        for (k, (kid, meta, _rb)) in zip(keys, regs):
            dtype = _SFT_DTYPES[meta.dtype]
            rows_d = {}
            for row, t in by_key.get(kid, {}).items():
                rows_d[row] = t.view(dtype).reshape([1] + meta.shape[1:])
            out[k] = rows_d
        return table, rowmap, int(n_active), out

    def fault_from_csr_device_tables_lease(self, keys, gather_ids,
                                           expert_offsets, device):
        """CSR table pass that returns the device placement/rowmap plus one
        opaque engine lease per batch instead of per-row/field tensors."""
        import torch
        keys, n_experts = self._csr_validate(keys, gather_ids, expert_offsets)
        if device is None:
            raise ValueError(
                "fault_from_csr_device_tables_lease: a device is required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError(
                "fault_from_csr_device_tables_lease: a cuda device is "
                "required")
        regs = [self._engine_register(k) for k in keys]
        stream = torch.cuda.current_stream(dev).cuda_stream
        table = torch.empty((n_experts * len(keys), 2), dtype=torch.int64,
                            device=dev)
        rowmap = torch.full((n_experts,), -1, dtype=torch.int32, device=dev)
        n_active, lease = self._engine().fault_csr_tables_lease_async(
            [r[0] for r in regs], expert_offsets.data_ptr(), n_experts,
            gather_ids.numel(), int(stream), gather_ids.data_ptr(),
            table.data_ptr(), rowmap.data_ptr())
        return table, rowmap, int(n_active), lease

    def fault_from_csr_device_tables_blob_lease(
            self, blob_key, field_off, field_len, gather_ids,
            expert_offsets, device):
        """Blob-layout CSR table pass: faults the single slot key per
        active expert and emits one table row per packed field."""
        import torch
        keys, n_experts = self._csr_validate([blob_key], gather_ids,
                                              expert_offsets)
        if device is None:
            raise ValueError(
                "fault_from_csr_device_tables_blob_lease: a device is "
                "required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError(
                "fault_from_csr_device_tables_blob_lease: a cuda device is "
                "required")
        kid, _meta, _rb = self._engine_register(keys[0])
        if len(field_off) != len(field_len) or not field_off:
            raise ValueError(
                "fault_from_csr_device_tables_blob_lease: field_off/field_len "
                "must be non-empty equal-length lists")
        stream = torch.cuda.current_stream(dev).cuda_stream
        table = torch.empty((n_experts * len(field_off), 2),
                            dtype=torch.int64, device=dev)
        rowmap = torch.full((n_experts,), -1, dtype=torch.int32, device=dev)
        n_active, lease = self._engine().fault_csr_blob_tables_lease_async(
            int(kid), [int(v) for v in field_off],
            [int(v) for v in field_len], expert_offsets.data_ptr(),
            n_experts, gather_ids.numel(), int(stream),
            gather_ids.data_ptr(), table.data_ptr(), rowmap.data_ptr())
        return table, rowmap, int(n_active), lease

    def fault_from_csr_layer_tables_lease_async(
            self, layer_id, gather_ids, expert_offsets, device, n_fields,
            streaming=True):
        import torch
        n_experts = self._csr_validate_pair(gather_ids, expert_offsets)
        if device is None:
            raise ValueError(
                "fault_from_csr_layer_tables_lease_async: a device is required")
        dev = self._canon(device)
        if dev.type != "cuda":
            raise ValueError(
                "fault_from_csr_layer_tables_lease_async: a cuda device is "
                "required")
        n_fields = int(n_fields)
        if n_fields <= 0:
            raise ValueError(
                "fault_from_csr_layer_tables_lease_async: n_fields must be > 0")
        stream = torch.cuda.current_stream(dev).cuda_stream
        table = torch.empty((n_experts * n_fields, 2), dtype=torch.int64,
                            device=dev)
        rowmap = torch.full((n_experts,), -1, dtype=torch.int32, device=dev)
        if streaming:
            lease = self._engine().fault_csr_layer_tables_stream_async(
                int(layer_id), expert_offsets.data_ptr(), n_experts,
                gather_ids.numel(), int(stream), gather_ids.data_ptr(),
                table.data_ptr(), rowmap.data_ptr())
            while lease.next_ready() is not None:
                pass
            n_active = lease.active_count()
        else:
            n_active, lease = self._engine().fault_csr_layer_tables_lease_async(
                int(layer_id), expert_offsets.data_ptr(), n_experts,
                gather_ids.numel(), int(stream), gather_ids.data_ptr(),
                table.data_ptr(), rowmap.data_ptr())
        return table, rowmap, int(n_active), lease

    def materialize(self, device, *, allow_cpu: bool = False) -> dict:
        """Read the whole file with every tensor on ``device``.

        Memory behavior by destination:

        - gpu: each tensor is read at its exact size and moved with a
          synchronous pageable copy, one at a time, so peak host ram is
          the largest single tensor in the file, never the file's total
          size (see get's staging note).
        - cpu: the entire state dict is built in host ram -- peak ram
          is the file's total size, which is what ooms at transformer
          sizes. Opt-in via ``allow_cpu=True`` for consumers that need
          the whole cpu dict in one piece.

        Dtype is never cast; tensors are exactly as shipped.
        """
        dev = self._canon(device)
        if dev.type == "cpu" and not allow_cpu:
            raise ValueError(
                f"materialize('cpu') on {os.path.basename(self.file_path)} "
                "builds the entire state dict in host ram (peak rss = the "
                "file's total size). Pass allow_cpu=True if this consumer "
                "needs the whole cpu dict in one piece; otherwise stream to "
                "a gpu device or fault tensors per-key with get()."
            )
        cpu = self._open_handle("cpu")
        keys = cpu.keys()
        if dev.type == "cpu":
            return {k: self._read_tensor(k) for k in keys}
        out = {}
        for k in keys:
            out[k] = self._read_tensor(k).to(dev)
        return out

    def prefetch(self, plan=None, device=None, threads: int = 16):
        """Start the library's background load of planned tensors onto
        ``device`` and return its ``PrefetchLoader`` -- the loader object
        itself, so ``take(name)`` and readiness iteration stay the
        library's contract, not a re-wrap.

        ``plan`` is a dict of tensor name -> None (whole tensor) or the
        library's plan index shapes (int, slice, tuple of those). It is
        model-agnostic: callers (e.g. a residency manager above the tier)
        author plans as (tensor_name, row-subset) pairs and receive
        delivered tensors. Bytes are read with the pread standard handle;
        the file is never memory-mapped here either."""
        if device is None:
            if not torch.cuda.is_available():
                raise ValueError(
                    "prefetch requires a cuda device (the library loads "
                    "planned tensors straight onto it)")
            device = torch.device("cuda", torch.cuda.current_device())
        dev = self._canon(device)
        return self._open_handle("cpu").prefetch(plan, device=str(dev),
                                                 threads=threads)

    # -- internals -------------------------------------------------------

    def _open_handle(self, device):
        from safetensors import safe_open

        if device is None:
            device = "cpu"  # inspection handles do not need a gpu
        dev = self._canon(device)
        key = str(dev)
        handle = self._handles.get(key)
        if handle is None:
            handle = safe_open(self.file_path, framework="pt", device=key,
                               backend="pread")
            self._handles[key] = handle
        return handle

    def _row_fd(self):
        """Memoized plain read fd for exact-offset row preads (the library
        handle serves whole tensors; rows go straight to the file)."""
        if getattr(self, "_row_fd_cached", None) is None:
            self._row_fd_cached = os.open(self.file_path, os.O_RDONLY)
        return self._row_fd_cached

    def _ensure_covered(self):
        """One-time header-coverage gate for the row path: the header's
        data ranges must fit the file, else a row read could return short
        bytes from a truncated file. Raises OSError naming the shortfall;
        checked once per source, never per read."""
        if getattr(self, "_covered", False):
            return
        largest = 0
        for k in self.keys():
            largest = max(largest, self.tensor_meta(k).data_offsets[1])
        needed = self.data_start + largest
        actual = os.path.getsize(self.file_path)
        if actual < needed:
            raise OSError(
                f"{os.path.basename(self.file_path)}: truncated file, header "
                f"needs {needed} bytes, file has {actual}")
        self._covered = True

    @staticmethod
    def _canon(device) -> torch.device:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            # the rust reader wants an indexed device string ('cuda:0')
            dev = torch.device("cuda", torch.cuda.current_device())
        return dev

    def close(self):
        """Drop the cached pread handles, engine, and row fd. Handed-out
        tensors keep their memory (the library owns the file, not the
        tensors)."""
        self._ei_engine = None
        self._engine_registered = None
        self._handles.clear()
        if getattr(self, "_row_fd_cached", None) is not None:
            os.close(self._row_fd_cached)
            self._row_fd_cached = None


def load_file_to_device(file_path: str, device) -> dict:
    """Back-compat shim: WeightSource.open(path).materialize(device) --
    same memory behavior, including the cpu opt-in."""
    return WeightSource.open(file_path).materialize(device)
