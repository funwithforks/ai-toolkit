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

The standard path opens safetensors with ``backend="pread"`` and reuses one
handle per destination device: tensors land on the device directly, the file
is never memory-mapped, and nothing stages model-size bytes through host ram.

``pread=True`` (the default) is the standard: library pread reads, one
handle per destination device, no mmap. ``pread=False`` selects the
original mmap-probe path, kept byte-for-byte for callers outside the
phased-loading world; it is marked LEGACY and deleted when the last
explicit-false caller is gone.

Location is queryable: tensors answer via .device; an unopened source
reports ' disk'. Dtype is never cast; storage is exactly as shipped — fp8/
E4M3 codes and U8 never round-trip through float32 at read time.
"""

import json
import os
import struct
from collections import namedtuple

import torch

from toolkit.paths import MODELS_PATH

# safetensors header dtype strings -> torch dtypes (the seek-read fallback
# parses these straight from the header)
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

# public header record: dtype is the safetensors format string ("F8_E4M3"
# etc.), data_offsets are (start, end) within the data section — the same
# tuple the library's get_tensor_meta answers with.
TensorLayout = namedtuple("TensorLayout", "dtype shape data_offsets")


def _is_unmappable(e: Exception) -> bool:
    """LEGACY: True for the mmap refusals the seek-read fallback can stand
    in for (heuristic overcommit refuses single mappings larger than
    ram+swap -- a 46 GB checkpoint on a 32 GB box -- and similar allocation
    failures). Anything else propagates: a missing file is not this
    fallback's job. Lives only as long as the mmap-probe path."""
    text = str(e)
    return "mmap" in text or "Cannot allocate memory" in text


class _SeekReader:
    """LEGACY: per-key seek reads for checkpoints too big to mmap. Same
    tensors as the mmap path -- the same bytes from the same offsets, one at
    a time; the page cache does the rest. Reads to cpu and moves when a gpu
    device was requested (the mmap path faults directly; same result).
    Deleted when the pread standard completes rollout (backend="pread"
    covers this in the library)."""

    def __init__(self, file_path: str, device, owner: "WeightSource"):
        self._file_path = file_path
        self._device = device
        self._owner = owner
        self._file = None

    def _ensure_open(self):
        if self._file is None:
            self._file = open(self._file_path, "rb")

    def keys(self) -> list:
        return list(self._header().keys())

    def _header(self) -> dict:
        return self._owner._cached_header()

    def get_tensor(self, key: str) -> torch.Tensor:
        self._ensure_open()
        meta = self._header()[key]
        dtype = _SFT_DTYPES[meta["dtype"]]
        start, end = meta["data_offsets"]
        # data_offsets are relative to the data section (8 + header length),
        # not the file start -- the base is memoized on the owner
        self._file.seek(self._owner._data_start + start)
        raw = self._file.read(end - start)
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(
            meta["shape"]
        )
        if self._device is not None and torch.device(self._device).type != "cpu":
            tensor = tensor.to(self._device)
        return tensor

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


class WeightSource:
    """A safetensors checkpoint exposed with explicit device placement.

    ``pread=True`` selects the standard path: library pread reads, one
    handle per destination device, no mmap. ``pread=False`` keeps the
    LEGACY mmap-probe path unchanged."""

    def __init__(self, file_path: str, handle=None, pread: bool = False):
        self.file_path = file_path
        self._handle = handle
        self._pread = bool(pread)
        self._handles = {}  # device string -> safe_open pread handle

    @property
    def pread(self) -> bool:
        """Whether this source reads through the pread standard path."""
        return self._pread

    # -- construction ---------------------------------------------------

    @classmethod
    def resolve(cls, ref: str, category: str, token=None,
                pread: bool = True) -> "WeightSource":
        """Resolve a weight reference to a local file: an existing local
        path, the settings models path (local_dir layout, then bare
        filename), or the hub -- downloaded into MODELS_PATH/<category>/,
        never the system hf cache. That download policy is the contract for
        every weight fetch in the toolkit: 'settings value if set, system
        cache only when it is not'."""
        if os.path.isfile(ref):
            return cls(ref, pread=pread)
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
                return cls(candidate, pread=pread)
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
        return cls(path, pread=pread)

    @classmethod
    def open(cls, file_path: str, pread: bool = True) -> "WeightSource":
        """Validate the file, read nothing. Tensors stay on disk
        until get()/get_rows()/materialize() asks for them."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(file_path)
        return cls(file_path, pread=pread)

    # -- inspection -----------------------------------------------------

    def keys(self) -> list:
        if self._pread:
            return list(self._open_handle("cpu").keys())
        with self._reader() as f:
            return list(f.keys())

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
        return torch.tensor([], dtype=_SFT_DTYPES[self.tensor_meta(key).dtype]
                            ).element_size()

    # -- reading --------------------------------------------------------

    def get(self, key: str, device) -> torch.Tensor:
        """Fault a single tensor onto ``device`` (weights land there
        directly; nothing cpu-sized is ever allocated for it)."""
        if self._pread:
            return self._open_handle(device).get_tensor(key)
        with self._reader(device) as f:
            return f.get_tensor(key)

    def get_rows(self, key: str, rows, device) -> torch.Tensor:
        """Fault SELECTED ROWS of a leading-indexable tensor onto ``device``.

        ``rows`` is a slice or a sequence of row indices along dim 0. The
        row bytes are contiguous, so this reads only ``len(rows)`` ranges
        with exact-offset pread(2) on a plain fd -- no whole-tensor
        staging, no mmap of the checkpoint. (The library's pread backend
        answers slicing with whole-tensor reads and aborts the process on
        tensors larger than ram, so row addressing stays fork-side;
        measured: one 2 MB row = 537 MB read, and a 40 GiB tensor core-
        dumps. Truncated files fail loud before any row read: the library
        validates header coverage when the handle opens, and the fork's
        one-time coverage gate repeats it for the fd path.)
        Same bytes and dtype as ``get(key)[rows]``. This is the primitive
        the magi2 expert tier addresses with: expert id IS the row index,
        so a router hit costs one row read, not a tensor read."""
        if self._pread:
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
            row_bytes = row_elems * self.element_size(key)
            base = self.data_start + meta.data_offsets[0]
            dtype = _SFT_DTYPES[meta.dtype]
            out = torch.empty(len(idx), *shape[1:], dtype=dtype)
            if idx:
                fd = self._row_fd()
                for i, r in enumerate(idx):
                    raw = os.pread(fd, row_bytes, base + r * row_bytes)
                    out[i] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(
                        shape[1:])
            if device is not None:
                out = out.to(self._canon(device))
            return out
        return self._get_rows_seek(key, rows, device)

    def materialize(self, device, *, allow_cpu: bool = False) -> dict:
        """Read the whole file with every tensor on ``device``.

        Memory behavior by destination:

        - gpu (pread standard path): each tensor is read straight onto the
          device by the library, one at a time; nothing cpu-sized is
          allocated for it.
        - gpu (LEGACY path): each tensor is read to host ram and moved
          immediately, one at a time, so peak host ram is the largest
          single tensor in the file, never the file's total size. (The
          reader's own device path would stage every tensor through
          host ram at model size; it is not used there.)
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
                "needs the whole cpu dict in one piece (requantization, "
                "low_vram parking); otherwise stream to a gpu device or "
                "fault tensors per-key with get()."
            )
        if self._pread:
            f = self._open_handle(dev)
            keys = f.keys()
            return {k: f.get_tensor(k) for k in keys}
        if dev.type == "cpu":
            with self._reader(dev) as f:
                keys = f.keys()
                out = {}
                for k in keys:
                    out[k] = f.get_tensor(k)
                return out
        out = {}
        with self._reader("cpu") as f:
            keys = f.keys()
            for k in keys:
                out[k] = f.get_tensor(k).to(dev)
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

    # -- internals (pread standard) --------------------------------------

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

    def close(self):
        """Drop the cached pread handles and row fd. Handed-out tensors keep
        their memory (the library owns the file, not the tensors)."""
        self._handles.clear()
        if getattr(self, "_row_fd_cached", None) is not None:
            os.close(self._row_fd_cached)
            self._row_fd_cached = None

    # -- internals (LEGACY mmap-probe path) ------------------------------

    @staticmethod
    def _canon(device) -> torch.device:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            # the rust reader wants an indexed device string ('cuda:0')
            dev = torch.device("cuda", torch.cuda.current_device())
        return dev

    def _cached_header(self) -> dict:
        """LEGACY: parsed safetensors header, memoized (the seek-read
        fallback asks for it per tensor; parsing 1 MB of json 6000 times is
        silly). Also records the data-section base: data_offsets are
        relative to it. Lives only as long as the mmap-probe path."""
        if getattr(self, "_header_cache", None) is None:
            with open(self.file_path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            self._header_cache = header
            self._data_start = 8 + n
        return self._header_cache

    def _reader(self, device=None):
        """LEGACY: fresh mmap safe_open per call with the seek-read
        fallback on mmap refusal. The pread standard path replaces this
        entirely (one memoized handle per device, no probe, no fallback)."""
        from safetensors import safe_open

        if device is None:
            device = "cpu"  # keys()/inspection do not need a gpu
        try:
            return safe_open(self.file_path, framework="pt", device=str(self._canon(device)))
        except (RuntimeError, OSError) as e:
            if not _is_unmappable(e):
                raise
            if not getattr(self, "_warned_unmappable", False):
                self._warned_unmappable = True
                print(
                    f"[weight-source] {os.path.basename(self.file_path)}: mmap "
                    f"refused ({e}); reading per-key with seek reads instead"
                )
            return _SeekReader(self.file_path, self._canon(device), self)

    def _get_rows_seek(self, key: str, rows, device) -> torch.Tensor:
        """LEGACY: hand-rolled row reads for the mmap-probe path (the
        pread standard uses the library's get_slice). Same bytes and dtype
        as ``get(key)[rows]``; short reads fail loud (a truncated file must
        not read as zeros)."""
        meta = self._cached_header()[key]
        dtype = _SFT_DTYPES[meta["dtype"]]
        shape = meta["shape"]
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
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        row_bytes = row_elems * torch.tensor([], dtype=dtype).element_size()
        base = self._data_start + meta["data_offsets"][0]
        out = torch.empty(len(idx), *shape[1:], dtype=dtype)
        if idx:
            with open(self.file_path, "rb") as f:
                for i, r in enumerate(idx):
                    f.seek(base + r * row_bytes)
                    raw = f.read(row_bytes)
                    if len(raw) != row_bytes:
                        raise OSError(
                            f"get_rows: {key} row {r}: short read "
                            f"({len(raw)}/{row_bytes} bytes)")
                    out[i] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(
                        shape[1:])
        if device is not None:
            out = out.to(self._canon(device))
        return out


def load_file_to_device(file_path: str, device, pread: bool = True) -> dict:
    """Back-compat shim: WeightSource.open(path).materialize(device) --
    same memory behavior, including the cpu opt-in."""
    return WeightSource.open(file_path, pread=pread).materialize(device)
