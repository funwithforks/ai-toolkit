"""expert_io -- native build of the expert fault engine, compiled on first use.

The engine (expert_io.cpp, C ABI in expert_engine.h) performs batched
expert-row faults: caller-registered byte ranges read through io_uring,
a preadv worker pool, or direct cuFile/GDS reads, staged into transfer
slabs and delivered as synchronous handles or async leases with device
placement tables/ready ranges. WeightSource.fault, the CSR layer-table
lease calls, and Engine are the sanctioned entry points; callers hand
it key/layer geometry and row/CSR selection and receive tensors or
table/rowmap lease results. It also owns the expert residency tiers:
the residency record, engine-owned tier arenas, pool attach (field keys,
slot offsets, budgets), cursor-based slot assignment and sticky-on-use
admission inside the fault path -- callers keep no mirror. Slabs remain
staging (valid only while delivered tensors or leases are alive); no
eviction anywhere.

Interface reference: docs/guide/expert-io--engine-interface.md.
Build channel: torch.utils.cpp_extension.load on first use into
<repo>/build/expert_io (gitignored), never TORCH_EXTENSIONS_DIR.
The extension name embeds ABI_VERSION so an ABI change forces a fresh
build; the loaded module's abi_version() is verified against it.
"""

import threading
from pathlib import Path

ABI_VERSION = "ei-abi-21"

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[3]
_BUILD_DIR = _REPO_ROOT / "build" / "expert_io"

_lock = threading.Lock()
_ext = None


def _load():
    global _ext
    if _ext is None:
        with _lock:
            if _ext is None:
                _BUILD_DIR.mkdir(parents=True, exist_ok=True)
                from torch.utils.cpp_extension import load

                ext = load(
                    name="expert_io_ext_" + ABI_VERSION.replace("-", "_"),
                    sources=[
                        str(_SRC_DIR / "expert_io_py.cpp"),
                        str(_SRC_DIR / "expert_io.cpp"),
                        str(_SRC_DIR / "expert_io_cufile.cpp"),
                        str(_SRC_DIR / "expert_prep.cu"),
                    ],
                    extra_include_paths=[str(_SRC_DIR)],
                    build_directory=str(_BUILD_DIR),
                    with_cuda=True,
                    verbose=False,
                )
                got = ext.abi_version()
                if got != ABI_VERSION:
                    raise RuntimeError(
                        f"expert_io: built extension ABI {got!r} does not "
                        f"match module ABI {ABI_VERSION!r}")
                _ext = ext
    return _ext


def Engine(fd, label, backend="auto", slab_bytes=0, ring_depth=0):
    """Create an engine over an open read fd. One Engine per source file,
    single consumer thread (see expert_engine.h contract)."""
    return _load().Engine(int(fd), str(label), str(backend),
                          int(slab_bytes), int(ring_depth))


__all__ = ["ABI_VERSION", "Engine"]
