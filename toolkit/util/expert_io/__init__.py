"""expert_io -- native build of the expert fault engine, compiled on first use.

The engine (expert_io.cpp, C ABI in expert_engine.h) performs batched
expert-row faults: caller-registered byte ranges read via io_uring or a
preadv worker pool, staged in transfer slabs, and delivered to the GPU
with one cudaMemcpyAsync per chunk. WeightSource.fault / .fault_from_csr
are the sanctioned entry points; callers hand it key names and row
indices and receive tensors. The engine carries no residency or caching
policy: slabs are staging, valid only while delivered tensors are alive.

FUTURE OPTIMIZATION (owner directive 2026-12-06, do not lose):
Today the engine receives the full deduplicated active-expert set only
after the global router sort completes -- the router releases one topk
result per layer-forward covering all tokens, and expert_offsets already
dedups. Once the router itself is C++, the sort can feed the engine
incrementally: issue io_uring reads for expert ids as each sort pass or
head group lands them, instead of waiting for the finished CSR, and
pipeline layer L+1's pulls under layer L's compute. Do NOT build this
until the router optimization exists; the C ABI is already shaped for it
(raw pointers, no Python in the hot path).

Build channel (owner decision): torch.utils.cpp_extension.load on first
use into <repo>/build/expert_io (gitignored), never TORCH_EXTENSIONS_DIR.
The extension name embeds ABI_VERSION so an ABI change forces a fresh
build; the loaded module's abi_version() is verified against it.
"""

import threading
from pathlib import Path

ABI_VERSION = "ei-abi-3"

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
