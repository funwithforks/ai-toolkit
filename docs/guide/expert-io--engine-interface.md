# Expert I/O engine: C++ and Python interface

How to drive the generic expert-loading engine in `toolkit/util/expert_io`
from a model, router, or inference loop. The engine owns row geometry,
device/host transfer staging, residency and admission, device placement
tables, async batch completion, and CSR census. It parses no checkpoint
headers and contains no model-specific branches.

Model integration (tier class and hold/release rules) is described in
`docs/kernel_opt/expert-tier--model-integration.md`.

## Files and build

| File | Role |
| --- | --- |
| `toolkit/util/expert_io/expert_engine.h` | C ABI and struct definitions |
| `toolkit/util/expert_io/expert_io.cpp` | Core engine: keys/layers, slabs, io_uring/preadv-pool backends, CSR prep, tables, pools, census, async batch worker |
| `toolkit/util/expert_io/expert_io_cufile.h/.cpp` | Direct-device cuFile/GDS backend behind a narrow chunk interface |
| `toolkit/util/expert_io/expert_prep.h/.cu` | CSR validation and active-row extraction kernel |
| `toolkit/util/expert_io/expert_io_py.cpp` | Pybind `Engine` and `BatchLease` front-end |
| `toolkit/util/expert_io/__init__.py` | On-demand build, ABI version, `Engine(...)` helper |
| `toolkit/util/weight_source.py` | Safetensors geometry + Python convenience wrappers |
| `extensions_built_in/diffusion_models/magi2/src/magi2_experts.py` | Reference tier implementation: layer registration, lease staging, release, census drain |
| `extensions_built_in/diffusion_models/magi2/src/magi2_dit.py` | Reference forward/backward consumer: table use and lease lifetime |

The extension is compiled on first use into `build/expert_io` via
`torch.utils.cpp_extension.load`. The current ABI string is `ei-abi-21`;
the loaded module verifies it in `expert_io._load()`. The core C ABI is
plain C++ with no Python or torch types; a C++ router/inference process
links or calls the same symbols directly.

## Threading and ownership contract

- One `EiSource` is owned by one consumer thread. Calls on the same
  `EiSource` are not re-entrant across threads.
- Async batches use an engine worker thread. The worker mutates source
  state during the batch. Callers serialize source access: when a batch
  is queued, wait for its ready state (`ei_async_active_count` or
  `ei_async_wait_stream`) before issuing another source call, or ensure
  the model's call ordering does so explicitly.
- `ei_wait` and `ei_finish` only accept handles from the same source.
- A `BatchLease` (C++/Python) owns an engine reference, so the source
  stays alive while kernels or table buffers still reference its slabs.
  Keep the lease alive until compute kernels using the table/slabs have
  been enqueued on the consumer stream.
- `WeightSource.close()` drops the engine reference before closing the
  row fd. `Magi2ExpertSource.drain()` clears staging/holds, releases
  pools, and calls `trim_slabs()` at the transformer release boundary.
- On the C ABI, `ei_close()` frees retained slabs, deregisters cuFile
  buffers, synchronizes/destroys owned cuFile streams, and joins workers.
  Call it only after all leases/handles have been released.

## Geometry registration

### Keys

Each key is a row-addressable region in the open file:

```c
typedef struct {
    uint32_t key_id;    /* caller-chosen id */
    const char *name;   /* appears in error messages */
    uint64_t base_off;  /* absolute file offset of row 0 */
    uint64_t row_bytes; /* bytes per row */
    uint64_t n_rows;    /* row indices must be in [0, n_rows) */
} EiKeySpec;
```

Register keys at open (`ei_open(..., keys, n_keys, ...)`) or later with
`ei_add_keys()`. Duplicate key ids, zero geometry, and rows larger than
`slab_bytes` are rejected. Row `r` of a key occupies
`[base_off + r*row_bytes, base_off + (r+1)*row_bytes)`.

`WeightSource` computes `base_off` from the safetensors header
(`data_start + data_offsets[0]`) and `row_bytes` from dtype/shape; the
engine itself parses no headers.

### Layers

A layer descriptor groups ordered field keys and optional blob field
offsets/lengths:

```c
typedef struct {
    uint32_t layer_id;
    const char *name;
    const uint32_t *key_ids;
    int n_keys;
    const uint64_t *field_off;
    const uint64_t *field_len;
    int n_fields;
} EiLayerSpec;
```

Register layers with `ei_add_layers()`. For a blob-style single-slot
layer, `n_keys == 1` and `field_off`/`field_len` describe each packed
field inside that slot; table entries are emitted at
`slot_address + field_off[f]` with length `field_len[f]`. For a
multi-key layout (fields as separate rows), leave `field_off`/`field_len`
empty and the table emits keys in `key_ids` order.

The Python `Engine.register_layers()` assigns layer ids sequentially and
accepts `(name, key_ids, field_off, field_len)` tuples.

## Transfer backends

`ei_open` accepts one of:

- `EI_BACKEND_AUTO` (`"auto"`): probes io_uring, then falls back to the
  preadv worker pool; the selected backend and reason print once.
- `EI_BACKEND_URING` (`"uring"`): fixed-file io_uring queue.
- `EI_BACKEND_POOL` (`"pool"`): preadv worker pool.
- `EI_BACKEND_CUFILE` (`"cufile"`): direct-device GDS/cuFile.

Defaults: `slab_bytes = 0` selects 32 MiB; `ring_depth = 0` selects its
configured default. Slabs are transfer staging, retained in engine
high-water free lists and freed by `ei_trim_slabs()` or `ei_close()`.

### uring / preadv-pool

- GPU slabs have pinned host staging plus a device mirror. Reads fill
  the host slab through the backend; each chunk then gets one
  `cudaMemcpyAsync` H2D on the caller/engine data stream and an event.
- CPU slabs are page-aligned host memory with no CUDA contact.
- Attached pools are supported; see `Residency and pools`.

### cuFile (direct device)

- GPU target only (`ei_fault_to_cpu` is rejected). Attached pools are
  rejected at `ei_pool_attach`.
- Keys and slab ranges must be 4 KiB aligned (`base_off`, `row_bytes`,
  slab size, slab device pointer, range offsets/lengths).
- Slabs are `cudaMalloc` device buffers registered once with
  `cuFileBufRegister`; there is no host staging buffer.
- The backend creates 8 non-blocking CUDA streams, registers each with
  `cuFileStreamRegister` using fixed/aligned input flags (`0xf`), and
  submits each chunk's coalesced/split ranges with `cuFileReadAsync`.
  A chunk's async parameter storage and `bytes_read` results stay alive
  in its chunk state until completion.
- The engine records a ready event on the issuing cuFile stream and
  orders the engine data/consumer streams after it. `bytes_read` is
  checked against the requested length after event completion; a short
  read or error fails loudly.
- `/usr/local/cuda`-style system libcufile is preferred over a generic
  `libcufile.so.0` lookup so a venv-bundled older library does not
  shadow the system GDS library.
- Compatibility mode and P2PDMA behavior are configured before
  `cuFileDriverOpen`; failures are propagated with no fallback to a
  different backend.

### Selecting a backend

Python `Engine(fd, label, backend="auto", slab_bytes=0, ring_depth=0)`
uses the `WeightSource` configuration:

- `WeightSource.configure_engine(backend="auto", slab_bytes=0,
  ring_depth=0)`
- environment overrides: `AITK_EXPERT_IO_BACKEND`,
  `AITK_EXPERT_IO_SLAB_BYTES`, `AITK_EXPERT_IO_RING_DEPTH`
- `engine.backend_name()` reports `uring`, `preadv-pool`, or `cufile`.

## Synchronous C ABI flow

### Simple row faults

```c
EiSource *s = ei_open(fd, label, keys, n_keys, EI_BACKEND_AUTO,
                      0, 0, err, sizeof(err));
if (!s) fail(err);

int rc;
uint64_t handles[256];
int n_out = 0;
rc = ei_fault_to_gpu(s, key_ids, n_keys, rows, n_rows, stream,
                     handles, 256, &n_out, err, sizeof(err));
if (rc != EI_OK) fail(err);

rc = ei_finish(s, handles, n_out, err, sizeof(err));
if (rc != EI_OK) fail(err);

/* Inspect placement if needed: */
for (int i = 0; i < n_out; i++) {
    void *host, *dev;
    int is_gpu, n_ent;
    const EiEntry *ent;
    ei_handle_info(s, handles[i], &host, &dev, &is_gpu, &ent, &n_ent,
                   err, sizeof(err));
    /* Use host/dev + ent[k].offset_in_slab ... */
}

for (int i = 0; i < n_out; i++) ei_release(s, handles[i], err, sizeof(err));
```

`ei_fault_to_cpu` and `ei_fault_to_gpu` expand `n_keys * n_rows` entries,
keys outer, rows inner. `ei_handle_info` returns the slab staging base
and entries. For cuFile direct-device chunks `host_ptr` is NULL; use the
device pointer/offset or the engine-emitted table.

### CSR row faults and tables

The router contract is a CUDA-side CSR pair:

- `gather_ids_dev`: int32 CUDA tensor `(T,)`; accepted and carried by
  the front-end but currently not dereferenced by the engine.
- `expert_offsets_dev`: int64 CUDA tensor `(E+1,)`, monotonic with
  `offsets[0] == 0` and `offsets[E] == T`.
- `n_experts = E`, `n_tokens = T`.

Calls:

- `ei_fault_from_csr(...)`: derives active expert ids with nonzero
  count and faults their rows.
- `ei_fault_from_csr_tables(..., key_ids, n_keys, ..., table_dev,
  rowmap_dev, &n_active, ...)`: faults and writes the kernel addressing
  table and dense rowmap.
- `ei_fault_from_csr_blob_tables(..., blob_key_id, n_fields,
  field_off, field_len, ...)`: single slab key per expert with packed
  field offsets/lengths.
- Python wrappers additionally expose `fault_from_csr_table`,
  `fault_from_csr_device_tables`, `fault_from_csr_device_tables_lease`,
  and `fault_from_csr_device_tables_blob_lease`.

Table and rowmap are caller-owned device buffers:

- `table_dev`: int64 `(n_experts * out_fields, 2)` capacity; the engine
  writes `(address, byte_length)` pairs for active rows in ascending
  active-row order, fields in layer/key order. `out_fields` is
  `n_fields` for blob layouts, otherwise `n_keys`. Only the first
  `n_active * out_fields` pairs are meaningful.
- `rowmap_dev`: int32 `(n_experts,)`, dense active-row index `0..n_active-1`
  for active experts and `-1` for inactive experts. Kernels skip `-1`.
- `n_active_out`: host int set after the table pass (before table
  buffers are consumed on device).
- The engine validates every active `(row, field)` is placed; a gap is
  `EI_ERR_INVALID`.

Placement table fields may point at slab device memory, resident GPU
slots, or admission destinations. For cuFile direct chunks the address
is the registered slab device base plus `offset_in_slab`.

## Async batches and streaming ready ranges

Async APIs queue the fault on the engine worker and return a batch id (C
ABI) or `BatchLease` (Python). The worker derives active rows, builds
tables, issues transfers, and records a batch ready event.

C ABI submit functions:

```c
ei_fault_from_csr_tables_async(...);
ei_fault_from_csr_blob_tables_async(...);
ei_fault_from_csr_layer_async(...);
ei_fault_from_csr_layer_stream_async(...);
```

Batch control:

- `ei_async_next_ready(src, batch, stream, &stage0, &n_stages, ...)`
  waits for the next ready range, enqueues a compute-stream wait on that
  range's event, and returns `1`; `0` means exhausted; negative is an
  error. It does not host-synchronize every chunk event.
- `ei_async_active_count(src, batch, &n_active, ...)` waits for the batch
  ready state and validates direct-device `bytes_read` results before
  returning `n_active`. Use it before compute consumes batch data.
- `ei_async_wait_stream(src, batch, stream, &n_active, ...)` waits for
  the batch ready event, validates direct-device results, enqueues a
  compute-stream wait on the batch ready event, and returns `n_active`.
- `ei_async_release(src, batch, stream, ...)` waits for batch readiness,
  orders the consumer stream, records a deferred release event on that
  stream, and returns chunks/slabs/state to engine ownership. Python's
  `BatchLease` destructor calls this.

### Streaming range semantics

`fault_from_csr_layer_stream_async` packs chunks over complete active
rows (all fields for a contiguous active-row range) and allows compute
to consume ranges as they become ready. Constraints: GPU target, no
attached pools, no resident rows, normal read plans, and table output;
violations return `EI_ERR_INVALID` rather than silently degrading.

`stage0`/`n_stages` are indices in the dense active-row order
(`0..n_active-1`), matching table row group index and the dense values
stored in `rowmap_dev`. Table/rowmap are written before reads; each
ready range carries its own CUDA event. A consumer can use the range
notifications for scheduling, but must complete `active_count()` /
`wait_stream()` validation before compute consumes the table, rowmap,
or slab data as described above.

Current consumer contract:

- Call `ei_async_next_ready` until it returns `0`.
- **Do not launch compute from `next_ready()` alone.** After draining the
  range notifications, call `ei_async_active_count` or
  `ei_async_wait_stream`; that completes the batch/table ordering and
  validates direct-device `bytes_read` results before compute consumes
  the table, rowmap, or slab data. For per-range compute that must start
  before the whole batch is validated, the current C ABI has no separate
  per-range validation call; add one before relying on partial-batch
  results for direct-device backends.
- Keep the lease alive until kernels using the table/slabs are enqueued.
- Release through the lease destructor (Python) or `ei_async_release`.

`BatchLease` in Python exposes only `next_ready()` and `active_count()`;
the destructor performs release. There is no explicit Python `release()`
method.

## Residency and pools

The engine owns the residency map and two optional arena tiers per
attached pool:

- tier 1 (GPU): permanent VRAM slot; rows ship as descriptor-only
  entries addressing `dev_buf`, with no slab/read/DMA.
- tier 2 (CPU): pinned host slot; rows are copied into a transfer slab
  per fault with no fd read.
- tier 0 / not resident: normal fd fault/admission path.

Low-level calls: `ei_residency_set`, `ei_residency_get`,
`ei_residency_clear`.

Pool calls:

- `ei_pool_attach(src, key_ids, n_keys, field_off, slot_bytes,
  gpu_budget, cpu_budget, &handle, ...)`: engine allocates both arenas
  and owns membership, slot cursors, and sticky-on-use admission. Each
  key may join one pool only.
- `ei_pool_prefill(src, handle, rows, n_rows, tier, ...)`: one batched
  fd read fills arena slots and marks rows resident.
- `ei_pool_rows(src, handle, tier, ...)`: query rows in admission order.
- `ei_residency_clear(src, ...)`: drop all marks/pools and free arenas.

Pool admission assumes host-staged slabs in the fault path; cuFile
rejects `ei_pool_attach` loudly at setup. Resident tier-1 and tier-2
rows are still honored by the direct-device fault path (tier-1
descriptor-only; tier-2 copies pinned host rows to the device slab).

## Census and debug hooks

- `ei_set_census(src, on)` arms CSR census recording and clears previous
  records. Off by default, so untraced faults pay no census work.
- `ei_census_count()` / `ei_census_get()` snapshot the preallocated
  128-slot ring of recent CSR faults; each record stores the key set and
  active rows. Python `Engine.drain_census()` returns
  `[(first_key_name, rows), ...]`.
- `ei_csr_census(src, key_ids, ...)` returns the last recorded rows for
  an exact key set (compatibility convenience wrapper; snapshot APIs
  are preferred for new code).
- `ei_set_debug_max_active(src, n)` caps active rows per CSR fault for
  low-overhead loader probes; it drops experts beyond the cap and is not
  a training path. In magi2 it requires the offload engine kernel path.

## Stats and close

- `ei_get_stats(src, &stats)` / `ei_reset_stats(src)`; Python
  `Engine.stats()` / `reset_stats()` expose the same `EiStats` fields.
- `ei_close` prints one cumulative summary line if CSR/finish calls were
  recorded; `fd_bytes` and rate cover registered I/O bytes.
- `csr_total`/`csr_s` measures the fault call; for cuFile, submission
  backpressure (`issue_s`) is included there. Waiting in
  `ei_async_active_count` for the batch ready event is outside
  `csr_total`, so use a wall-clock outer timer for full loader latency.
- `ei_trim_slabs(src, ...)` waits for deferred releases and frees cached
  slabs, deregistering cuFile buffers while keeping keys, layers, and
  residency registrations valid.
- `ei_backend_name(src)` reports `uring`, `preadv-pool`, or `cufile`.

## Python front-end quick reference

```python
from toolkit.util.weight_source import WeightSource

ws = WeightSource.open("/path/to/model.safetensors")
# Optional before first engine use:
ws.configure_engine(backend="auto", slab_bytes=0, ring_depth=0)

# Simple batched rows: {key: [row tensors]}
out = ws.fault([key0, key1], [0, 3, 5], "cuda")

# CSR table + lease path (layer descriptors registered by the tier):
# ws._engine_register_many(keys)
# layer_id = engine.register_layers([(name, key_ids, field_off, field_len)])[0]
streaming = ws.fault_from_csr_layer_tables_lease_async(
    layer_id, gather_ids, expert_offsets, device, n_fields, streaming=True)
table, rowmap, n_active, lease = streaming
# launch kernels using table[:n_active * n_fields], rowmap, n_active
# keep `lease` alive until kernels are enqueued, then drop it
```

`Engine` pybind methods include:

- `ensure_key(name, base_off, row_bytes, n_rows)`,
  `register_keys(specs)`, `register_layers(specs)`
- `fault`, `fault_csr`, `fault_table`, `fault_csr_table`,
  `fault_csr_tables`, `fault_csr_tables_lease`,
  `fault_csr_tables_lease_async`, `fault_csr_layer_tables_lease_async`,
  `fault_csr_layer_tables_stream_async`,
  `fault_csr_blob_tables_lease`, `fault_csr_blob_tables_lease_async`
- `csr_census`, `residency_set/get/clear`, `pool_attach`, `pool_prefill`,
  `pool_rows`
- `set_census`, `drain_census`, `set_debug_max_active`, `stats`,
  `reset_stats`, `trim_slabs`, `backend_name`

`WeightSource` convenience methods wrap the same engine calls:
`fault`, `fault_table`, `fault_from_csr`, `fault_from_csr_table`,
`fault_from_csr_device_tables`,
`fault_from_csr_device_tables_lease`,
`fault_from_csr_device_tables_blob_lease`, and
`fault_from_csr_layer_tables_lease_async`. `WeightSource.close()` drops
the engine reference and closes the row fd.

## Error and alignment rules

- Every C ABI call returns `EI_OK` or a negative `EI_ERR_*`; check it
  and surface `errbuf` unchanged in diagnostics.
- Short reads, submission errors, missing CSR sequence/validation
  errors, and CUDA failures are loud; the engine never retries,
  zero-fills, or silently switches backends.
- A batch that needs more handles than `max_handles` returns
  `EI_ERR_FULL` with the required count; callers resize and retry.
  Python `run_fault` does this automatically.
- `ei_handle_info`/`ei_handle_entry_addrs` pointers are valid only until
  release. Do not use table/rowmap/slab addresses after releasing the
  owning handle/lease.
- For direct cuFile, key/slab/range alignment is mandatory; violations
  fail at open/key registration/transfer time before I/O.
- A `BatchLease` or sync handle must outlive all compute kernels that
  address its table or slabs. Enqueue dependent kernels on the supplied
  compute stream, then release.
- In Python, release/unregister state through the tier's named methods
  (`release_layer`, `release_held`, `drain`) rather than assigning
  `None` to attributes; leases and tensor deleters perform the engine
  release.
