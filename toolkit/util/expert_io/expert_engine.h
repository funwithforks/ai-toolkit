/* expert_engine.h -- C ABI of the expert fault engine.
 *
 * Batched, row-addressable reads of packed checkpoint regions ("expert
 * rows") into transfer slabs, with one DMA per slab onto the GPU. The
 * core links no Python and no torch: the Python front-end (expert_io/
 * __init__.py + expert_io_py.cpp) and a future C++ router call the same
 * symbols. All addresses the ABI passes or returns are raw pointers.
 *
 * Threading: one EiSource is driven by a single consumer thread
 * (the training forward loop); calls are not re-entrant across
 * threads on the same source. ei_wait may only be called for
 * handles obtained from the same source. The residency table, the
 * attached pools (membership, cursors, admission) and the CSR
 * census map follow the same contract: they are mutated
 * (ei_residency_set/clear, ei_pool_attach/prefill, fault-path
 * admission, ei_set_census, fault recording) and read only from
 * that consumer thread, unguarded by s->mu; a second thread
 * driving the same source is a contract violation, not a race to
 * tolerate.
 *
 * Failure discipline: every short read, submission error, or CUDA
 * error is recorded on the source and reported (non-EI_OK + message
 * naming file/offset/shortfall) from the call that detects it or
 * from ei_wait for asynchronous legs. Nothing is silently retried,
 * skipped, or zero-filled.
 */
#ifndef EXPERT_ENGINE_H
#define EXPERT_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EiSource EiSource;

/* One addressable tensor region registered with the source. Row r of
 * the region sits at [base_off, base_off + row_bytes) -- the caller
 * computes base_off from its header metadata (safetensors
 * data_start + data_offsets[0]); the engine parses no headers. */
typedef struct {
    uint32_t key_id;    /* caller-chosen id, used in jobs and entries */
    const char *name;   /* informational: appears in error strings only */
    uint64_t base_off;  /* absolute file offset of row 0 */
    uint64_t row_bytes; /* bytes of one row */
    uint64_t n_rows;    /* leading-dim bound; rows >= n_rows are rejected */
} EiKeySpec;

/* One delivered (key,row) run inside a slab. */
typedef struct {
    uint32_t key_id;
    uint64_t row;
    uint64_t offset_in_slab; /* start of this region inside the slab */
    uint64_t length;         /* bytes (== row_bytes of the key) */
} EiEntry;

/* Residency slot: where a resident row's bytes live. tier 1 = gpu pool
 * (dev_buf is the permanent VRAM slot, served as a descriptor); tier 2 = cpu
 * pool (host_buf is the permanent pinned-RAM slot, served by memcpy into a
 * transfer slab per fault -- transient VRAM only, never a permanent card
 * allocation); tier 0 means "not resident". */
typedef struct {
    int tier;
    void *host_buf;
    void *dev_buf;
    uint64_t len;
} EiResidentSlot;

/* backend: EI_BACKEND_AUTO probes uring then falls to the preadv pool
 * (the choice + reason prints once at ei_open); the forced values are
 * test entry points so a harness can exercise each backend explicitly.
 * EI_BACKEND_CUFILE requires cuFile/GDS O_DIRECT support, GPU target only,
 * no attached pools, and 4 KiB aligned key/row/entry geometry; it refuses
 * loudly instead of falling back. */
#define EI_BACKEND_AUTO 0
#define EI_BACKEND_URING 1
#define EI_BACKEND_POOL 2
#define EI_BACKEND_CUFILE 3

#define EI_OK 0
#define EI_ERR_INVALID (-2) /* bad argument: unknown key, row out of range */
#define EI_ERR_IO (-3)      /* short read / submission / errno from the fd */
#define EI_ERR_CUDA (-4)    /* CUDA runtime error (staging or CSR readback) */
#define EI_ERR_FULL (-5)    /* batch needs more slabs than the pool holds */

/* Cumulative loader counters and phase timings for this source. Counters are
 * updated on the single consumer thread inside the fault/finish calls; no
 * logging, allocation or synchronization is added to the load path. */
typedef struct {
    uint64_t csr_calls;
    uint64_t finish_calls;
    uint64_t rows_raw;
    uint64_t rows;
    uint64_t fd_bytes;
    uint64_t entries;
    uint64_t chunks;
    uint64_t jobs;
    uint64_t res_entries;
    uint64_t cpu_direct_bytes;
    uint64_t admit_gpu_bytes;
    double csr_total;
    double fault_total;
    double finish_total;
    double req_setup;
    double prep_launch;
    double prep_wait;
    double csr_host;
    double validate;
    double res_split;
    double plan;
    double bind;
    double issue;
    double read_wait;
    double complete_dma;
    double publish;
    double table;
    double tab_wait;
} EiStats;

/* slab_bytes / ring_depth: transfer-staging sizing. 0 selects
 * implementation defaults (32 MiB slab; configured ring_depth default).
 * Slabs are staging, not a cache: bytes are valid only between the fault
 * call that returned the handle and its ei_release. Released slabs stay
 * in engine high-water free lists until ei_trim_slabs or ei_close. */
EiSource *ei_open(int fd, const char *file_label,
                  const EiKeySpec *keys, int n_keys,
                  int backend, uint64_t slab_bytes, int ring_depth,
                  char *errbuf, size_t errbuf_len);
void ei_close(EiSource *src);

/* Register additional key regions after open (front-ends discover
 * geometry lazily, per layer). Duplicate key_id or zero geometry is
 * rejected loudly. Reads never started against a key share nothing with
 * it, so growth is safe with no in-flight quiesce. */
int ei_add_keys(EiSource *src, const EiKeySpec *keys, int n_keys,
                char *errbuf, size_t errbuf_len);

/* Register a layer descriptor: ordered field key ids and, for a blob-style
 * single-slot layer, the packed field offsets/lengths. Callers submit by
 * layer_id instead of passing key/field arrays per fault. */
typedef struct {
    uint32_t layer_id;
    const char *name;
    const uint32_t *key_ids;
    int n_keys;
    const uint64_t *field_off;
    const uint64_t *field_len;
    int n_fields;
} EiLayerSpec;

int ei_add_layers(EiSource *src, const EiLayerSpec *layers, int n_layers,
                  char *errbuf, size_t errbuf_len);

/* Fault rows x keys as one batch into host slabs. No CUDA contact on
 * this path (buffers are page-aligned, not pinned). jobs = every
 * (key_ids[i], rows[j]) pair, keys outer. Returns n_out handles;
 * entries describe placement inside each slab. */
int ei_fault_to_cpu(EiSource *src, const uint32_t *key_ids, int n_keys,
                    const uint64_t *rows, int n_rows,
                    uint64_t *out_handles, int max_handles, int *n_out,
                    char *errbuf, size_t errbuf_len);

/* Same job expansion onto the GPU: fill pinned staging slabs, then one
 * cudaMemcpyAsync H2D per slab on cuda_stream, event-recorded. Rows already
 * marked resident (ei_residency_set) are not read from the fd: gpu-tier rows
 * ship as one descriptor-only handle addressing the slot dev_bufs; cpu-tier
 * rows are memcpy'd from their pinned host_buf into a slab, then DMA'd. */
int ei_fault_to_gpu(EiSource *src, const uint32_t *key_ids, int n_keys,
                    const uint64_t *rows, int n_rows, void *cuda_stream,
                    uint64_t *out_handles, int max_handles, int *n_out,
                    char *errbuf, size_t errbuf_len);

/* CSR form of a router release: reads expert_offsets_dev
 * (n_experts + 1 int64 device pointers, flash_mh_moe_global_sort
 * contract) on cuda_stream, validates offsets[0] == 0, monotonic
 * offsets, and offsets[n_experts] == n_tokens, and faults every expert
 * id with nonzero count across key_ids onto the GPU. gather_ids_dev is
 * accepted and not dereferenced; NULL is valid. */
int ei_fault_from_csr(EiSource *src, const void *gather_ids_dev,
                      const void *expert_offsets_dev, int64_t n_experts,
                      int64_t n_tokens,
                      const uint32_t *key_ids, int n_keys,
                      void *cuda_stream,
                      uint64_t *out_handles, int max_handles, int *n_out,
                      char *errbuf, size_t errbuf_len);

/* Router hand-off form of the CSR fault: same batch expansion, plus the
 * addressing the grouped expert kernels consume, written by the engine to
 * device buffers in the same pass (no host-side re-derivation anywhere):
 *   table_dev  -- caller-owned device int64 [(n_experts*n_keys), 2]
 *     capacity: (addr, len) pairs, row-major over ascending active rows,
 *     fields in key_ids order; first n_active rows are meaningful.
 *     Resident rows carry their slot device address; staged rows carry
 *     slab_base + offset_in_slab.
 *   rowmap_dev -- device int32 [n_experts]: dense staged slot per row,
 *     -1 for rows with zero token count (kernels skip those).
 *   n_active_out -- host int: rows with nonzero count.
 * Every (row, key) must be placed by the expansion; a missing pair is
 * EI_ERR_INVALID, never a silent gap. */
int ei_fault_from_csr_tables(EiSource *src, const void *gather_ids_dev,
                             const void *expert_offsets_dev, int64_t n_experts,
                             int64_t n_tokens,
                             const uint32_t *key_ids, int n_keys,
                             void *cuda_stream,
                             uint64_t *out_handles, int max_handles, int *n_out,
                             void *table_dev, void *rowmap_dev,
                             int *n_active_out,
                             char *errbuf, size_t errbuf_len);

/* Blob-layout CSR table pass: one contiguous slot key per expert row,
 * with the packed field offsets/lengths emitted into the device table for
 * each active row (field order follows field_off/field_len). */
int ei_fault_from_csr_blob_tables(EiSource *src, const void *gather_ids_dev,
                                  const void *expert_offsets_dev,
                                  int64_t n_experts, int64_t n_tokens,
                                  uint32_t blob_key_id, int n_fields,
                                  const uint64_t *field_off,
                                  const uint64_t *field_len,
                                  void *cuda_stream,
                                  uint64_t *out_handles, int max_handles,
                                  int *n_out, void *table_dev,
                                  void *rowmap_dev, int *n_active_out,
                                  char *errbuf, size_t errbuf_len);

/* Async submit variants: queue the CSR table pass on the engine completion
 * worker, using an engine copy stream for table/data transfers. Wait until
 * the batch ready event is recorded, enqueue a compute-stream wait on that
 * event, and return the active count. Release the batch only after compute
 * kernels using the tables/slabs have been enqueued on that stream. Callers
 * serialize source access: wait for the queued batch before issuing another
 * source call; the worker mutates source state during the batch. */
int ei_fault_from_csr_tables_async(EiSource *src, const void *gather_ids_dev,
                                   const void *expert_offsets_dev,
                                   int64_t n_experts, int64_t n_tokens,
                                   const uint32_t *key_ids, int n_keys,
                                   void *cuda_stream, void *table_dev,
                                   void *rowmap_dev, uint64_t *out_batch,
                                   char *errbuf, size_t errbuf_len);
int ei_fault_from_csr_blob_tables_async(
    EiSource *src, const void *gather_ids_dev,
    const void *expert_offsets_dev, int64_t n_experts, int64_t n_tokens,
    uint32_t blob_key_id, int n_fields, const uint64_t *field_off,
    const uint64_t *field_len, void *cuda_stream, void *table_dev,
    void *rowmap_dev, uint64_t *out_batch, char *errbuf, size_t errbuf_len);
int ei_fault_from_csr_layer_async(EiSource *src, uint32_t layer_id,
                                  const void *gather_ids_dev,
                                  const void *expert_offsets_dev,
                                  int64_t n_experts, int64_t n_tokens,
                                  void *cuda_stream, void *table_dev,
                                  void *rowmap_dev, uint64_t *out_batch,
                                  char *errbuf, size_t errbuf_len);
int ei_fault_from_csr_layer_stream_async(
    EiSource *src, uint32_t layer_id, const void *gather_ids_dev,
    const void *expert_offsets_dev, int64_t n_experts, int64_t n_tokens,
    void *cuda_stream, void *table_dev, void *rowmap_dev,
    uint64_t *out_batch, char *errbuf, size_t errbuf_len);
/* Streaming batches deliver complete-row stage ranges in order. Returns 1
 * with the next range after enqueueing a compute-stream wait on its event,
 * 0 when exhausted, or a negative EI error. Direct-device I/O results are
 * validated by ei_async_active_count / ei_async_wait_stream before compute
 * consumes the batch data. */
int ei_async_next_ready(EiSource *src, uint64_t batch, void *cuda_stream,
                        int *stage0, int *n_stages, char *errbuf,
                        size_t errbuf_len);
int ei_async_active_count(EiSource *src, uint64_t batch, int *n_active,
                          char *errbuf, size_t errbuf_len);
int ei_async_wait_stream(EiSource *src, uint64_t batch, void *cuda_stream,
                         int *n_active_out, char *errbuf, size_t errbuf_len);
int ei_async_release(EiSource *src, uint64_t batch, void *cuda_stream,
                     char *errbuf, size_t errbuf_len);

/* Active rows of the most recent ei_fault_from_csr* for this key set
 * (router census source): copies up to cap rows into rows_out, returns
 * the count, or -1 when no CSR fault has been recorded for these keys. */
int ei_csr_census(EiSource *src, const uint32_t *key_ids, int n_keys,
                  uint64_t *rows_out, int cap,
                  char *errbuf, size_t errbuf_len);

/* Block until every read (and, for GPU slabs, the DMA event) completed.
 * Propagates asynchronous errors once, loudly. */
int ei_wait(EiSource *src, uint64_t handle, char *errbuf, size_t errbuf_len);

/* Wait for completion of a whole batch of handles, reporting the first
 * asynchronous error. Split from the fault calls so a caller can do other
 * work between issue and wait (and so no terminal cudaEventSynchronize ever
 * runs with the GIL held). */
int ei_finish(EiSource *src, const uint64_t *handles, int n_handles,
              char *errbuf, size_t errbuf_len);

/* Return a slab to its pool. For host-staged GPU slabs this waits for the
 * chunk DMA event; for direct-device (cuFile) chunks the slab is deferred
 * on the consumer stream so reuse waits for work already enqueued there.
 * ei_wait remains the error-reporting call. */
int ei_release(EiSource *src, uint64_t handle, char *errbuf, size_t errbuf_len);

/* Slab descriptor: host_ptr is the staging base for host-staged slabs
 * (NULL for direct-device cuFile slabs), dev_ptr the device slab/mirror,
 * entries/n_entries the placed (key,row) runs. Valid from the fault call
 * until ei_release. */
int ei_handle_info(EiSource *src, uint64_t handle, void **host_ptr,
                   void **dev_ptr, int *is_gpu,
                   const EiEntry **entries, int *n_entries,
                   char *errbuf, size_t errbuf_len);

/* "uring", "preadv-pool", or "cufile" -- the backend actually selected. */
const char *ei_backend_name(EiSource *src);

/* Copy the cumulative loader stats, or clear them. */
int ei_get_stats(EiSource *src, EiStats *out);
int ei_reset_stats(EiSource *src);

/* Wait for pending deferred slab releases and free cached staging slabs
 * (including cuFile buffer deregistration). Keys, layers, and residency
 * registrations remain valid; later faults allocate fresh slabs. */
int ei_trim_slabs(EiSource *src, char *errbuf, size_t errbuf_len);

/* Residency: mark a row as held in a GPU or CPU pool so the fault path does
 * not re-read it from the fd. tier 1 = gpu pool, tier 2 = cpu pool. The row
 * must be within the key's registered range; the buffers are caller-owned
 * (the pool arenas): dev_buf is the row's permanent VRAM slot, required for
 * the gpu tier; host_buf is the pinned arena row, required for the cpu tier
 * (cpu rows hold no VRAM -- they are memcpy'd into a transfer slab per
 * fault). Resident rows are served on GPU-target faults only. This is the
 * low-level primitive behind the pool machinery below (and the synthetic
 * tests); production membership is created by ei_pool_attach/prefill and by
 * fault-path admission, never by hand. */
int ei_residency_set(EiSource *src, uint32_t key_id, uint64_t row, int tier,
                     void *host_buf, void *dev_buf, uint64_t len,
                     char *errbuf, size_t errbuf_len);

/* Look up one row's residency. out->tier is 0 when the row is not resident. */
int ei_residency_get(EiSource *src, uint32_t key_id, uint64_t row,
                     EiResidentSlot *out, char *errbuf, size_t errbuf_len);

/* Drop all residency marks and attached pools (the engine's whole
 * residency/admission state) and free the engine-owned tier arenas. */
int ei_residency_clear(EiSource *src, char *errbuf, size_t errbuf_len);

/* CSR census recording (the routing-census debug feed) is OFF by default:
 * the fault path writes the per-key-set record only while enabled, so an
 * untraced run pays nothing for it. enable: nonzero = on (clears the
 * previous forward's records). */
int ei_set_census(EiSource *src, int enable);

/* Snapshot access to the recorded CSR census records. */
int ei_census_count(EiSource *src);
int ei_census_get(EiSource *src, int idx, uint32_t *keys, int max_keys,
                  int *n_keys, uint64_t *rows, int max_rows, int *n_rows,
                  char *errbuf, size_t errbuf_len);

/* Debug: cap the number of active rows derived from each CSR request; 0
 * disables the cap. Intended for low-overhead loader probes. */
int ei_set_debug_max_active(EiSource *src, int max_active);

/* Attach the pool for one layer: the field keys (registered with
 * ei_add_keys), their byte offsets inside a packed slot, the slot size, and
 * per-tier row budgets. The engine allocates and owns both tier arenas;
 * out_handle is the pool handle used by prefill/rows and returned in
 * *out_handle. One call at load; the engine then owns membership, slot
 * assignment (cursor: gpu tier first, then cpu overflow, then nothing) and
 * sticky-on-use admission inside the GPU fault path -- callers keep no
 * mirror and re-register nothing. Each key may join one pool only. Faults
 * whose key set is not exactly one pool's membership read the fd and admit
 * nothing. */
int ei_pool_attach(EiSource *src, const uint32_t *key_ids, int n_keys,
                   const uint64_t *field_off, uint64_t slot_bytes,
                   uint64_t gpu_budget, uint64_t cpu_budget,
                   int64_t *out_handle, char *errbuf, size_t errbuf_len);

/* Admit explicit rows to one pool side now (the expert_residency_list
 * pre-load): one batched fd read fills the arena slots and marks them.
 * Refuses rows already resident and batches that overflow the budget.
 * Returns the number of rows admitted. */
int ei_pool_prefill(EiSource *src, int64_t pool_handle,
                    const uint64_t *rows, int n_rows, int tier,
                    char *errbuf, size_t errbuf_len);

/* Rows held in one pool side, in admission (slot) order: copies up to cap
 * into rows_out, returns the count, or -1 when the handle has no pool. */
int ei_pool_rows(EiSource *src, int64_t pool_handle, int tier,
                 uint64_t *rows_out, int cap,
                 char *errbuf, size_t errbuf_len);

/* Per-entry absolute device addresses of a resident handle's entries (the
 * slot dev_bufs the fault path served without an fd read). *addrs is NULL
 * for pool (non-resident) chunks, whose addresses come from ei_handle_info
 * slab base + offset_in_slab as before. */
int ei_handle_entry_addrs(EiSource *src, uint64_t handle,
                          const uint64_t **addrs, int *n,
                          char *errbuf, size_t errbuf_len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EXPERT_ENGINE_H */
