/* expert_io.cpp -- expert fault engine (C ABI core; see expert_engine.h).
 *
 * Batch model: a fault call expands (keys x rows) jobs into chunk-sized
 * slabs and issues every read immediately (io_uring batch or the preadv
 * worker pool). Each chunk's single H2D cudaMemcpyAsync goes to the
 * caller's stream the moment that chunk's reads complete, so chunk k+1's
 * reads overlap chunk k's DMA. The consumer thread owns submission and
 * completion (single-consumer contract from the header); pool-backend
 * reads execute on worker threads.
 *
 * Slabs are transfer staging: bytes are valid from the fault call that
 * returned the handle until its ei_release. Residency mass and admission
 * live in the attached engine-owned pools; slabs are never a long-lived
 * cache.
 *
 * Read scope is exact byte arithmetic the caller registered (row r of a
 * region = [base_off + r*row_bytes, +row_bytes)); the engine parses no
 * checkpoint headers and knows nothing about any particular model.
 */
#include "expert_engine.h"
#include "expert_prep.h"

#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include(<cufile.h>)
#include <cufile.h>
#define EI_HAVE_CUFILE 1
#else
#define EI_HAVE_CUFILE 0
#endif
#else
#define EI_HAVE_CUFILE 0
#endif

#include <dlfcn.h>
#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <linux/io_uring.h>

constexpr uint64_t kDefaultSlabBytes = 32ull << 20;
constexpr int kDefaultRingDepth = 3;
constexpr int kPoolWorkers = 8;
constexpr unsigned kUringEntries = 1024;
constexpr int kChunkNormal = 0;
constexpr int kChunkCpuDirect = 1;
constexpr int kChunkAdmitGpu = 2;
constexpr int kTableSlots = 8;

static double ei_now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct EiPhaseTimer {
    double *acc;
    double t0 = ei_now_s();
    explicit EiPhaseTimer(double &a) : acc(&a) {}
    ~EiPhaseTimer() { *acc += ei_now_s() - t0; }
};

/* ------------------------------------------------------------------ */
/* io_uring minimal wrapper (UAPI only, no liburing).                  */
/* Fixed file; plain (unregistered) buffers: pinned staging pages are  */
/* already non-movable, so IORING_REGISTER_BUFFERS saves nothing here;  */
/* revisit under measurement if profiling says otherwise.              */
/* ------------------------------------------------------------------ */
struct Uring {
    int fd = -1;
    struct io_uring_sqe *sqes = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_ring_mask = nullptr,
             *sq_array = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_ring_mask = nullptr,
             *cq_overflow = nullptr;
    void *sq_mmap = nullptr, *cq_mmap = nullptr, *sqe_mmap = nullptr;
    size_t sq_sz = 0, cq_sz = 0, sqe_sz = 0;
    unsigned submitted = 0;  /* SQEs accepted by the kernel */

    bool setup(unsigned entries) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return false;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        sqe_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sq_mmap = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sq_mmap == MAP_FAILED) { teardown(); return false; }
        cq_mmap = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_mmap == MAP_FAILED) { teardown(); return false; }
        sqe_mmap = mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sqe_mmap == MAP_FAILED) { teardown(); return false; }
        sqes = static_cast<struct io_uring_sqe *>(sqe_mmap);
        char *sqb = static_cast<char *>(sq_mmap);
        char *cqb = static_cast<char *>(cq_mmap);
        cqes = reinterpret_cast<struct io_uring_cqe *>(cqb + p.cq_off.cqes);
        sq_head = reinterpret_cast<unsigned *>(sqb + p.sq_off.head);
        sq_tail = reinterpret_cast<unsigned *>(sqb + p.sq_off.tail);
        sq_ring_mask = reinterpret_cast<unsigned *>(sqb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<unsigned *>(sqb + p.sq_off.array);
        cq_head = reinterpret_cast<unsigned *>(cqb + p.cq_off.head);
        cq_tail = reinterpret_cast<unsigned *>(cqb + p.cq_off.tail);
        cq_ring_mask = reinterpret_cast<unsigned *>(cqb + p.cq_off.ring_mask);
        cq_overflow = reinterpret_cast<unsigned *>(cqb + p.cq_off.overflow);
        return true;
    }

    void teardown() {
        if (sq_mmap) munmap(sq_mmap, sq_sz);
        if (cq_mmap) munmap(cq_mmap, cq_sz);
        if (sqe_mmap) munmap(sqe_mmap, sqe_sz);
        sq_mmap = cq_mmap = sqe_mmap = nullptr;
        sqes = nullptr;
        if (fd >= 0) close(fd);
        fd = -1;
    }

    bool register_fd(int file_fd) {
        return (int)syscall(__NR_io_uring_register, fd, IORING_REGISTER_FILES,
                            &file_fd, 1) == 0;
    }

    bool sq_full() const {
        return *sq_tail - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE) >=
               (unsigned)(*sq_ring_mask + 1);
    }

    bool queue_read(void *buf, unsigned len, long long off, uint64_t tag) {
        if (sq_full()) return false;
        unsigned tail = *sq_tail;
        struct io_uring_sqe &sqe = sqes[tail & *sq_ring_mask];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.flags = IOSQE_FIXED_FILE;
        sqe.fd = 0;  /* index into the registered file table (size 1) */
        sqe.off = off;
        sqe.addr = reinterpret_cast<__u64>(buf);
        sqe.len = len;
        sqe.user_data = tag;
        sq_array[tail & *sq_ring_mask] = tail & *sq_ring_mask;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        return true;
    }

    void kick() {
        unsigned to_submit = *sq_tail - submitted;
        if (!to_submit) return;
        long r;
        do {
            r = syscall(__NR_io_uring_enter, fd, to_submit, 0u, 0, nullptr,
                        (size_t)0);
        } while (r < 0 && errno == EINTR);
        if (r > 0) submitted += (unsigned)r;
    }

    /* Block for at least one completion; cb sees every CQE it consumes.
     * false only when io_uring_enter failed outright. */
    template <typename Fn>
    bool reap_one_blocking(Fn cb) {
        kick();
        for (;;) {
            unsigned head = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
            unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            if (head != tail) {
                cb(cqes[head & *cq_ring_mask]);
                __atomic_store_n(cq_head, head + 1, __ATOMIC_RELEASE);
                return true;
            }
            long r = syscall(__NR_io_uring_enter, fd, 0u, 1u,
                             IORING_ENTER_GETEVENTS, nullptr, (size_t)0);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) return false;
        }
    }
};

/* ------------------------------------------------------------------ */
/* chunks, slabs, jobs, source                                         */
/* ------------------------------------------------------------------ */
struct Slab {
    void *host = nullptr;
    void *dev = nullptr;  /* device mirror; GPU slabs only */
    bool pinned = false;
    bool cufile_reg = false;
};

struct EiSource;

struct LayerDesc {
    std::string name;
    std::vector<uint32_t> key_ids;
    std::vector<uint64_t> field_off;
    std::vector<uint64_t> field_len;
};

struct DeferredSlabs {
    cudaEvent_t ev = nullptr;
    std::vector<Slab *> gpu;
    std::vector<Slab *> cpu;
    std::vector<cudaEvent_t> chunk_ev;
};

struct CensusRecord {
    uint64_t seq = 0;
    uint32_t key_off = 0;
    uint32_t n_keys = 0;
    uint32_t row_off = 0;
    uint32_t n_rows = 0;
};

struct ReadyBatch {
    int stage0 = 0;
    int n_stages = 0;
    cudaEvent_t ev = nullptr;
};

struct AsyncBatch {
    EiSource *src = nullptr;
    uint64_t id = 0;
    int device = -1;
    bool is_blob = false;
    uint32_t blob_key_id = 0;
    int n_fields = 0;
    const LayerDesc *layer = nullptr;
    bool complete_rows = false;
    bool streaming = false;
    std::deque<ReadyBatch> ready_batches;
    bool batch_done = false;
    std::vector<uint32_t> key_ids;
    std::vector<uint64_t> field_off, field_len;
    const void *gather_ids_dev = nullptr;
    const void *expert_offsets_dev = nullptr;
    int64_t n_experts = 0, n_tokens = 0;
    void *cuda_stream = nullptr;
    void *table_dev = nullptr;
    void *rowmap_dev = nullptr;
    std::vector<uint64_t> handles;
    int n_active = 0;
    cudaEvent_t ready = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    bool ready_flag = false;
    bool failed = false;
    int err_code = EI_OK;
    std::string err;
};

struct Chunk {
    Slab *slab = nullptr;
    std::vector<EiEntry> entries;
    std::vector<long long> file_off;
    bool cufile_direct = false;
    std::vector<uint64_t> entry_addrs; /* per-entry absolute device addr when destination-addressed */
    std::vector<void *> cpu_src;       /* per-entry pinned source for kChunkCpuDirect */
    std::vector<void *> admit_dst;     /* per-entry CPU-arena slot for tier-2 admission */
    int mode = kChunkNormal;
    size_t job0 = 0, njobs = 0;        /* index into the batch jobs table */
    std::atomic<int> pending{0};
    cudaStream_t stream = nullptr;
    uint64_t dma_seq = 0;
    bool is_gpu = false;
    bool reads_done = false;
    bool ev_done = false;   /* cpu chunks start done; gpu after event sync */
    int cf_pending = 0;
    int stage0 = 0;
    int n_stages = 0;
    bool resident = false;  /* descriptor-only: slot dev_bufs, no slab, no fd read */
    bool failed = false;
    int err_code = EI_OK;
    std::string err;
    cudaEvent_t ev = nullptr;
};

/* One submitted read. Shared by both backends: uring completes via its
 * CQE (tag = index into the batch job table), the pool via worker call.
 * src_mem non-null marks a cpu-pool resident row: the bytes are memcpy'd
 * from the pinned arena instead of read from the fd. */
struct JobCtx {
    Chunk *chunk;
    void *dst;
    uint64_t len;
    long long off;   /* file offset, for error strings */
    void *src_mem = nullptr;
};

/* Residency: rows held in a GPU or CPU pool instead of re-read from the fd.
 * tier 1 = gpu pool: dev_buf is the permanent VRAM slot, served as a
 * descriptor (no slab, no read, no copy). tier 2 = cpu pool: host_buf is
 * the permanent pinned-RAM slot, served by memcpy into a transfer slab per
 * fault (VRAM use is transient, only while delivered tensors live). This
 * map is the SOLE residency record -- pool membership, slot assignment and
 * admission all live here (ei_pool_attach); callers never mirror it. */
struct ResidentSlot {
    int tier;        /* 1 = gpu, 2 = cpu */
    void *host_buf;  /* pinned arena row (cpu tier), else null */
    void *dev_buf;   /* VRAM spot holding the row's bytes (gpu tier) */
    uint64_t len;    /* bytes */
    bool warned = false; /* demotion notice printed once per slot */
};

struct EiKeyResidency {
    std::map<uint64_t, ResidentSlot> slots;  /* row -> buffer */
};

/* One attached pool: a layer's field keys sharing slot offsets inside two
 * engine-owned arenas. Cursors fill slot k in admission order: the first
 * gpu_budget rows pack into gpu VRAM, the next cpu_budget into pinned
 * host. A faulted row with cursor room sticks (copied from its completed
 * slab, marked resident); when both are full the miss stays transient and
 * nothing further is considered. No eviction. */
struct EiPool {
    void *gpu = nullptr;   /* budget-slot_bytes VRAM arena (engine-owned) */
    void *cpu = nullptr;   /* budget-slot_bytes pinned arena (engine-owned) */
    std::vector<uint32_t> key_ids;
    std::vector<uint64_t> field_off;  /* byte offset of each key in a slot */
    uint64_t slot_bytes = 0;
    uint64_t gpu_budget = 0, cpu_budget = 0;
    uint64_t gpu_used = 0, cpu_used = 0;
    std::vector<uint64_t> gpu_rows, cpu_rows;  /* admitted, cursor order */
};

struct EiSource {
    int fd = -1;
    std::string label;
    std::vector<EiKeySpec> keys;
    std::map<uint32_t, size_t> key_index;
    std::map<uint32_t, LayerDesc> layers;

    int backend = EI_BACKEND_POOL;
    uint64_t slab_bytes = kDefaultSlabBytes;
    int ring_depth = kDefaultRingDepth;

    Uring ring;

    std::vector<Slab *> cpu_free, gpu_free;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<JobCtx *> jobq;  /* POOL backend work queue */
    bool quit = false;
    std::vector<std::thread> workers;
    std::vector<cudaEvent_t> ev_free;

    uint64_t next_handle = 1;
    uint64_t next_dma_seq = 1;
    std::map<uint64_t, Chunk *> chunks;

    void *req_host = nullptr;  /* pinned-mapped CSR request buffer */
    void *req_dev = nullptr;
    size_t req_cap = 0;
    uint64_t req_seq = 0;
    cudaEvent_t prep_ev = nullptr;
#if EI_HAVE_CUFILE
    void *cf_lib = nullptr;
    CUfileHandle_t cf_fh = nullptr;
    int cf_fd = -1;
    CUfileError_t (*cf_driver_open)(void) = nullptr;
    CUfileError_t (*cf_driver_close)(void) = nullptr;
    CUfileError_t (*cf_handle_register)(CUfileHandle_t *,
                                        CUfileDescr_t *) = nullptr;
    void (*cf_handle_deregister)(CUfileHandle_t) = nullptr;
    CUfileError_t (*cf_buf_register)(const void *, size_t, int) = nullptr;
    CUfileError_t (*cf_buf_deregister)(const void *) = nullptr;
    ssize_t (*cf_read)(CUfileHandle_t, void *, size_t, off_t, off_t) = nullptr;
    CUfileError_t (*cf_batch_setup)(CUfileBatchHandle_t *, unsigned) = nullptr;
    CUfileError_t (*cf_batch_submit)(CUfileBatchHandle_t, unsigned,
                                     CUfileIOParams_t *, unsigned) = nullptr;
    CUfileError_t (*cf_batch_get_status)(CUfileBatchHandle_t, unsigned,
                                         unsigned *, CUfileIOEvents_t *,
                                         struct timespec *) = nullptr;
    CUfileError_t (*cf_batch_cancel)(CUfileBatchHandle_t) = nullptr;
    void (*cf_batch_destroy)(CUfileBatchHandle_t) = nullptr;
    CUfileError_t (*cf_driver_get_properties)(CUfileDrvProps_t *) = nullptr;
    CUfileDrvProps_t cf_props{};
    bool cf_props_ok = false;
#endif
    int debug_max_active = 0;  /* debug probe cap per CSR fault; 0 = off */
    EiStats stats{};

    struct TableSlot {
        void *host = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        bool in_use = false;
    };
    TableSlot tab_slots[kTableSlots];
    int tab_next = 0;

    /* Preallocated CSR census ring: one record per fault while armed. */
    static constexpr size_t kCensusSlots = 128;
    std::vector<CensusRecord> census_records;
    std::vector<uint32_t> census_keys;
    std::vector<uint64_t> census_rows;
    size_t census_keys_per_slot = 0;
    size_t census_rows_per_slot = 0;
    uint64_t census_seq = 0;
    bool census_on = false;

    /* Attached pools (sticky-on-use admission). pool_index maps every
     * member key_id to its group in pool_list. */
    std::vector<EiPool> pool_list;
    std::map<uint32_t, size_t> pool_index;

    /* Residency table: key_id -> row -> buffer slot. Populated by pool
     * attach/prefill and fault-path admission (or direct ei_residency_set);
     * consulted once per (key,row) before issuing reads so resident rows are
     * not re-read from the fd. */
    std::map<uint32_t, EiKeyResidency> residency;

    std::deque<DeferredSlabs *> deferred;
    std::mutex defer_mu;

    std::map<uint64_t, AsyncBatch *> async_batches;
    std::deque<AsyncBatch *> async_q;
    std::mutex async_mu;
    std::condition_variable async_cv;
    std::thread async_thread;
    bool async_quit = false;
    bool async_started = false;
    cudaStream_t copy_stream = nullptr;
    int copy_device = -1;
    uint64_t next_batch = 1;
};

#if EI_HAVE_CUFILE
static std::mutex g_cf_mu;
static int g_cf_refs = 0;

static bool cufile_load_api(EiSource *s, char *eb, size_t ebn) {
    s->cf_lib = dlopen("libcufile.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!s->cf_lib) {
        const char *de = dlerror();
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: libcufile.so.0: %s",
                     de ? de : "dlopen failed");
        return false;
    }
#define CF_LOAD(field, sym)                                                  \
    s->field = reinterpret_cast<decltype(s->field)>(dlsym(s->cf_lib, sym));  \
    if (!s->field) {                                                         \
        if (eb && ebn) snprintf(eb, ebn, "expert_io: cuFile symbol %s missing", sym); \
        dlclose(s->cf_lib);                                                  \
        s->cf_lib = nullptr;                                                 \
        return false;                                                        \
    }
    CF_LOAD(cf_driver_open, "cuFileDriverOpen");
    CF_LOAD(cf_driver_close, "cuFileDriverClose_v2");
    CF_LOAD(cf_handle_register, "cuFileHandleRegister");
    CF_LOAD(cf_handle_deregister, "cuFileHandleDeregister");
    CF_LOAD(cf_buf_register, "cuFileBufRegister");
    CF_LOAD(cf_buf_deregister, "cuFileBufDeregister");
    CF_LOAD(cf_read, "cuFileRead");
    CF_LOAD(cf_batch_setup, "cuFileBatchIOSetUp");
    CF_LOAD(cf_batch_submit, "cuFileBatchIOSubmit");
    CF_LOAD(cf_batch_get_status, "cuFileBatchIOGetStatus");
    CF_LOAD(cf_batch_cancel, "cuFileBatchIOCancel");
    CF_LOAD(cf_batch_destroy, "cuFileBatchIODestroy");
    CF_LOAD(cf_driver_get_properties, "cuFileDriverGetProperties");
#undef CF_LOAD
    return true;
}

static void cufile_close_source(EiSource *s) {
    if (!s) return;
    if (s->cf_fh && s->cf_handle_deregister) {
        s->cf_handle_deregister(s->cf_fh);
        s->cf_fh = nullptr;
    }
    if (s->cf_fd >= 0 && s->cf_lib) {
        close(s->cf_fd);
        s->cf_fd = -1;
    }
    bool close_driver = false;
    if (s->cf_lib) {
        CUfileError_t (*driver_close)(void) = s->cf_driver_close;
        {
            std::lock_guard<std::mutex> lk(g_cf_mu);
            if (g_cf_refs > 0) g_cf_refs--;
            close_driver = (g_cf_refs == 0);
        }
        if (close_driver && driver_close) driver_close();
        dlclose(s->cf_lib);
        s->cf_lib = nullptr;
    }
    s->cf_driver_open = nullptr;
    s->cf_driver_close = nullptr;
    s->cf_handle_register = nullptr;
    s->cf_handle_deregister = nullptr;
    s->cf_buf_register = nullptr;
    s->cf_buf_deregister = nullptr;
    s->cf_read = nullptr;
    s->cf_batch_setup = nullptr;
    s->cf_batch_submit = nullptr;
    s->cf_batch_get_status = nullptr;
    s->cf_batch_cancel = nullptr;
    s->cf_batch_destroy = nullptr;
    s->cf_driver_get_properties = nullptr;
    s->cf_props_ok = false;
}

static bool cufile_open_source(EiSource *s, int fd, char *eb, size_t ebn) {
    if (!cufile_load_api(s, eb, ebn)) return false;
    {
        std::lock_guard<std::mutex> lk(g_cf_mu);
        CUfileError_t ce = s->cf_driver_open();
        if (ce.err != CU_FILE_SUCCESS &&
            ce.err != CU_FILE_DRIVER_ALREADY_OPEN) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: cuFileDriverOpen: %s",
                         cufileop_status_error(ce.err));
            dlclose(s->cf_lib);
            s->cf_lib = nullptr;
            return false;
        }
        g_cf_refs++;
    }
    char link_path[64];
    char path[4096];
    snprintf(link_path, sizeof(link_path), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link_path, path, sizeof(path) - 1);
    if (n <= 0 || n >= (ssize_t)sizeof(path) - 1) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFile fd path: %s", strerror(errno));
        cufile_close_source(s);
        return false;
    }
    path[n] = '\0';
    s->cf_fd = open(path, O_RDONLY | O_DIRECT);
    if (s->cf_fd < 0) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFile O_DIRECT open %s: %s", path,
                     strerror(errno));
        cufile_close_source(s);
        return false;
    }
    CUfileDescr_t descr{};
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    descr.handle.fd = s->cf_fd;
    CUfileError_t ce = s->cf_handle_register(&s->cf_fh, &descr);
    if (ce.err != CU_FILE_SUCCESS) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFileHandleRegister: %s",
                     cufileop_status_error(ce.err));
        cufile_close_source(s);
        return false;
    }
    if (s->cf_driver_get_properties &&
        s->cf_driver_get_properties(&s->cf_props).err == CU_FILE_SUCCESS)
        s->cf_props_ok = true;
    return true;
}

static bool cufile_register_buffer(EiSource *s, void *dev, size_t bytes,
                                   char *eb, size_t ebn) {
    if (!s->cf_buf_register) return false;
    CUfileError_t ce = s->cf_buf_register(dev, bytes, 0);
    if (ce.err != CU_FILE_SUCCESS) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFileBufRegister %zu B: %s", bytes,
                     cufileop_status_error(ce.err));
        return false;
    }
    return true;
}

static void cufile_deregister_buffer(EiSource *s, void *dev) {
    if (s->cf_buf_deregister && dev) (void)s->cf_buf_deregister(dev);
}

struct CufileBatchCtx {
    struct Cookie {
        Chunk *chunk = nullptr;
        uint64_t len = 0;
        long long off = 0;
    };
    struct Group {
        unsigned total = 0;
        unsigned completed = 0;
        std::vector<CUfileIOParams_t> params;
        std::vector<Cookie> cookies;
    };
    static constexpr unsigned kMaxGroup = 32;
    std::vector<Group> groups;
    CUfileBatchHandle_t handle = nullptr;
    size_t cur = 0;
    bool active = false;

    struct Op {
        Chunk *chunk = nullptr;
        uint64_t len = 0;
        long long off = 0;
        uint64_t slab_off = 0;
    };

    bool submit(EiSource *s, const std::vector<Chunk *> &batch, char *eb,
                size_t ebn) {
        size_t max_op = 32ull << 20;
#if EI_HAVE_CUFILE
        if (s->cf_props_ok && s->cf_props.nvfs.max_direct_io_size > 0) {
            max_op = (size_t)s->cf_props.nvfs.max_direct_io_size * 1024ull;
        }
#endif
        max_op = (max_op / 4096ull) * 4096ull;
        if (max_op < 4096) max_op = 4096;

        std::vector<Op> ops;
        ops.reserve(1024);
        unsigned entries = 0;
        for (Chunk *c : batch) {
            if (!c->cufile_direct) continue;
            entries += (unsigned)c->entries.size();
            c->cf_pending = 0;
            for (size_t k = 0; k < c->entries.size(); k++) {
                const EiEntry &e = c->entries[k];
                uint64_t left = (uint64_t)e.length;
                long long off = c->file_off[k];
                uint64_t slab_off = (uint64_t)e.offset_in_slab;
                while (left > 0) {
                    bool merged = false;
                    if (!ops.empty()) {
                        Op &last = ops.back();
                        if (last.chunk == c && last.len < max_op &&
                            last.off + (long long)last.len == off &&
                            last.slab_off + last.len == slab_off) {
                            const uint64_t room = max_op - last.len;
                            const uint64_t take = std::min(left, room);
                            last.len += take;
                            left -= take;
                            off += (long long)take;
                            slab_off += take;
                            merged = true;
                        }
                    }
                    if (merged) continue;
                    const uint64_t take = std::min(left, max_op);
                    ops.push_back(Op{c, take, off, slab_off});
                    c->cf_pending++;
                    left -= take;
                    off += (long long)take;
                    slab_off += take;
                }
            }
        }
        if (ops.empty()) return true;
        const unsigned total = (unsigned)ops.size();
        const unsigned ngroups = (total + kMaxGroup - 1) / kMaxGroup;
        groups.resize(ngroups);
        for (unsigned gi = 0; gi < ngroups; gi++) {
            const unsigned count = std::min(kMaxGroup, total - gi * kMaxGroup);
            groups[gi].total = count;
            groups[gi].params.resize(count);
            groups[gi].cookies.resize(count);
        }
        for (unsigned idx = 0; idx < total; idx++) {
            const Op &op = ops[idx];
            const unsigned gi = idx / kMaxGroup;
            const unsigned li = idx % kMaxGroup;
            Group &g = groups[gi];
            Cookie &ck = g.cookies[li];
            ck = Cookie{op.chunk, op.len, op.off};
            CUfileIOParams_t &p = g.params[li];
            p = CUfileIOParams_t{};
            p.mode = CUFILE_BATCH;
            p.u.batch.devPtr_base = op.chunk->slab->dev;
            p.u.batch.file_offset = (off_t)op.off;
            p.u.batch.devPtr_offset = (off_t)op.slab_off;
            p.u.batch.size = (size_t)op.len;
            p.fh = s->cf_fh;
            p.opcode = CUFILE_READ;
            p.cookie = &ck;
        }
        std::string err;
        if (!start_group(s, &err)) {
            if (eb && ebn) snprintf(eb, ebn, "%s", err.c_str());
            groups.clear();
            return false;
        }
        return true;
    }

    bool start_group(EiSource *s, std::string *err) {
        if (cur >= groups.size() || active) return false;
        Group &g = groups[cur];
        CUfileError_t ce = s->cf_batch_setup(&handle, g.total);
        if (ce.err != CU_FILE_SUCCESS) {
            if (err)
                *err = "expert_io: " + s->label + ": cuFileBatchIOSetUp: " +
                       cufileop_status_error(ce.err);
            handle = nullptr;
            return false;
        }
        ce = s->cf_batch_submit(handle, g.total, g.params.data(), 0);
        if (ce.err != CU_FILE_SUCCESS) {
            if (err)
                *err = "expert_io: " + s->label + ": cuFileBatchIOSubmit: " +
                       cufileop_status_error(ce.err);
            s->cf_batch_destroy(handle);
            handle = nullptr;
            return false;
        }
        active = true;
        return true;
    }

    bool poll_active(EiSource *s, std::string *err) {
        if (!active) return true;
        Group &g = groups[cur];
        if (g.completed >= g.total) {
            s->cf_batch_destroy(handle);
            handle = nullptr;
            active = false;
            cur++;
            return true;
        }
        unsigned cap = std::min<unsigned>(64, g.total - g.completed);
        unsigned nr = cap;
        CUfileIOEvents_t events[64];
        CUfileError_t ce =
            s->cf_batch_get_status(handle, cap, &nr, events, nullptr);
        if (ce.err != CU_FILE_SUCCESS) {
            if (err)
                *err = "expert_io: " + s->label + ": cuFileBatchIOGetStatus: " +
                       cufileop_status_error(ce.err);
            return false;
        }
        if (nr == 0) {
            if (err)
                *err = "expert_io: " + s->label +
                       ": cuFileBatchIOGetStatus returned no events";
            return false;
        }
        for (unsigned i = 0; i < nr; i++) {
            Cookie *ck = static_cast<Cookie *>(events[i].cookie);
            if (!ck || !ck->chunk) {
                if (err)
                    *err = "expert_io: " + s->label +
                           ": cuFile batch event missing cookie";
                return false;
            }
            Chunk *c = ck->chunk;
            const bool ok = events[i].status == CUFILE_COMPLETE &&
                            events[i].ret == (size_t)ck->len;
            if (!ok && !c->failed) {
                c->failed = true;
                c->err_code = EI_ERR_IO;
                if (events[i].status != CUFILE_COMPLETE)
                    c->err = "expert_io: " + s->label +
                             ": cuFile batch status " +
                             std::to_string((int)events[i].status) +
                             " offset " + std::to_string(ck->off);
                else
                    c->err = "expert_io: " + s->label +
                             ": cuFile batch short read at offset " +
                             std::to_string(ck->off) + ": " +
                             std::to_string(events[i].ret) + "/" +
                             std::to_string(ck->len);
                if (err) *err = c->err;
            }
            if (c->cf_pending > 0) c->cf_pending--;
        }
        g.completed += nr;
        if (g.completed >= g.total) {
            s->cf_batch_destroy(handle);
            handle = nullptr;
            active = false;
            cur++;
        }
        return true;
    }

    bool wait_chunk(EiSource *s, Chunk *c, std::string &err) {
        while (c->cf_pending > 0 && !c->failed) {
            if (!active) {
                if (cur >= groups.size()) {
                    err = "expert_io: " + s->label +
                          ": cuFile batch exhausted with pending entries";
                    return false;
                }
                if (!start_group(s, &err)) return false;
            }
            if (!poll_active(s, &err)) return false;
        }
        if (c->failed) {
            err = c->err;
            return false;
        }
        return true;
    }

    void finish(EiSource *s) {
        while (active) {
            std::string err;
            if (!poll_active(s, &err)) {
                if (s->cf_batch_cancel) (void)s->cf_batch_cancel(handle);
                if (handle) s->cf_batch_destroy(handle);
                handle = nullptr;
                active = false;
                break;
            }
        }
        groups.clear();
        cur = 0;
    }
};
#else
static void cufile_close_source(EiSource *) {}
static bool cufile_open_source(EiSource *, int, char *eb, size_t ebn) {
    if (eb && ebn)
        snprintf(eb, ebn, "expert_io: cuFile backend unavailable (no cufile.h)");
    return false;
}
static bool cufile_register_buffer(EiSource *, void *, size_t, char *, size_t) {
    return false;
}
static void cufile_deregister_buffer(EiSource *, void *) {}
struct CufileBatchCtx {
    bool submit(EiSource *, const std::vector<Chunk *> &, char *, size_t) {
        return false;
    }
    bool wait_chunk(EiSource *, Chunk *, std::string &) { return false; }
    void finish(EiSource *) {}
};
#endif

static std::string ename(EiSource *s, uint32_t key_id) {
    auto it = s->key_index.find(key_id);
    if (it == s->key_index.end()) return "key#" + std::to_string(key_id);
    const char *n = s->keys[it->second].name;
    return n ? std::string(n) : ("key#" + std::to_string(key_id));
}

/* The pool owning this key set, or nullptr unless every key is a member of
 * one and the same attached pool (partial/foreign key sets fault normally
 * and admit nothing). */
static EiPool *pool_for(EiSource *s, const uint32_t *key_ids, int n_keys) {
    if (n_keys <= 0) return nullptr;
    auto it = s->pool_index.find(key_ids[0]);
    if (it == s->pool_index.end()) return nullptr;
    for (int i = 1; i < n_keys; i++) {
        auto j = s->pool_index.find(key_ids[i]);
        if (j == s->pool_index.end() || j->second != it->second) return nullptr;
    }
    return &s->pool_list[it->second];
}

static EiPool *pool_by_handle(EiSource *s, int64_t handle) {
    if (handle <= 0 || (uint64_t)handle > s->pool_list.size()) return nullptr;
    return &s->pool_list[(size_t)handle - 1];
}

static void free_pool_arenas(EiPool &pl) {
    if (pl.gpu) {
        cudaFree(pl.gpu);
        pl.gpu = nullptr;
    }
    if (pl.cpu) {
        cudaFreeHost(pl.cpu);
        pl.cpu = nullptr;
    }
}

/* Index of key_id within its pool's field order (-1 when absent); field_off
 * is indexed by it. */
static int pool_field(const EiPool &pl, uint32_t key_id) {
    for (size_t i = 0; i < pl.key_ids.size(); i++)
        if (pl.key_ids[i] == key_id) return (int)i;
    return -1;
}

/* Mark a (key,row) resident pointing at buf (dev for tier 1, pinned host
 * for tier 2). The caller guarantees buf holds the row's bytes. */
static void mark_resident(EiSource *s, uint32_t key_id, uint64_t row,
                          int tier, void *buf, uint64_t len) {
    ResidentSlot slot;
    slot.tier = tier;
    slot.host_buf = tier == 2 ? buf : nullptr;
    slot.dev_buf = tier == 1 ? buf : nullptr;
    slot.len = len;
    s->residency[key_id].slots[row] = slot;
}

/* Complete one read outcome on its chunk (shared by both backends).
 * `ok` false with a prepared error string. Only the last completion takes
 * the lock and wakes the consumer. */
static void job_done(EiSource *s, JobCtx *j, bool ok, const std::string &err) {
    Chunk *c = j->chunk;
    if (!ok) {
        std::lock_guard<std::mutex> lk(s->mu);
        if (!c->failed) {
            c->failed = true;
            c->err_code = EI_ERR_IO;
            c->err = err;
        }
        int prev = c->pending.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1) c->reads_done = true;
        s->cv.notify_all();
        return;
    }
    int prev = c->pending.fetch_sub(1, std::memory_order_acq_rel);
    if (prev == 1) {
        std::lock_guard<std::mutex> lk(s->mu);
        c->reads_done = true;
        s->cv.notify_all();
    }
}

/* ---- slab pool ---- */
static void reap_deferred_slabs(EiSource *s) {
    std::lock_guard<std::mutex> lk(s->defer_mu);
    for (auto it = s->deferred.begin(); it != s->deferred.end();) {
        DeferredSlabs *g = *it;
        cudaError_t q = cudaEventQuery(g->ev);
        if (q == cudaSuccess) {
            for (Slab *sl : g->gpu) s->gpu_free.push_back(sl);
            for (Slab *sl : g->cpu) s->cpu_free.push_back(sl);
            for (cudaEvent_t ev : g->chunk_ev)
                if (ev) s->ev_free.push_back(ev);
            cudaEventDestroy(g->ev);
            delete g;
            it = s->deferred.erase(it);
        } else {
            if (q != cudaErrorNotReady) (void)cudaGetLastError();
            ++it;
        }
    }
}

static Slab *slab_take(EiSource *s, bool is_gpu) {
    reap_deferred_slabs(s);
    std::vector<Slab *> &fl = is_gpu ? s->gpu_free : s->cpu_free;
    if (!fl.empty()) {
        Slab *sl = fl.back();
        fl.pop_back();
        return sl;
    }
    Slab *sl = new Slab();
    size_t sz = (size_t)s->slab_bytes;
    if (is_gpu && s->backend == EI_BACKEND_CUFILE) {
        if (cudaMalloc(&sl->dev, sz) != cudaSuccess) {
            delete sl;
            return nullptr;
        }
        if (((uintptr_t)sl->dev & 4095) || (sz & 4095)) {
            fprintf(stderr, "expert_io: %s: cuFile slab alignment: dev=%p "
                    "size=%zu\n", s->label.c_str(), sl->dev, sz);
            cudaFree(sl->dev);
            delete sl;
            return nullptr;
        }
        char eb[256];
        if (!cufile_register_buffer(s, sl->dev, sz, eb, sizeof(eb))) {
            fprintf(stderr, "expert_io: %s: %s\n", s->label.c_str(), eb);
            cudaFree(sl->dev);
            delete sl;
            return nullptr;
        }
        sl->cufile_reg = true;
    } else if (is_gpu) {
        if (cudaHostAlloc(&sl->host, sz, cudaHostAllocDefault) != cudaSuccess) {
            delete sl;
            return nullptr;
        }
        sl->pinned = true;
        if (cudaMalloc(&sl->dev, sz) != cudaSuccess) {
            cudaFreeHost(sl->host);
            delete sl;
            return nullptr;
        }
    } else {
        sl->host = aligned_alloc(4096, (sz + 4095) / 4096 * 4096);
        if (!sl->host) {
            delete sl;
            return nullptr;
        }
    }
    return sl;
}

static void slab_give(EiSource *s, Slab *slab, bool is_gpu) {
    std::vector<Slab *> &fl = is_gpu ? s->gpu_free : s->cpu_free;
    fl.push_back(slab);
}

/* ---- reads ---- */
static bool read_job(EiSource *s, JobCtx *j, std::string &err) {
    if (j->src_mem) {  /* cpu-pool resident row: from the pinned arena */
        memcpy(j->dst, j->src_mem, (size_t)j->len);
        return true;
    }
    char *p = static_cast<char *>(j->dst);
    uint64_t got = 0;
    while (got < j->len) {
        struct iovec iov{p + got, (size_t)(j->len - got)};
        ssize_t n = preadv(s->fd, &iov, 1, j->off + (long long)got);
        if (n == 0) {
            err = "expert_io: " + s->label + ": EOF after " +
                  std::to_string(got) + "/" + std::to_string(j->len) +
                  " bytes at offset " + std::to_string(j->off);
            return false;
        }
        if (n < 0) {
            err = "expert_io: " + s->label + ": pread at offset " +
                  std::to_string(j->off) + ": " + strerror(errno);
            return false;
        }
        got += (uint64_t)n;
    }
    return true;
}

static void pool_worker(EiSource *s) {
    for (;;) {
        JobCtx *job = nullptr;
        {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv.wait(lk, [&] { return s->quit || !s->jobq.empty(); });
            if (s->quit) return;
            job = s->jobq.front();
            s->jobq.pop_front();
        }
        std::string err;
        bool ok = read_job(s, job, err);
        job_done(s, job, ok, err);
    }
}

/* Issue a chunk's H2D DMA (consumer thread; after its reads completed). */
static bool chunk_dma(EiSource *s, Chunk *c, cudaStream_t stream, char *eb,
               size_t ebn) {
    if (!c->is_gpu) {
        c->ev_done = true;
        return true;
    }
    if (c->cufile_direct) {
        /* cuFile populated the device slab directly. */
    } else if (c->mode == kChunkCpuDirect) {
        for (size_t k = 0; k < c->entries.size(); k++) {
            const EiEntry &e = c->entries[k];
            cudaError_t ce = cudaMemcpyAsync(
                (char *)c->slab->dev + e.offset_in_slab, c->cpu_src[k],
                (size_t)e.length, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: cpu-direct H2D: %s",
                             s->label.c_str(), cudaGetErrorString(ce));
                return false;
            }
        }
    } else if (c->mode == kChunkAdmitGpu) {
        for (size_t k = 0; k < c->entries.size(); k++) {
            const EiEntry &e = c->entries[k];
            cudaError_t ce = cudaMemcpyAsync(
                (void *)(uintptr_t)c->entry_addrs[k],
                (char *)c->slab->host + e.offset_in_slab,
                (size_t)e.length, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: admit-direct H2D: %s",
                             s->label.c_str(), cudaGetErrorString(ce));
                return false;
            }
        }
    } else {
        uint64_t used = 0;
        for (auto &e : c->entries)
            used = std::max(used, e.offset_in_slab + e.length);
        if (used == 0) {
            c->ev_done = true;
            return true;
        }
        cudaError_t e1 = cudaMemcpyAsync(c->slab->dev, c->slab->host, used,
                                         cudaMemcpyHostToDevice, stream);
        if (e1 != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: cudaMemcpyAsync: %s",
                         s->label.c_str(), cudaGetErrorString(e1));
            return false;
        }
    }
    if (!c->ev) {
        {
            std::lock_guard<std::mutex> lk(s->mu);
            if (!s->ev_free.empty()) {
                c->ev = s->ev_free.back();
                s->ev_free.pop_back();
            }
        }
        if (!c->ev) {
            if (cudaEventCreateWithFlags(&c->ev, cudaEventDisableTiming) !=
                cudaSuccess) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: cudaEventCreate failed",
                             s->label.c_str());
                return false;
            }
        }
    }
    c->stream = stream;
    c->dma_seq = s->next_dma_seq++;
    cudaError_t e2 = cudaEventRecord(c->ev, stream);
    if (e2 != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: cudaEventRecord: %s",
                     s->label.c_str(), cudaGetErrorString(e2));
        return false;
    }
    return true;
}

/* ---- batch core ---- */
static int fault_expanded(EiSource *s, const uint32_t *key_ids, int n_keys,
                   const uint64_t *rows, int n_rows, bool is_gpu,
                   cudaStream_t stream, uint64_t *out_handles,
                   int max_handles, int *n_out, char *eb, size_t ebn,
                   void *table_dev = nullptr, void *rowmap_dev = nullptr,
                   int64_t n_experts = 0, int *n_active_out = nullptr,
                   const uint64_t *field_off = nullptr,
                   const uint64_t *field_len = nullptr, int n_fields = 0,
                   bool complete_rows_allowed = false,
                   AsyncBatch *async_sink = nullptr) {
    *n_out = 0;
    if (n_keys <= 0 || n_rows == 0) return EI_OK;
    if (s->backend == EI_BACKEND_CUFILE && !is_gpu) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: cufile backend requires a GPU target",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    EiPhaseTimer dbg_total(s->stats.fault_total);
    double dbg_t = ei_now_s();
    for (int i = 0; i < n_keys; i++) {
        if (!s->key_index.count(key_ids[i])) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown key_id %u",
                         s->label.c_str(), key_ids[i]);
            return EI_ERR_INVALID;
        }
    }
    for (int i = 0; i < n_keys; i++) {
        const EiKeySpec &ks = s->keys[s->key_index[key_ids[i]]];
        if (ks.row_bytes > s->slab_bytes) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: key %s row_bytes %llu exceeds "
                         "slab_bytes %llu",
                         s->label.c_str(), ename(s, key_ids[i]).c_str(),
                         (unsigned long long)ks.row_bytes,
                         (unsigned long long)s->slab_bytes);
            return EI_ERR_INVALID;
        }
        for (int r = 0; r < n_rows; r++) {
            if (rows[r] >= ks.n_rows) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: row %llu out of range [0,%llu) "
                             "for key %s",
                             s->label.c_str(), (unsigned long long)rows[r],
                             (unsigned long long)ks.n_rows,
                             ename(s, key_ids[i]).c_str());
                return EI_ERR_INVALID;
            }
        }
    }

    s->stats.validate += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();

    /* ---- residency split: the single lookup, once per (key,row) at the
     * fault. gpu-tier rows ship as descriptor-only entries (no slab, no
     * read); cpu-tier rows become slab jobs fed by memcpy from the pinned
     * arena (no fd read); everything else reads the fd. GPU-target faults
     * only. ---- */
    std::vector<std::vector<std::pair<uint64_t, void *>>> misses(n_keys);
    std::vector<EiEntry> res_entries;
    std::vector<uint64_t> res_addrs;
    for (int i = 0; i < n_keys; i++) {
        const uint32_t kid = key_ids[i];
        const EiKeySpec &ks = s->keys[s->key_index[kid]];
        EiKeyResidency *kr = nullptr;
        if (is_gpu) {
            auto rit = s->residency.find(kid);
            if (rit != s->residency.end()) kr = &rit->second;
        }
        for (int r = 0; r < n_rows; r++) {
            const uint64_t row = rows[r];
            ResidentSlot *slot = nullptr;
            if (kr) {
                auto sit = kr->slots.find(row);
                if (sit != kr->slots.end()) slot = &sit->second;
            }
            if (slot && slot->len == ks.row_bytes && slot->tier == 1 &&
                slot->dev_buf) {
                res_entries.push_back(EiEntry{kid, row, 0, ks.row_bytes});
                res_addrs.push_back((uint64_t)(uintptr_t)slot->dev_buf);
                continue;
            }
            if (slot && slot->len == ks.row_bytes && slot->tier == 2 &&
                slot->host_buf) {
                misses[i].push_back({row, slot->host_buf});
                continue;
            }
            if (slot && !slot->warned) {
                /* registered but unservable: this row reads the fd again
                 * every fault -- print once per slot so it is never silent */
                slot->warned = true;
                fprintf(stderr,
                        "expert_io: %s: residency %s row %llu tier %d "
                        "demoted to fd read (buffers null, len %llu != "
                        "row_bytes %llu)\n",
                        s->label.c_str(), ename(s, kid).c_str(),
                        (unsigned long long)row, slot->tier,
                        (unsigned long long)slot->len,
                        (unsigned long long)ks.row_bytes);
            }
            misses[i].push_back({row, nullptr});
        }
    }

    s->stats.res_split += ei_now_s() - dbg_t;
    s->stats.res_entries += res_entries.size();
    dbg_t = ei_now_s();

    /* ---- plan entries by destination class. Resident tier-1 rows are
     * descriptor-only; tier-2 hits copy pinned arena rows directly to VRAM;
     * tier-1 admissions copy directly from the host read buffer into the
     * preassigned pool slot; tier-2 admissions read through the slab and
     * copy into the pinned arena; transient rows use the slab as before. ---- */
    EiPool *pool = is_gpu ? pool_for(s, key_ids, n_keys) : nullptr;
    if (s->backend == EI_BACKEND_CUFILE && pool) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: cufile backend cannot use attached pools",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    struct PlanEntry {
        uint32_t key_id;
        uint64_t row;
        uint64_t len;
        void *src_mem = nullptr;
        void *admit_dst = nullptr;
        uint64_t dst_addr = 0;
        uint64_t file_off = 0;
    };
    std::vector<PlanEntry> normal_plans, cpu_plans, admit_gpu_plans;
    std::map<uint64_t, std::pair<int, uint64_t>> row_admit;  /* row -> (tier, slot) */
    const uint64_t gpu_used0 = pool ? pool->gpu_used : 0;
    const uint64_t cpu_used0 = pool ? pool->cpu_used : 0;
    const size_t gpu_rows0 = pool ? pool->gpu_rows.size() : 0;
    const size_t cpu_rows0 = pool ? pool->cpu_rows.size() : 0;
    auto rollback_admissions = [&]() {
        if (!pool) return;
        for (int i = 0; i < n_keys; i++) {
            auto kit = s->residency.find(key_ids[i]);
            if (kit == s->residency.end()) continue;
            for (const auto &ra : row_admit) {
                if (ra.second.first > 0) kit->second.slots.erase(ra.first);
            }
        }
        pool->gpu_used = gpu_used0;
        pool->cpu_used = cpu_used0;
        pool->gpu_rows.resize(gpu_rows0);
        pool->cpu_rows.resize(cpu_rows0);
    };
    for (int i = 0; i < n_keys; i++) {
        const EiKeySpec &ks = s->keys[s->key_index[key_ids[i]]];
        const uint32_t kid = key_ids[i];
        for (auto &mr : misses[i]) {
            const uint64_t row = mr.first;
            PlanEntry pe{kid, row, ks.row_bytes, nullptr, nullptr, 0,
                         ks.base_off + row * ks.row_bytes};
            if (mr.second) {
                pe.src_mem = mr.second;
                cpu_plans.push_back(pe);
                continue;
            }
            if (pool) {
                auto ra = row_admit.find(row);
                if (ra == row_admit.end()) {
                    int tier = 0;
                    uint64_t idx = 0;
                    if (pool->gpu_used < pool->gpu_budget) {
                        tier = 1;
                        idx = pool->gpu_used++;
                        pool->gpu_rows.push_back(row);
                    } else if (pool->cpu_used < pool->cpu_budget) {
                        tier = 2;
                        idx = pool->cpu_used++;
                        pool->cpu_rows.push_back(row);
                    }
                    ra = row_admit.emplace(row,
                                           std::make_pair(tier, idx)).first;
                }
                int tier = ra->second.first;
                uint64_t slot = ra->second.second;
                if (tier) {
                    int fpos = pool_field(*pool, kid);
                    if (fpos < 0) {
                        rollback_admissions();
                        if (eb && ebn)
                            snprintf(eb, ebn,
                                     "expert_io: %s: admit key %u not a pool "
                                     "member",
                                     s->label.c_str(), kid);
                        return EI_ERR_INVALID;
                    }
                    char *dst = (char *)(tier == 1 ? pool->gpu : pool->cpu) +
                                slot * pool->slot_bytes +
                                pool->field_off[fpos];
                    if (tier == 1) {
                        pe.dst_addr = (uint64_t)(uintptr_t)dst;
                        admit_gpu_plans.push_back(pe);
                    } else {
                        pe.admit_dst = dst;
                        normal_plans.push_back(pe);
                    }
                    continue;
                }
            }
            normal_plans.push_back(pe);
        }
    }
    struct ChunkPlan {
        int mode = kChunkNormal;
        int stage0 = 0;
        int n_stages = 0;
        std::vector<EiEntry> entries;
        std::vector<long long> file_off;
        std::vector<void *> cpu_src;
        std::vector<uint64_t> entry_addrs;
        std::vector<void *> admit_dst;
    };
    std::vector<ChunkPlan> chunk_plans;
    uint64_t plan_cpu_bytes = 0, plan_admit_bytes = 0;
    auto pack_plans = [&](const std::vector<PlanEntry> &plans, int mode) {
        size_t idx = 0;
        while (idx < plans.size()) {
            ChunkPlan cp;
            cp.mode = mode;
            uint64_t off = 0;
            while (idx < plans.size() &&
                   (off == 0 || off + plans[idx].len <= s->slab_bytes)) {
                const PlanEntry &p = plans[idx];
                cp.entries.push_back(EiEntry{p.key_id, p.row, off, p.len});
                if (mode != kChunkCpuDirect)
                    cp.file_off.push_back((long long)p.file_off);
                if (mode == kChunkCpuDirect) {
                    cp.cpu_src.push_back(p.src_mem);
                    plan_cpu_bytes += p.len;
                }
                if (mode == kChunkAdmitGpu) {
                    cp.entry_addrs.push_back(p.dst_addr);
                    plan_admit_bytes += p.len;
                }
                if (mode == kChunkNormal) cp.admit_dst.push_back(p.admit_dst);
                off += p.len;
                idx++;
            }
            chunk_plans.push_back(std::move(cp));
        }
    };
    bool complete_rows = complete_rows_allowed && is_gpu && table_dev &&
                         pool == nullptr && res_entries.empty() && n_rows > 0 &&
                         (size_t)n_keys * (size_t)n_rows ==
                             normal_plans.size();
    if (complete_rows) {
        for (int i = 0; i < n_keys && complete_rows; i++)
            for (int r = 0; r < n_rows; r++)
                if (normal_plans[(size_t)i * (size_t)n_rows + (size_t)r]
                        .src_mem != nullptr ||
                    normal_plans[(size_t)i * (size_t)n_rows + (size_t)r]
                        .admit_dst != nullptr) {
                    complete_rows = false;
                    break;
                }
    }
    if (complete_rows_allowed && !complete_rows) {
        rollback_admissions();
        *n_out = 0;
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: streaming requires no attached pools, "
                     "no resident rows, complete-row normal plans, and table "
                     "output",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    bool pack_error = false;
    if (complete_rows) {
        std::vector<uint64_t> row_bytes((size_t)n_rows, 0);
        for (int i = 0; i < n_keys; i++)
            for (int r = 0; r < n_rows; r++)
                row_bytes[(size_t)r] +=
                    normal_plans[(size_t)i * (size_t)n_rows + (size_t)r].len;
        size_t r = 0;
        while (r < (size_t)n_rows) {
            ChunkPlan cp;
            cp.mode = kChunkNormal;
            const size_t s0 = r;
            uint64_t off = 0;
            while (r < (size_t)n_rows) {
                const uint64_t rb = row_bytes[r];
                if (rb > s->slab_bytes) {
                    pack_error = true;
                    break;
                }
                if (off != 0 && off + rb > s->slab_bytes) break;
                off += rb;
                r++;
            }
            if (pack_error) break;
            cp.stage0 = (int)s0;
            cp.n_stages = (int)(r - s0);
            uint64_t coff = 0;
            for (int i = 0; i < n_keys; i++) {
                for (size_t rr = s0; rr < r; rr++) {
                    const PlanEntry &p = normal_plans[
                        (size_t)i * (size_t)n_rows + rr];
                    cp.entries.push_back(
                        EiEntry{p.key_id, p.row, coff, p.len});
                    cp.file_off.push_back((long long)p.file_off);
                    cp.admit_dst.push_back(p.admit_dst);
                    coff += p.len;
                }
            }
            chunk_plans.push_back(std::move(cp));
        }
        if (pack_error) {
            rollback_admissions();
            *n_out = 0;
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: row fields exceed slab_bytes %llu "
                         "for complete-row packing",
                         s->label.c_str(),
                         (unsigned long long)s->slab_bytes);
            return EI_ERR_INVALID;
        }
    } else {
        pack_plans(normal_plans, kChunkNormal);
        pack_plans(cpu_plans, kChunkCpuDirect);
        pack_plans(admit_gpu_plans, kChunkAdmitGpu);
    }
    int res_handles = res_entries.empty() ? 0 : 1;
    if ((int)chunk_plans.size() + res_handles > max_handles) {
        rollback_admissions();
        *n_out = (int)chunk_plans.size() + res_handles;
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: batch needs %zu slabs > max_handles %d",
                     s->label.c_str(), chunk_plans.size() + res_handles,
                     max_handles);
        return EI_ERR_FULL;
    }

    s->stats.plan += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();

    /* ---- bind slabs + chunks + jobs ---- */
    std::vector<Chunk *> batch;
    std::vector<JobCtx> jobs;
    int rc = EI_OK;
    std::string first_err;
    uint64_t dbg_fd_bytes = 0, dbg_entries = 0;
    for (size_t ci = 0; ci < chunk_plans.size(); ci++) {
        ChunkPlan &cp = chunk_plans[ci];
        Slab *sl = slab_take(s, is_gpu);
        if (!sl) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: slab allocation failed (%s)",
                         s->label.c_str(), is_gpu ? "pinned+device" : "aligned");
            rc = EI_ERR_CUDA;
            break;
        }
        Chunk *c = new Chunk();
        c->slab = sl;
        c->is_gpu = is_gpu;
        c->mode = cp.mode;
        c->stage0 = cp.stage0;
        c->n_stages = cp.n_stages;
        c->ev_done = !is_gpu;
        c->entries = std::move(cp.entries);
        c->file_off = std::move(cp.file_off);
        c->cpu_src = std::move(cp.cpu_src);
        c->entry_addrs = std::move(cp.entry_addrs);
        c->admit_dst = std::move(cp.admit_dst);
        dbg_entries += c->entries.size();
        size_t base = jobs.size();
        c->job0 = base;
        if (c->mode != kChunkCpuDirect) {
            if (c->file_off.size() != c->entries.size()) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: file offset plan mismatch",
                             s->label.c_str());
                rc = EI_ERR_INVALID;
                break;
            }
            if (s->backend == EI_BACKEND_CUFILE && is_gpu) {
                for (const auto &e : c->entries) dbg_fd_bytes += e.length;
                c->cufile_direct = true;
                c->njobs = 0;
                c->pending.store(0);
                c->reads_done = true;
            } else {
                for (size_t k = 0; k < c->entries.size(); k++) {
                    auto &e = c->entries[k];
                    void *dst = (char *)sl->host + e.offset_in_slab;
                    const long long off = c->file_off[k];
                    dbg_fd_bytes += e.length;
                    if (jobs.size() > base) {
                        JobCtx &prev = jobs.back();
                        if (prev.chunk == c &&
                            (char *)prev.dst + prev.len == (char *)dst &&
                            prev.off + (long long)prev.len == off) {
                            prev.len += e.length;
                            continue;
                        }
                    }
                    jobs.push_back(JobCtx{c, dst, e.length, off, nullptr});
                }
                c->njobs = jobs.size() - base;
                c->pending.store((int)(jobs.size() - base));
                c->reads_done = c->pending.load() == 0;
            }
        } else {
            c->njobs = 0;
            c->pending.store(0);
            c->reads_done = true;
        }
        batch.push_back(c);
    }

    s->stats.bind += ei_now_s() - dbg_t;

    auto unwind = [&](bool leak_buffers) {
        for (Chunk *c : batch) {
            if (!leak_buffers) slab_give(s, c->slab, c->is_gpu);
            if (c->ev) cudaEventDestroy(c->ev);
            delete c;
        }
    };
    if (rc != EI_OK) {
        unwind(false);
        rollback_admissions();
        *n_out = 0;
        return rc;
    }

    auto emit_table = [&]() -> int {
        if (!table_dev) return EI_OK;
        EiPhaseTimer tbl_timer(s->stats.table);

        if (!is_gpu || n_keys <= 0 || n_experts <= 0 || !rowmap_dev ||
            (n_fields > 0 &&
             (n_keys != 1 || !field_off || !field_len))) {
            snprintf(eb, ebn,
                     "expert_io: %s: csr tables need gpu target, keys, "
                     "rowmap_dev, n_experts > 0",
                     s->label.c_str());
            return EI_ERR_INVALID;
        }
        const int out_fields = n_fields > 0 ? n_fields : n_keys;
        size_t tbytes = (size_t)n_rows * out_fields * 2 * sizeof(int64_t);
        size_t need = tbytes + (size_t)n_experts * sizeof(int32_t);
        EiSource::TableSlot &slot = s->tab_slots[s->tab_next % kTableSlots];
        s->tab_next++;
        if (slot.ev && slot.in_use) {
            double dbg_tw = ei_now_s();
            cudaError_t ce = cudaEventSynchronize(slot.ev);
            s->stats.tab_wait += ei_now_s() - dbg_tw;
            if (ce != cudaSuccess) {
                snprintf(eb, ebn,
                         "expert_io: %s: table slot wait: %s",
                         s->label.c_str(), cudaGetErrorString(ce));
                return EI_ERR_CUDA;
            }
            slot.in_use = false;
        }
        if (slot.cap < need) {
            if (slot.host) cudaFreeHost(slot.host);
            slot.host = nullptr;
            slot.cap = 0;
            if (cudaHostAlloc(&slot.host, need,
                              cudaHostAllocDefault) != cudaSuccess) {
                snprintf(eb, ebn,
                         "expert_io: %s: table scratch alloc failed",
                         s->label.c_str());
                return EI_ERR_CUDA;
            }
            slot.cap = need;
        }
        if (!slot.ev) {
            if (cudaEventCreateWithFlags(&slot.ev, cudaEventDisableTiming) !=
                cudaSuccess) {
                snprintf(eb, ebn,
                         "expert_io: %s: table slot event failed",
                         s->label.c_str());
                return EI_ERR_CUDA;
            }
        }
        int64_t *tt = static_cast<int64_t *>(slot.host);
        int32_t *rm = reinterpret_cast<int32_t *>(
            static_cast<char *>(slot.host) + tbytes);
        memset(tt, 0, tbytes);
        for (int64_t i = 0; i < n_experts; i++) rm[i] = -1;
        std::vector<int32_t> dense((size_t)n_experts, -1);
        for (int i = 0; i < n_rows; i++) {
            const uint64_t r = rows[i];
            if ((r >= (uint64_t)n_experts) ||
                (i && rows[i - 1] >= r)) {
                snprintf(eb, ebn,
                         "expert_io: %s: csr tables rows must ascend "
                         "uniquely within [0,%lld)",
                         s->label.c_str(), (long long)n_experts);
                return EI_ERR_INVALID;
            }
            dense[(size_t)r] = i;
            rm[r] = i;
        }
        std::vector<uint64_t> field_row_bytes((size_t)n_keys);
        for (int f = 0; f < n_keys; f++)
            field_row_bytes[(size_t)f] =
                s->keys[s->key_index[key_ids[f]]].row_bytes;
        auto field_pos = [&](uint32_t kid) {
            for (int i = 0; i < n_keys; i++)
                if (key_ids[i] == kid) return i;
            return -1;
        };
        std::vector<std::pair<uint64_t, uint64_t>> blob_rows;
        if (n_fields > 0)
            blob_rows.assign((size_t)n_rows, {0, 0});
        auto place = [&](uint64_t row, uint32_t kid, uint64_t addr,
                         uint64_t len) -> bool {
            if (row >= (uint64_t)n_experts) {
                snprintf(eb, ebn,
                         "expert_io: %s: csr tables row %llu out of range "
                         "[0,%lld)",
                         s->label.c_str(), (unsigned long long)row,
                         (long long)n_experts);
                return false;
            }
            const int32_t idx = dense[(size_t)row];
            if (idx < 0) {
                snprintf(eb, ebn,
                         "expert_io: %s: csr tables row %llu not active",
                         s->label.c_str(), (unsigned long long)row);
                return false;
            }
            if (n_fields > 0) {
                blob_rows[(size_t)idx] = {addr, len};
                return true;
            }
            const int f = field_pos(kid);
            if (f < 0) {
                snprintf(eb, ebn,
                         "expert_io: %s: csr tables key_id %u not in key list",
                         s->label.c_str(), kid);
                return false;
            }
            const size_t ti = ((size_t)idx * out_fields + (size_t)f) * 2;
            tt[ti] = (int64_t)addr;
            tt[ti + 1] = (int64_t)len;
            return true;
        };
        for (Chunk *c : batch) {
            for (size_t k = 0; k < c->entries.size(); k++) {
                auto &e = c->entries[k];
                const uint64_t addr = !c->entry_addrs.empty()
                                          ? c->entry_addrs[k]
                                          : (uint64_t)(uintptr_t)c->slab->dev +
                                                e.offset_in_slab;
                if (!place(e.row, e.key_id, addr, e.length)) {
                        return EI_ERR_INVALID;
                }
            }
        }
        for (size_t i = 0; i < res_entries.size(); i++) {
            auto &e = res_entries[i];
            if (!place(e.row, e.key_id, res_addrs[i], e.length)) {
                return EI_ERR_INVALID;
            }
        }
        for (int i = 0; i < n_rows; i++) {
            const uint64_t r = rows[i];
            if (n_fields > 0) {
                const auto &blob = blob_rows[(size_t)i];
                if (!blob.first || blob.second == 0) {
                    snprintf(eb, ebn,
                             "expert_io: %s: csr blob row %llu unplaced",
                             s->label.c_str(), (unsigned long long)r);
                        return EI_ERR_INVALID;
                }
                for (int f = 0; f < n_fields; f++) {
                    if (field_off[f] > blob.second ||
                        blob.second - field_off[f] < field_len[f]) {
                        snprintf(eb, ebn,
                                 "expert_io: %s: csr blob row %llu field %d "
                                 "exceeds slot (%llu + %llu > %llu)",
                                 s->label.c_str(), (unsigned long long)r, f,
                                 (unsigned long long)field_off[f],
                                 (unsigned long long)field_len[f],
                                 (unsigned long long)blob.second);
                                return EI_ERR_INVALID;
                    }
                    tt[((size_t)i * out_fields + f) * 2] =
                        (int64_t)(blob.first + field_off[f]);
                    tt[((size_t)i * out_fields + f) * 2 + 1] =
                        (int64_t)field_len[f];
                }
            } else {
                for (int f = 0; f < n_keys; f++) {
                    const size_t ti = ((size_t)i * out_fields + f) * 2;
                    const uint64_t addr = (uint64_t)tt[ti];
                    const uint64_t len = (uint64_t)tt[ti + 1];
                    const uint64_t expect = field_row_bytes[(size_t)f];
                    if (!addr || len != expect) {
                        snprintf(eb, ebn,
                                 "expert_io: %s: csr tables row %llu field %d "
                                 "(key %s) unplaced or length %llu != row_bytes "
                                 "%llu",
                                 s->label.c_str(), (unsigned long long)r, f,
                                 ename(s, key_ids[f]).c_str(),
                                 (unsigned long long)len,
                                 (unsigned long long)expect);
                                return EI_ERR_INVALID;
                    }
                }
            }
        }
        cudaError_t t1 = cudaMemcpyAsync(table_dev, tt, tbytes,
                                         cudaMemcpyHostToDevice, stream);
        cudaError_t t2 = cudaMemcpyAsync(rowmap_dev, rm,
                                         (size_t)n_experts * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream);
        cudaError_t t3 = cudaGetLastError();
        if (t1 != cudaSuccess || t2 != cudaSuccess || t3 != cudaSuccess) {
            snprintf(eb, ebn, "expert_io: %s: kernel table H2D: %s",
                     s->label.c_str(),
                     cudaGetErrorString(t1 != cudaSuccess
                                            ? t1
                                            : (t2 != cudaSuccess ? t2 : t3)));
            return EI_ERR_CUDA;
        }
        if (cudaEventRecord(slot.ev, stream) != cudaSuccess) {
            snprintf(eb, ebn, "expert_io: %s: table slot event record: %s",
                     s->label.c_str(),
                     cudaGetErrorString(cudaGetLastError()));
            return EI_ERR_CUDA;
        }
        slot.in_use = true;
        if (n_active_out) *n_active_out = n_rows;
            return EI_OK;
    };

    bool table_emitted = false;
    if (async_sink) {
        int trc = emit_table();
        if (trc != EI_OK) {
            unwind(false);
            rollback_admissions();
            *n_out = 0;
            return trc;
        }
        table_emitted = true;
    }

    CufileBatchCtx cf_ctx;
    if (s->backend == EI_BACKEND_CUFILE) {
        char ceb[512];
        if (!cf_ctx.submit(s, batch, ceb, sizeof(ceb))) {
            if (eb && ebn) snprintf(eb, ebn, "%s", ceb);
            unwind(false);
            rollback_admissions();
            *n_out = 0;
            return EI_ERR_CUDA;
        }
    }

    s->stats.chunks += (uint64_t)batch.size();
    s->stats.jobs += (uint64_t)jobs.size();
    s->stats.entries += dbg_entries;
    s->stats.fd_bytes += dbg_fd_bytes;
    s->stats.cpu_direct_bytes += plan_cpu_bytes;
    s->stats.admit_gpu_bytes += plan_admit_bytes;

    dbg_t = ei_now_s();
    /* ---- issue all reads ---- */
    bool poisoned = false;  /* kernel may still write our buffers */
    if (s->backend == EI_BACKEND_URING) {
        for (size_t ji = 0; ji < jobs.size() && !poisoned; ji++) {
            JobCtx &j = jobs[ji];
            if (j.src_mem) {  /* arena rows need no ring slot: memcpy inline */
                std::string err;
                bool ok = read_job(s, &j, err);
                job_done(s, &j, ok, err);
                continue;
            }
            while (!s->ring.queue_read(j.dst, (unsigned)j.len, j.off, ji)) {
                s->ring.kick();
                bool got = s->ring.reap_one_blocking(
                    [&](struct io_uring_cqe &cqe) {
                        JobCtx &cj = jobs[cqe.user_data];
                        bool ok = cqe.res >= 0 && (uint64_t)cqe.res == cj.len;
                        std::string err;
                        if (!ok) {
                            err = "expert_io: " + s->label + ": uring read " +
                                  std::to_string(cj.len) + "B at offset " +
                                  std::to_string(cj.off) + " returned " +
                                  std::to_string(cqe.res) +
                                  (cqe.res < 0 ? std::string(" (") +
                                       strerror(-cqe.res) + ")"
                                               : std::string(" (short)"));
                        }
                        job_done(s, &cj, ok, err);
                    });
                if (!got) {
                    /* enter error: accepted reads may still land in our
                     * buffers. Report loudly and LEAK the slabs (never
                     * free memory the kernel might still write). */
                    poisoned = true;
                    std::lock_guard<std::mutex> lk(s->mu);
                    for (JobCtx &jj : jobs) {
                        Chunk *c = jj.chunk;
                        if (!c->failed) {
                            c->failed = true;
                            c->err_code = EI_ERR_IO;
                            c->err = "expert_io: " + s->label +
                                     ": io_uring_enter: " + strerror(errno);
                        }
                    }
                    s->cv.notify_all();
                    break;
                }
            }
        }
        s->ring.kick();
    } else {
        std::lock_guard<std::mutex> lk(s->mu);
        for (auto &j : jobs) s->jobq.push_back(&j);
        s->cv.notify_all();
    }

    s->stats.issue += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();

    /* ---- complete chunk by chunk; DMA as each chunk's reads land ---- */
    bool abort = false;
    for (size_t ci = 0; ci < batch.size() && !abort; ci++) {
        Chunk *c = batch[ci];
        double dbg_wait_t = ei_now_s();
        if (s->backend == EI_BACKEND_URING) {
            while (c->pending.load() > 0 && !c->failed) {
                bool got = s->ring.reap_one_blocking(
                    [&](struct io_uring_cqe &cqe) {
                        JobCtx &cj = jobs[cqe.user_data];
                        bool ok = cqe.res >= 0 && (uint64_t)cqe.res == cj.len;
                        std::string err;
                        if (!ok) {
                            err = "expert_io: " + s->label + ": uring read " +
                                  std::to_string(cj.len) + "B at offset " +
                                  std::to_string(cj.off) + " returned " +
                                  std::to_string(cqe.res) +
                                  (cqe.res < 0 ? std::string(" (") +
                                       strerror(-cqe.res) + ")"
                                               : std::string(" (short)"));
                        }
                        job_done(s, &cj, ok, err);
                    });
                if (!got) {
                    poisoned = true;
                    std::lock_guard<std::mutex> lk(s->mu);
                    if (!c->failed) {
                        c->failed = true;
                        c->err_code = EI_ERR_IO;
                        c->err = "expert_io: " + s->label +
                                 ": io_uring_enter: " + strerror(errno);
                    }
                    break;
                }
            }
        } else {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv.wait(lk, [&] {
                return c->reads_done ||
                       (c->failed && c->pending.load() == 0);
            });
        }
        s->stats.read_wait += ei_now_s() - dbg_wait_t;
        if (c->failed) {
            if (c->pending.load() > 0) {
                if (s->backend == EI_BACKEND_URING) {
                    while (c->pending.load() > 0) {
                        bool got = s->ring.reap_one_blocking(
                            [&](struct io_uring_cqe &cqe) {
                                JobCtx &cj = jobs[cqe.user_data];
                                bool ok = cqe.res >= 0 &&
                                          (uint64_t)cqe.res == cj.len;
                                std::string err = "expert_io: " + s->label +
                                                  ": uring read failed";
                                job_done(s, &cj, ok, err);
                            });
                        if (!got) break;
                    }
                } else {
                    std::unique_lock<std::mutex> lk(s->mu);
                    s->cv.wait(lk, [&] { return c->pending.load() == 0; });
                }
            }
            abort = true;
            rc = c->err_code;
            if (first_err.empty()) first_err = c->err;
            continue;  /* keep reaping the rest below */
        }
        if (c->cufile_direct) {
            std::string cf_err;
            if (!cf_ctx.wait_chunk(s, c, cf_err)) {
                c->failed = true;
                c->err_code = EI_ERR_IO;
                c->err = cf_err;
                abort = true;
                rc = c->err_code;
                if (first_err.empty()) first_err = c->err;
                continue;
            }
        }
        if (!chunk_dma(s, c, stream, eb, ebn)) {
            abort = true;
            rc = EI_ERR_CUDA;
            continue;
        }
        if (c->mode == kChunkAdmitGpu) {
            for (size_t k = 0; k < c->entries.size(); k++) {
                const EiEntry &e = c->entries[k];
                mark_resident(s, e.key_id, e.row, 1,
                              (void *)(uintptr_t)c->entry_addrs[k], e.length);
            }
        } else if (c->mode == kChunkNormal && pool) {
            for (size_t k = 0; k < c->entries.size(); k++) {
                void *dst = c->admit_dst[k];
                if (!dst) continue;
                const EiEntry &e = c->entries[k];
                memcpy(dst, (char *)c->slab->host + e.offset_in_slab,
                       (size_t)e.length);
                mark_resident(s, e.key_id, e.row, 2, dst, e.length);
            }
        }
        if (async_sink) {
            if (c->n_stages <= 0 || !c->ev) {
                abort = true;
                rc = EI_ERR_CUDA;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(async_sink->mu);
                async_sink->ready_batches.push_back(
                    ReadyBatch{c->stage0, c->n_stages, c->ev});
            }
            async_sink->cv.notify_all();
        }
    }
    cf_ctx.finish(s);
    /* if we aborted, drain every remaining chunk so no worker/ring entry
     * references freed jobs, then unwind everything */
    if (abort) {
        for (Chunk *c : batch) {
            if (c->pending.load() == 0) continue;
            if (s->backend == EI_BACKEND_URING) {
                while (c->pending.load() > 0) {
                    bool got = s->ring.reap_one_blocking(
                        [&](struct io_uring_cqe &cqe) {
                            JobCtx &cj = jobs[cqe.user_data];
                            if (cj.chunk->pending.load() > 0)
                                job_done(s, &cj, cj.chunk->failed,
                                         cj.chunk->err);
                        });
                    if (!got) break;
                }
            } else {
                std::unique_lock<std::mutex> lk(s->mu);
                s->cv.wait(lk, [&] { return c->pending.load() == 0; });
            }
        }
        if (is_gpu)
            cudaStreamSynchronize(stream);  /* no DMA may touch freed slabs */
        if (async_sink && async_sink->cuda_stream &&
            (void *)stream != async_sink->cuda_stream)
            cudaStreamSynchronize((cudaStream_t)async_sink->cuda_stream);
        unwind(poisoned);
        rollback_admissions();
        *n_out = 0;
        if (eb && ebn && !first_err.empty())
            snprintf(eb, ebn, "%s", first_err.c_str());
        return rc;
    }

    s->stats.complete_dma += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();

    /* ---- publish handles ---- */
    for (size_t ci = 0; ci < batch.size(); ci++) {
        uint64_t h = s->next_handle++;
        std::lock_guard<std::mutex> lk(s->mu);
        s->chunks[h] = batch[ci];
        out_handles[ci] = h;
    }
    *n_out = (int)batch.size();
    auto cleanup_published = [&]() {
        char e2[256];
        for (size_t ci = 0; ci < batch.size(); ci++)
            ei_release(s, out_handles[ci], e2, sizeof(e2));
        rollback_admissions();
        *n_out = 0;
    };
    s->stats.publish += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();

    if (!table_emitted && table_dev) {
        int table_rc = emit_table();
        if (table_rc != EI_OK) {
            cleanup_published();
            return table_rc;
        }
    }


    /* ---- resident handle: descriptor-only, no slab, no fd read, no DMA ---- */
    if (!res_entries.empty()) {
        Chunk *rc = new Chunk();
        rc->is_gpu = true;
        rc->ev_done = true;
        rc->resident = true;
        rc->entries = std::move(res_entries);
        rc->entry_addrs = std::move(res_addrs);
        uint64_t h = s->next_handle++;
        std::lock_guard<std::mutex> lk(s->mu);
        s->chunks[h] = rc;
        out_handles[*n_out] = h;
        (*n_out)++;
    }
    return EI_OK;
}


/* ------------------------------------------------------------------ */
/* public ABI                                                          */
/* ------------------------------------------------------------------ */
extern "C" {

EiSource *ei_open(int fd, const char *file_label, const EiKeySpec *keys,
                  int n_keys, int backend, uint64_t slab_bytes,
                  int ring_depth, char *errbuf, size_t errbuf_len) {
    if (fd < 0 || n_keys < 0 || (n_keys > 0 && !keys) ||
        backend < EI_BACKEND_AUTO || backend > EI_BACKEND_CUFILE) {
        if (errbuf && errbuf_len)
            snprintf(errbuf, errbuf_len, "expert_io: ei_open: bad arguments");
        return nullptr;
    }
    EiSource *s = new EiSource();
    s->fd = fd;
    s->label = file_label ? file_label : "source";
    s->slab_bytes = slab_bytes ? slab_bytes : kDefaultSlabBytes;
    s->ring_depth = ring_depth > 0 ? ring_depth : kDefaultRingDepth;
    uint64_t max_row = 0;
    for (int i = 0; i < n_keys; i++) {
        if (keys[i].row_bytes == 0 || keys[i].n_rows == 0) {
            if (errbuf && errbuf_len)
                snprintf(errbuf, errbuf_len,
                         "expert_io: %s: key %u has zero geometry",
                         s->label.c_str(), keys[i].key_id);
            delete s;
            return nullptr;
        }
        max_row = std::max(max_row, keys[i].row_bytes);
        s->keys.push_back(keys[i]);
        if (!s->key_index.emplace(keys[i].key_id, s->keys.size() - 1).second) {
            if (errbuf && errbuf_len)
                snprintf(errbuf, errbuf_len,
                         "expert_io: %s: duplicate key_id %u",
                         s->label.c_str(), keys[i].key_id);
            delete s;
            return nullptr;
        }
    }
    if (s->slab_bytes < max_row) s->slab_bytes = max_row;

    std::string reason;
    if (backend == EI_BACKEND_CUFILE) {
        if (s->slab_bytes & 4095) {
            if (errbuf && errbuf_len)
                snprintf(errbuf, errbuf_len,
                         "expert_io: %s: cufile requires slab_bytes multiple "
                         "of 4096 (got %llu)",
                         s->label.c_str(),
                         (unsigned long long)s->slab_bytes);
            delete s;
            return nullptr;
        }
        for (const EiKeySpec &ks : s->keys) {
            if ((ks.base_off & 4095) || (ks.row_bytes & 4095)) {
                if (errbuf && errbuf_len)
                    snprintf(errbuf, errbuf_len,
                             "expert_io: %s: cufile key %s requires 4 KiB "
                             "aligned base_off/row_bytes (base %llu, row %llu)",
                             s->label.c_str(), ks.name ? ks.name : "?",
                             (unsigned long long)ks.base_off,
                             (unsigned long long)ks.row_bytes);
                delete s;
                return nullptr;
            }
        }
        char ceb[512];
        if (!cufile_open_source(s, fd, ceb, sizeof(ceb))) {
            if (errbuf && errbuf_len) snprintf(errbuf, errbuf_len, "%s", ceb);
            delete s;
            return nullptr;
        }
        s->backend = EI_BACKEND_CUFILE;
        reason = "cuFile O_DIRECT handle registered";
    } else if (backend != EI_BACKEND_POOL) {
        if (s->ring.setup(kUringEntries)) {
            if (s->ring.register_fd(fd)) {
                s->backend = EI_BACKEND_URING;
                reason = "io_uring_setup ok, entries=" +
                         std::to_string(kUringEntries) + ", fixed file";
            } else {
                reason = std::string("IORING_REGISTER_FILES failed: ") +
                         strerror(errno) + " -> preadv-pool";
                s->ring.teardown();
                s->backend = EI_BACKEND_POOL;
            }
        } else {
            reason = std::string("io_uring_setup failed: ") + strerror(errno) +
                     " -> preadv-pool";
            s->backend = EI_BACKEND_POOL;
        }
        if (backend == EI_BACKEND_URING && s->backend != EI_BACKEND_URING) {
            if (errbuf && errbuf_len)
                snprintf(errbuf, errbuf_len, "expert_io: %s: uring forced: %s",
                         s->label.c_str(), reason.c_str());
            delete s;
            return nullptr;
        }
    } else {
        s->backend = EI_BACKEND_POOL;
        reason = "pool requested by caller";
    }
    const char *bname = s->backend == EI_BACKEND_URING
                            ? "uring"
                            : (s->backend == EI_BACKEND_CUFILE ? "cufile"
                                                               : "preadv-pool");
    printf("[expert_io] %s: backend=%s slab_bytes=%llu ring_depth=%d (%s)\n",
           s->label.c_str(), bname, (unsigned long long)s->slab_bytes,
           s->ring_depth, reason.c_str());
#if EI_HAVE_CUFILE
    if (s->backend == EI_BACKEND_CUFILE && s->cf_props_ok) {
        const CUfileDrvProps_t &pr = s->cf_props;
        printf("[expert_io] %s: cufile props nvfs=%u.%u dstatus=0x%x "
               "dcontrol=0x%x fflags=0x%x max_direct_io=%zu "
               "poll_thresh=%zu max_batch_io_size=%u max_batch_timeout_ms=%u "
               "max_dev_cache=%u per_buf_cache=%u max_dev_pinned=%u\n",
               s->label.c_str(), pr.nvfs.major_version, pr.nvfs.minor_version,
               pr.nvfs.dstatusflags, pr.nvfs.dcontrolflags, pr.fflags,
               pr.nvfs.max_direct_io_size, pr.nvfs.poll_thresh_size,
               pr.max_batch_io_size, pr.max_batch_io_timeout_msecs,
               pr.max_device_cache_size, pr.per_buffer_cache_size,
               pr.max_device_pinned_mem_size);
    }
#endif
    fflush(stdout);

    if (s->backend == EI_BACKEND_POOL) {
        for (int i = 0; i < kPoolWorkers; i++)
            s->workers.emplace_back(pool_worker, s);
    }
    return s;
}

int ei_add_keys(EiSource *s, const EiKeySpec *keys, int n_keys, char *eb,
                size_t ebn) {
    if (!s || n_keys < 0 || (n_keys > 0 && !keys)) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: ei_add_keys: bad arguments",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lk(s->mu);
    uint64_t max_row = 0;
    std::vector<EiKeySpec> add;
    add.reserve((size_t)n_keys);
    for (int i = 0; i < n_keys; i++) {
        if (keys[i].row_bytes == 0 || keys[i].n_rows == 0) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: key %u has zero geometry",
                         s->label.c_str(), keys[i].key_id);
            return EI_ERR_INVALID;
        }
        if (s->key_index.count(keys[i].key_id)) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: duplicate key_id %u",
                         s->label.c_str(), keys[i].key_id);
            return EI_ERR_INVALID;
        }
        for (const EiKeySpec &prev : add)
            if (prev.key_id == keys[i].key_id) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: duplicate key_id %u",
                             s->label.c_str(), keys[i].key_id);
                return EI_ERR_INVALID;
            }
        if (s->backend == EI_BACKEND_CUFILE &&
            ((keys[i].base_off & 4095) || (keys[i].row_bytes & 4095))) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: cufile key %s requires 4 KiB aligned "
                         "base_off/row_bytes (base %llu, row %llu)",
                         s->label.c_str(),
                         keys[i].name ? keys[i].name : "?",
                         (unsigned long long)keys[i].base_off,
                         (unsigned long long)keys[i].row_bytes);
            return EI_ERR_INVALID;
        }
        max_row = std::max(max_row, keys[i].row_bytes);
        add.push_back(keys[i]);
    }
    if (max_row > s->slab_bytes) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: key row_bytes %llu exceeds slab_bytes "
                     "%llu (slabs are fixed after open; a row must fault "
                     "whole)",
                     s->label.c_str(), (unsigned long long)max_row,
                     (unsigned long long)s->slab_bytes);
        return EI_ERR_INVALID;
    }
    for (const EiKeySpec &ks : add) {
        s->key_index.emplace(ks.key_id, s->keys.size());
        s->keys.push_back(ks);
    }
    return EI_OK;
}

int ei_add_layers(EiSource *s, const EiLayerSpec *layers, int n_layers,
                  char *eb, size_t ebn) {
    if (!s || n_layers < 0 || (n_layers > 0 && !layers)) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: ei_add_layers: bad arguments",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    std::vector<std::pair<uint32_t, LayerDesc>> add;
    std::lock_guard<std::mutex> lk(s->mu);
    for (int i = 0; i < n_layers; i++) {
        const EiLayerSpec &ls = layers[i];
        if (ls.n_keys <= 0 || !ls.key_ids) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: layer %u has no keys",
                         s->label.c_str(), ls.layer_id);
            return EI_ERR_INVALID;
        }
        if (ls.n_fields < 0 ||
            (ls.n_fields > 0 && (!ls.field_off || !ls.field_len || ls.n_keys != 1))) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: layer %u bad field descriptors",
                         s->label.c_str(), ls.layer_id);
            return EI_ERR_INVALID;
        }
        if (s->layers.count(ls.layer_id)) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: duplicate layer_id %u",
                         s->label.c_str(), ls.layer_id);
            return EI_ERR_INVALID;
        }
        for (const auto &prev : add)
            if (prev.first == ls.layer_id) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: duplicate layer_id %u",
                             s->label.c_str(), ls.layer_id);
                return EI_ERR_INVALID;
            }
        LayerDesc d;
        d.name = ls.name ? ls.name : "";
        d.key_ids.assign(ls.key_ids, ls.key_ids + ls.n_keys);
        for (uint32_t kid : d.key_ids) {
            if (!s->key_index.count(kid)) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: layer %u unknown key_id %u",
                             s->label.c_str(), ls.layer_id, kid);
                return EI_ERR_INVALID;
            }
        }
        if (ls.n_fields > 0) {
            d.field_off.assign(ls.field_off, ls.field_off + ls.n_fields);
            d.field_len.assign(ls.field_len, ls.field_len + ls.n_fields);
        }
        add.emplace_back(ls.layer_id, std::move(d));
    }
    for (auto &kv : add) s->layers.emplace(kv.first, std::move(kv.second));
    return EI_OK;
}

void ei_close(EiSource *s) {
    if (!s) return;
    if (s->stats.csr_calls || s->stats.finish_calls) {
        const EiStats &st = s->stats;
        const double total = st.csr_total + st.finish_total;
        const double gib = (double)st.fd_bytes / (1024.0 * 1024.0 * 1024.0);
        const double rate = total > 0 ? gib / total : 0.0;
        printf("[expert_io] %s: stats csr=%llu finish=%llu rows=%llu/%llu "
               "fd=%llu fd_GiB=%.3f entries=%llu chunks=%llu jobs=%llu "
               "res=%llu cpu_direct_bytes=%llu admit_gpu_bytes=%llu "
               "total_s=%.3f csr_s=%.3f finish_s=%.3f rate_GiBps=%.3f "
               "req_setup_s=%.3f prep_launch_s=%.3f prep_wait_s=%.3f "
               "csr_host_s=%.3f fault_s=%.3f validate_s=%.3f res_split_s=%.3f "
               "plan_s=%.3f bind_s=%.3f issue_s=%.3f read_wait_s=%.3f "
               "complete_dma_s=%.3f publish_s=%.3f table_s=%.3f "
               "tab_wait_s=%.3f\n",
               s->label.c_str(), (unsigned long long)st.csr_calls,
               (unsigned long long)st.finish_calls,
               (unsigned long long)st.rows,
               (unsigned long long)st.rows_raw,
               (unsigned long long)st.fd_bytes, gib,
               (unsigned long long)st.entries,
               (unsigned long long)st.chunks,
               (unsigned long long)st.jobs,
               (unsigned long long)st.res_entries,
               (unsigned long long)st.cpu_direct_bytes,
               (unsigned long long)st.admit_gpu_bytes, total, st.csr_total,
               st.finish_total, rate, st.req_setup, st.prep_launch,
               st.prep_wait, st.csr_host, st.fault_total, st.validate,
               st.res_split, st.plan, st.bind, st.issue, st.read_wait,
               st.complete_dma, st.publish, st.table, st.tab_wait);
        fflush(stdout);
    }
    if (s->async_started) {
        {
            std::lock_guard<std::mutex> lk(s->async_mu);
            s->async_quit = true;
        }
        s->async_cv.notify_all();
        if (s->async_thread.joinable()) s->async_thread.join();
        for (auto &kv : s->async_batches) {
            AsyncBatch *b = kv.second;
            if (b->ready) cudaEventDestroy(b->ready);
            delete b;
        }
        s->async_batches.clear();
        if (s->copy_stream) {
            cudaStreamDestroy(s->copy_stream);
            s->copy_stream = nullptr;
        }
    }
    {
        std::lock_guard<std::mutex> lk(s->defer_mu);
        for (DeferredSlabs *g : s->deferred) {
            cudaEventSynchronize(g->ev);
            for (Slab *sl : g->gpu) s->gpu_free.push_back(sl);
            for (Slab *sl : g->cpu) s->cpu_free.push_back(sl);
            for (cudaEvent_t ev : g->chunk_ev)
                if (ev) s->ev_free.push_back(ev);
            cudaEventDestroy(g->ev);
            delete g;
        }
        s->deferred.clear();
    }
    if (!s->workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(s->mu);
            s->quit = true;
        }
        s->cv.notify_all();
        for (auto &t : s->workers) t.join();
    }
    for (auto &kv : s->chunks) {
        Chunk *c = kv.second;
        if (c->slab) {
            if (c->is_gpu) cudaDeviceSynchronize();  /* no in-flight DMA at free */
            slab_give(s, c->slab, c->is_gpu);
        }
        if (c->ev) cudaEventDestroy(c->ev);
        delete c;
    }
    s->chunks.clear();
    for (cudaEvent_t ev : s->ev_free) cudaEventDestroy(ev);
    s->ev_free.clear();
    for (auto &pl : s->pool_list) free_pool_arenas(pl);
    s->pool_list.clear();
    s->pool_index.clear();
    for (Slab *sl : s->cpu_free) {
        free(sl->host);
        delete sl;
    }
    for (Slab *sl : s->gpu_free) {
        if (sl->cufile_reg) cufile_deregister_buffer(s, sl->dev);
        cudaFree(sl->dev);
        if (sl->host) cudaFreeHost(sl->host);
        delete sl;
    }
    if (s->req_host) cudaFreeHost(s->req_host);
    if (s->prep_ev) cudaEventDestroy(s->prep_ev);
    for (int i = 0; i < kTableSlots; i++) {
        if (s->tab_slots[i].host) cudaFreeHost(s->tab_slots[i].host);
        if (s->tab_slots[i].ev) cudaEventDestroy(s->tab_slots[i].ev);
    }
    cufile_close_source(s);
    s->ring.teardown();
    delete s;
}

int ei_fault_to_cpu(EiSource *s, const uint32_t *key_ids, int n_keys,
                    const uint64_t *rows, int n_rows, uint64_t *out_handles,
                    int max_handles, int *n_out, char *eb, size_t ebn) {
    if (!s || !key_ids || !rows || !out_handles || !n_out)
        return EI_ERR_INVALID;
    return fault_expanded(s, key_ids, n_keys, rows, n_rows, false, nullptr,
                          out_handles, max_handles, n_out, eb, ebn);
}

int ei_fault_to_gpu(EiSource *s, const uint32_t *key_ids, int n_keys,
                    const uint64_t *rows, int n_rows, void *cuda_stream,
                    uint64_t *out_handles, int max_handles, int *n_out,
                    char *eb, size_t ebn) {
    if (!s || !key_ids || !rows || !out_handles || !n_out)
        return EI_ERR_INVALID;
    return fault_expanded(s, key_ids, n_keys, rows, n_rows, true,
                          (cudaStream_t)cuda_stream, out_handles, max_handles,
                          n_out, eb, ebn);
}

static int fault_csr_impl(EiSource *s, const void *gather_ids_dev,
                          const void *expert_offsets_dev, int64_t n_experts,
                          int64_t n_tokens,
                          const uint32_t *key_ids, int n_keys,
                          void *cuda_stream,
                          uint64_t *out_handles, int max_handles, int *n_out,
                          void *table_dev, void *rowmap_dev,
                          int *n_active_out, char *eb, size_t ebn,
                          const uint64_t *field_off = nullptr,
                          const uint64_t *field_len = nullptr,
                          int n_fields = 0,
                          void *dma_stream_arg = nullptr,
                          bool complete_rows_allowed = false,
                          AsyncBatch *async_sink = nullptr) {
    if (!s || !expert_offsets_dev || n_experts <= 0 || n_tokens < 0 ||
        !key_ids || !out_handles || !n_out ||
        (n_fields > 0 && (n_keys != 1 || !field_off || !field_len)))
        return EI_ERR_INVALID;
    (void)gather_ids_dev;  /* accepted, not dereferenced */
    EiPhaseTimer dbg_total(s->stats.csr_total);
    s->stats.csr_calls++;
    double dbg_t = ei_now_s();
    cudaStream_t prep_stream = (cudaStream_t)cuda_stream;
    cudaStream_t data_stream = dma_stream_arg ? (cudaStream_t)dma_stream_arg
                                              : prep_stream;
    const size_t need = sizeof(EiCsrRequest) +
                        (size_t)n_experts * sizeof(uint64_t);
    if (s->req_cap < need) {
        if (s->req_host) cudaFreeHost(s->req_host);
        s->req_host = nullptr;
        s->req_dev = nullptr;
        s->req_cap = 0;
        void *host = nullptr;
        void *dev = nullptr;
        if (cudaHostAlloc(&host, need, cudaHostAllocMapped) != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: CSR request alloc failed",
                         s->label.c_str());
            return EI_ERR_CUDA;
        }
        if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
            cudaFreeHost(host);
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: CSR request device ptr failed",
                         s->label.c_str());
            return EI_ERR_CUDA;
        }
        s->req_host = host;
        s->req_dev = dev;
        s->req_cap = need;
    }
    s->stats.req_setup += ei_now_s() - dbg_t;
    EiCsrRequest *rhost = static_cast<EiCsrRequest *>(s->req_host);
    memset(rhost, 0, sizeof(EiCsrRequest));
    const uint64_t seq = ++s->req_seq;
    dbg_t = ei_now_s();
    {
        char peb[256];
        if (ei_prep_csr_request(s->req_dev, expert_offsets_dev, n_experts,
                                n_tokens, prep_stream, seq, peb, sizeof(peb)) !=
            0) {
            if (eb && ebn) snprintf(eb, ebn, "%s", peb);
            return EI_ERR_CUDA;
        }
    }
    s->stats.prep_launch += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();
    if (!s->prep_ev) {
        if (cudaEventCreateWithFlags(&s->prep_ev, cudaEventDisableTiming) !=
            cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: CSR prep event: %s",
                         s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
            return EI_ERR_CUDA;
        }
    }
    if (cudaEventRecord(s->prep_ev, prep_stream) != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: CSR prep event record: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        return EI_ERR_CUDA;
    }
    cudaError_t prep_ce = cudaEventSynchronize(s->prep_ev);
    if (prep_ce != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: CSR prep stream: %s",
                     s->label.c_str(), cudaGetErrorString(prep_ce));
        return EI_ERR_CUDA;
    }
    if (__atomic_load_n(&rhost->ready_seq, __ATOMIC_ACQUIRE) != seq) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: CSR prep sequence missing",
                     s->label.c_str());
        return EI_ERR_CUDA;
    }
    s->stats.prep_wait += ei_now_s() - dbg_t;
    dbg_t = ei_now_s();
    if (rhost->error == 1) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: CSR offsets start %llu != 0",
                     s->label.c_str(), (unsigned long long)rhost->bad_a);
        return EI_ERR_INVALID;
    }
    if (rhost->error == 2) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: CSR offsets not monotonic at %llu "
                     "(%llu -> %llu)",
                     s->label.c_str(),
                     (unsigned long long)rhost->bad_index,
                     (unsigned long long)rhost->bad_a,
                     (unsigned long long)rhost->bad_b);
        return EI_ERR_INVALID;
    }
    if (rhost->error == 3) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: CSR tail %llu != gather_ids length %llu",
                     s->label.c_str(), (unsigned long long)rhost->bad_a,
                     (unsigned long long)rhost->bad_b);
        return EI_ERR_INVALID;
    }
    s->stats.rows_raw += rhost->n_rows;
    std::vector<uint64_t> rows;
    rows.reserve((size_t)rhost->n_rows);
    for (uint64_t i = 0; i < rhost->n_rows; i++)
        rows.push_back(rhost->rows[i]);
    if (s->debug_max_active > 0 &&
        rows.size() > (size_t)s->debug_max_active)
        rows.resize((size_t)s->debug_max_active);
    /* census: record active rows in the preallocated ring while armed */
    if (s->census_on && n_keys > 0 &&
        (size_t)n_keys <= s->census_keys_per_slot &&
        rows.size() <= s->census_rows_per_slot &&
        !s->census_records.empty()) {
        const size_t slot =
            (size_t)(s->census_seq % (uint64_t)EiSource::kCensusSlots);
        CensusRecord &rec = s->census_records[slot];
        rec.seq = s->census_seq;
        rec.key_off = (uint32_t)(slot * s->census_keys_per_slot);
        rec.n_keys = (uint32_t)n_keys;
        rec.row_off = (uint32_t)(slot * s->census_rows_per_slot);
        rec.n_rows = (uint32_t)rows.size();
        for (int k = 0; k < n_keys; k++)
            s->census_keys[(size_t)rec.key_off + (size_t)k] = key_ids[k];
        for (size_t k = 0; k < rows.size(); k++)
            s->census_rows[(size_t)rec.row_off + k] = rows[k];
        s->census_seq++;
    }
    s->stats.rows += rows.size();
    s->stats.csr_host += ei_now_s() - dbg_t;
    if (rows.empty()) {
        *n_out = 0;
        if (n_active_out) *n_active_out = 0;
        return EI_OK;
    }
    return fault_expanded(s, key_ids, n_keys, rows.data(), (int)rows.size(),
                          true, data_stream, out_handles, max_handles, n_out,
                          eb, ebn, table_dev, rowmap_dev, n_experts,
                          n_active_out, field_off, field_len, n_fields,
                          complete_rows_allowed, async_sink);
}

int ei_fault_from_csr(EiSource *s, const void *gather_ids_dev,
                      const void *expert_offsets_dev, int64_t n_experts,
                      int64_t n_tokens,
                      const uint32_t *key_ids, int n_keys, void *cuda_stream,
                      uint64_t *out_handles, int max_handles, int *n_out,
                      char *eb, size_t ebn) {
    return fault_csr_impl(s, gather_ids_dev, expert_offsets_dev, n_experts,
                          n_tokens, key_ids, n_keys, cuda_stream, out_handles,
                          max_handles, n_out, nullptr, nullptr, nullptr, eb,
                          ebn);
}

int ei_fault_from_csr_tables(EiSource *s, const void *gather_ids_dev,
                             const void *expert_offsets_dev, int64_t n_experts,
                             int64_t n_tokens,
                             const uint32_t *key_ids, int n_keys,
                             void *cuda_stream,
                             uint64_t *out_handles, int max_handles, int *n_out,
                             void *table_dev, void *rowmap_dev,
                             int *n_active_out, char *eb, size_t ebn) {
    return fault_csr_impl(s, gather_ids_dev, expert_offsets_dev, n_experts,
                          n_tokens, key_ids, n_keys, cuda_stream, out_handles,
                          max_handles, n_out, table_dev, rowmap_dev,
                          n_active_out, eb, ebn);
}

int ei_fault_from_csr_blob_tables(EiSource *s, const void *gather_ids_dev,
                                  const void *expert_offsets_dev,
                                  int64_t n_experts, int64_t n_tokens,
                                  uint32_t blob_key_id, int n_fields,
                                  const uint64_t *field_off,
                                  const uint64_t *field_len,
                                  void *cuda_stream,
                                  uint64_t *out_handles, int max_handles,
                                  int *n_out, void *table_dev,
                                  void *rowmap_dev, int *n_active_out,
                                  char *eb, size_t ebn) {
    return fault_csr_impl(s, gather_ids_dev, expert_offsets_dev, n_experts,
                          n_tokens, &blob_key_id, 1, cuda_stream,
                          out_handles, max_handles, n_out, table_dev,
                          rowmap_dev, n_active_out, eb, ebn, field_off,
                          field_len, n_fields);
}

static void async_run_batch(EiSource *s, AsyncBatch *b) {
    int rc = EI_OK;
    std::string err;
    if (cudaSetDevice(b->device) != cudaSuccess) {
        rc = EI_ERR_CUDA;
        err = std::string("expert_io: async set device: ") +
              cudaGetErrorString(cudaGetLastError());
    }
    if (rc == EI_OK) {
        const uint32_t *kids = b->key_ids.data();
        int nk = (int)b->key_ids.size();
        int nf = b->n_fields;
        const uint64_t *foff = nf > 0 ? b->field_off.data() : nullptr;
        const uint64_t *flen = nf > 0 ? b->field_len.data() : nullptr;
        if (b->layer) {
            kids = b->layer->key_ids.data();
            nk = (int)b->layer->key_ids.size();
            nf = (int)b->layer->field_off.size();
            foff = nf > 0 ? b->layer->field_off.data() : nullptr;
            flen = nf > 0 ? b->layer->field_len.data() : nullptr;
        } else if (b->is_blob) {
            kids = &b->blob_key_id;
            nk = 1;
        }
        b->handles.resize(1024);
        for (;;) {
            int nh = 0;
            char eb[1024];
            eb[0] = '\0';
            rc = fault_csr_impl(
                s, b->gather_ids_dev, b->expert_offsets_dev, b->n_experts,
                b->n_tokens, kids, nk, b->cuda_stream, b->handles.data(),
                (int)b->handles.size(), &nh, b->table_dev, b->rowmap_dev,
                &b->n_active, eb, sizeof(eb), foff, flen, nf,
                (void *)s->copy_stream, b->complete_rows,
                b->streaming ? b : nullptr);
            if (rc == EI_ERR_FULL && nh > (int)b->handles.size()) {
                b->handles.resize((size_t)nh);
                continue;
            }
            b->handles.resize((size_t)(nh > 0 ? nh : 0));
            if (rc != EI_OK) err = eb;
            break;
        }
    }
    if (rc == EI_OK &&
        cudaEventRecord(b->ready, s->copy_stream) != cudaSuccess) {
        rc = EI_ERR_CUDA;
        err = std::string("expert_io: async ready event: ") +
              cudaGetErrorString(cudaGetLastError());
    }
    {
        std::lock_guard<std::mutex> lk(b->mu);
        b->failed = rc != EI_OK;
        b->err_code = rc;
        b->err = err;
        b->ready_flag = true;
        b->batch_done = true;
    }
    b->cv.notify_all();
}

static void async_worker_loop(EiSource *s) {
    for (;;) {
        AsyncBatch *b = nullptr;
        {
            std::unique_lock<std::mutex> lk(s->async_mu);
            s->async_cv.wait(lk, [&] {
                return s->async_quit || !s->async_q.empty();
            });
            if (s->async_quit && s->async_q.empty()) return;
            b = s->async_q.front();
            s->async_q.pop_front();
        }
        async_run_batch(s, b);
    }
}

static int async_submit_impl(EiSource *s, bool is_blob, uint32_t blob_key_id,
                             int n_fields, const uint64_t *field_off,
                             const uint64_t *field_len,
                             const void *gather_ids_dev,
                             const void *expert_offsets_dev, int64_t n_experts,
                             int64_t n_tokens, const uint32_t *key_ids,
                             int n_keys, void *cuda_stream, void *table_dev,
                             void *rowmap_dev, uint64_t *out_batch, char *eb,
                             size_t ebn, const LayerDesc *layer_desc = nullptr,
                             bool complete_rows_allowed = false,
                             bool streaming = false) {
    const bool has_layer = layer_desc != nullptr;
    if (!s || !expert_offsets_dev || n_experts <= 0 || n_tokens < 0 ||
        (!has_layer && (!key_ids || n_keys <= 0)) || !out_batch || !table_dev ||
        !rowmap_dev ||
        (is_blob && n_fields > 0 && (!field_off || !field_len)) ||
        (!is_blob && n_fields != 0)) {
        if (eb && ebn) snprintf(eb, ebn, "expert_io: async submit: bad args");
        return EI_ERR_INVALID;
    }
    int dev = 0;
    cudaError_t cd = cudaGetDevice(&dev);
    cudaStream_t cs = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        if (s->async_quit) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: source closing", s->label.c_str());
            return EI_ERR_INVALID;
        }
        if (!s->async_started) {
            if (cd != cudaSuccess || cudaStreamCreateWithFlags(
                                             &s->copy_stream,
                                             cudaStreamNonBlocking) != cudaSuccess) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: async stream: %s",
                             s->label.c_str(),
                             cudaGetErrorString(cd != cudaSuccess ? cd
                                                                  : cudaGetLastError()));
                return EI_ERR_CUDA;
            }
            s->copy_device = dev;
            s->async_started = true;
            s->async_thread = std::thread(async_worker_loop, s);
        } else if (cd != cudaSuccess || s->copy_device != dev) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: async device mismatch",
                         s->label.c_str());
            return EI_ERR_INVALID;
        }
        cs = s->copy_stream;
    }
    cudaEvent_t ready = nullptr;
    if (cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: async ready event: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        return EI_ERR_CUDA;
    }
    AsyncBatch *b = new AsyncBatch();
    b->src = s;
    b->device = dev;
    b->is_blob = is_blob;
    b->blob_key_id = blob_key_id;
    b->n_fields = n_fields;
    b->layer = layer_desc;
    b->complete_rows = complete_rows_allowed || streaming;
    b->streaming = streaming;
    if (!has_layer) {
        b->key_ids.assign(key_ids, key_ids + n_keys);
        if (n_fields > 0) {
            b->field_off.assign(field_off, field_off + n_fields);
            b->field_len.assign(field_len, field_len + n_fields);
        }
    }
    b->gather_ids_dev = gather_ids_dev;
    b->expert_offsets_dev = expert_offsets_dev;
    b->n_experts = n_experts;
    b->n_tokens = n_tokens;
    b->cuda_stream = cuda_stream;
    b->table_dev = table_dev;
    b->rowmap_dev = rowmap_dev;
    b->ready = ready;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        b->id = s->next_batch++;
        s->async_batches[b->id] = b;
        s->async_q.push_back(b);
    }
    s->async_cv.notify_one();
    *out_batch = b->id;
    return EI_OK;
}

int ei_fault_from_csr_tables_async(EiSource *s, const void *gather_ids_dev,
                                   const void *expert_offsets_dev,
                                   int64_t n_experts, int64_t n_tokens,
                                   const uint32_t *key_ids, int n_keys,
                                   void *cuda_stream, void *table_dev,
                                   void *rowmap_dev, uint64_t *out_batch,
                                   char *eb, size_t ebn) {
    return async_submit_impl(s, false, 0, 0, nullptr, nullptr, gather_ids_dev,
                             expert_offsets_dev, n_experts, n_tokens, key_ids,
                             n_keys, cuda_stream, table_dev, rowmap_dev,
                             out_batch, eb, ebn);
}

int ei_fault_from_csr_blob_tables_async(
    EiSource *s, const void *gather_ids_dev, const void *expert_offsets_dev,
    int64_t n_experts, int64_t n_tokens, uint32_t blob_key_id, int n_fields,
    const uint64_t *field_off, const uint64_t *field_len, void *cuda_stream,
    void *table_dev, void *rowmap_dev, uint64_t *out_batch, char *eb,
    size_t ebn) {
    uint32_t kid = blob_key_id;
    return async_submit_impl(s, true, blob_key_id, n_fields, field_off,
                             field_len, gather_ids_dev, expert_offsets_dev,
                             n_experts, n_tokens, &kid, 1, cuda_stream,
                             table_dev, rowmap_dev, out_batch, eb, ebn);
}

int ei_fault_from_csr_layer_async(EiSource *s, uint32_t layer_id,
                                  const void *gather_ids_dev,
                                  const void *expert_offsets_dev,
                                  int64_t n_experts, int64_t n_tokens,
                                  void *cuda_stream, void *table_dev,
                                  void *rowmap_dev, uint64_t *out_batch,
                                  char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    const LayerDesc *layer = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        auto it = s->layers.find(layer_id);
        if (it == s->layers.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown layer %u",
                         s->label.c_str(), layer_id);
            return EI_ERR_INVALID;
        }
        layer = &it->second;
    }
    return async_submit_impl(s, false, 0, 0, nullptr, nullptr, gather_ids_dev,
                             expert_offsets_dev, n_experts, n_tokens, nullptr,
                             0, cuda_stream, table_dev, rowmap_dev, out_batch,
                             eb, ebn, layer);
}

int ei_fault_from_csr_layer_stream_async(
    EiSource *s, uint32_t layer_id, const void *gather_ids_dev,
    const void *expert_offsets_dev, int64_t n_experts, int64_t n_tokens,
    void *cuda_stream, void *table_dev, void *rowmap_dev,
    uint64_t *out_batch, char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    const LayerDesc *layer = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        auto it = s->layers.find(layer_id);
        if (it == s->layers.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown layer %u",
                         s->label.c_str(), layer_id);
            return EI_ERR_INVALID;
        }
        layer = &it->second;
    }
    return async_submit_impl(s, false, 0, 0, nullptr, nullptr, gather_ids_dev,
                             expert_offsets_dev, n_experts, n_tokens, nullptr,
                             0, cuda_stream, table_dev, rowmap_dev, out_batch,
                             eb, ebn, layer, true, true);
}

int ei_async_next_ready(EiSource *s, uint64_t batch_id, void *cuda_stream,
                        int *stage0, int *n_stages, char *eb, size_t ebn) {
    if (!s || batch_id == 0 || !stage0 || !n_stages) return EI_ERR_INVALID;
    AsyncBatch *b = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        auto it = s->async_batches.find(batch_id);
        if (it == s->async_batches.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown async batch %llu",
                         s->label.c_str(), (unsigned long long)batch_id);
            return EI_ERR_INVALID;
        }
        b = it->second;
    }
    ReadyBatch rb;
    {
        std::unique_lock<std::mutex> lk(b->mu);
        b->cv.wait(lk, [&] {
            return b->failed || !b->ready_batches.empty() || b->batch_done;
        });
        if (b->failed) {
            if (eb && ebn) snprintf(eb, ebn, "%s", b->err.c_str());
            return b->err_code;
        }
        if (b->ready_batches.empty()) return 0;
        rb = b->ready_batches.front();
        b->ready_batches.pop_front();
    }
    if (cudaStreamWaitEvent((cudaStream_t)cuda_stream, rb.ev, 0) !=
        cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: ready stream wait: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        return EI_ERR_CUDA;
    }
    *stage0 = rb.stage0;
    *n_stages = rb.n_stages;
    return 1;
}

int ei_async_active_count(EiSource *s, uint64_t batch_id, int *n_active,
                          char *eb, size_t ebn) {
    if (!s || batch_id == 0 || !n_active) return EI_ERR_INVALID;
    AsyncBatch *b = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        auto it = s->async_batches.find(batch_id);
        if (it == s->async_batches.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown async batch %llu",
                         s->label.c_str(), (unsigned long long)batch_id);
            return EI_ERR_INVALID;
        }
        b = it->second;
    }
    {
        std::unique_lock<std::mutex> lk(b->mu);
        b->cv.wait(lk, [&] { return b->ready_flag; });
        if (b->failed) {
            if (eb && ebn) snprintf(eb, ebn, "%s", b->err.c_str());
            return b->err_code;
        }
    }
    *n_active = b->n_active;
    return EI_OK;
}

int ei_async_wait_stream(EiSource *s, uint64_t batch_id, void *cuda_stream,
                         int *n_active_out, char *eb, size_t ebn) {
    if (!s || batch_id == 0) return EI_ERR_INVALID;
    AsyncBatch *b = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        auto it = s->async_batches.find(batch_id);
        if (it == s->async_batches.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown async batch %llu",
                         s->label.c_str(), (unsigned long long)batch_id);
            return EI_ERR_INVALID;
        }
        b = it->second;
    }
    {
        std::unique_lock<std::mutex> lk(b->mu);
        b->cv.wait(lk, [&] { return b->ready_flag; });
        if (b->failed) {
            if (eb && ebn) snprintf(eb, ebn, "%s", b->err.c_str());
            return b->err_code;
        }
    }
    if (cudaStreamWaitEvent((cudaStream_t)cuda_stream, b->ready, 0) !=
        cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: async stream wait: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        return EI_ERR_CUDA;
    }
    if (n_active_out) *n_active_out = b->n_active;
    return EI_OK;
}

int ei_async_release(EiSource *s, uint64_t batch_id, void *cuda_stream,
                     char *eb, size_t ebn) {
    if (!s || batch_id == 0) return EI_ERR_INVALID;
    AsyncBatch *b = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        auto it = s->async_batches.find(batch_id);
        if (it == s->async_batches.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown async batch %llu",
                         s->label.c_str(), (unsigned long long)batch_id);
            return EI_ERR_INVALID;
        }
        b = it->second;
    }
    {
        std::unique_lock<std::mutex> lk(b->mu);
        b->cv.wait(lk, [&] { return b->ready_flag; });
    }
    if (!b->failed && b->ready &&
        cudaStreamWaitEvent((cudaStream_t)cuda_stream, b->ready, 0) !=
            cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: deferred stream wait: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        return EI_ERR_CUDA;
    }
    DeferredSlabs *g = new DeferredSlabs();
    if (cudaEventCreateWithFlags(&g->ev, cudaEventDisableTiming) != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: deferred event: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        delete g;
        return EI_ERR_CUDA;
    }
    if (cudaEventRecord(g->ev, (cudaStream_t)cuda_stream) != cudaSuccess) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: deferred event record: %s",
                     s->label.c_str(), cudaGetErrorString(cudaGetLastError()));
        cudaEventDestroy(g->ev);
        delete g;
        return EI_ERR_CUDA;
    }
    {
        std::lock_guard<std::mutex> lk(s->mu);
        for (uint64_t h : b->handles) {
            auto it = s->chunks.find(h);
            if (it == s->chunks.end()) continue;
            Chunk *c = it->second;
            if (c->slab) (c->is_gpu ? g->gpu : g->cpu).push_back(c->slab);
            if (c->ev) g->chunk_ev.push_back(c->ev);
            delete c;
            s->chunks.erase(it);
        }
    }
    if (!g->gpu.empty() || !g->cpu.empty() || !g->chunk_ev.empty()) {
        std::lock_guard<std::mutex> lk(s->defer_mu);
        s->deferred.push_back(g);
    } else {
        cudaEventDestroy(g->ev);
        delete g;
    }
    if (b->ready) {
        cudaEventDestroy(b->ready);
        b->ready = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(s->async_mu);
        s->async_batches.erase(batch_id);
    }
    delete b;
    return EI_OK;
}

int ei_csr_census(EiSource *s, const uint32_t *key_ids, int n_keys,
                  uint64_t *rows_out, int cap, char *eb, size_t ebn) {
    if (!s || !key_ids || n_keys <= 0 || !rows_out || cap <= 0)
        return EI_ERR_INVALID;
    const size_t count = (size_t)std::min<uint64_t>(
        s->census_seq, (uint64_t)EiSource::kCensusSlots);
    const uint64_t base = s->census_seq - count;
    const CensusRecord *match = nullptr;
    for (size_t i = 0; i < count; i++) {
        uint64_t seq = base + i;
        size_t slot = (size_t)(seq % (uint64_t)EiSource::kCensusSlots);
        const CensusRecord &rec = s->census_records[slot];
        if (rec.seq != seq || rec.n_keys != (uint32_t)n_keys) continue;
        bool eq = true;
        for (int k = 0; k < n_keys; k++)
            if (s->census_keys[(size_t)rec.key_off + (size_t)k] != key_ids[k]) {
                eq = false;
                break;
            }
        if (eq) match = &rec;
    }
    if (!match) return -1;
    int n = (int)std::min<size_t>((size_t)cap, match->n_rows);
    for (int i = 0; i < n; i++)
        rows_out[i] = s->census_rows[(size_t)match->row_off + (size_t)i];
    return (int)match->n_rows;
}

int ei_wait(EiSource *s, uint64_t handle, char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    Chunk *c = nullptr;
    {
        std::lock_guard<std::mutex> lk(s->mu);
        auto it = s->chunks.find(handle);
        if (it == s->chunks.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: unknown handle %llu",
                         s->label.c_str(), (unsigned long long)handle);
            return EI_ERR_INVALID;
        }
        c = it->second;
        if (c->failed) {
            if (eb && ebn) snprintf(eb, ebn, "%s", c->err.c_str());
            return c->err_code;
        }
    }
    if (c->is_gpu && !c->ev_done) {
        if (!c->ev) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: handle has no DMA event",
                         s->label.c_str());
            return EI_ERR_CUDA;
        }
        cudaError_t e = cudaEventSynchronize(c->ev);  /* lock-free: single
                                                        consumer per handle */
        if (e != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: cudaEventSynchronize: %s",
                         s->label.c_str(), cudaGetErrorString(e));
            return EI_ERR_CUDA;
        }
        std::lock_guard<std::mutex> lk(s->mu);
        c->ev_done = true;
    }
    return EI_OK;
}

int ei_finish(EiSource *s, const uint64_t *handles, int n_handles, char *eb,
              size_t ebn) {
    if (!s || (n_handles > 0 && !handles)) return EI_ERR_INVALID;
    s->stats.finish_calls++;
    EiPhaseTimer dbg_total(s->stats.finish_total);
    std::vector<Chunk *> cs;
    cs.reserve((size_t)(n_handles > 0 ? n_handles : 0));
    {
        std::lock_guard<std::mutex> lk(s->mu);
        for (int i = 0; i < n_handles; i++) {
            auto it = s->chunks.find(handles[i]);
            if (it == s->chunks.end()) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: %s: unknown handle %llu",
                             s->label.c_str(),
                             (unsigned long long)handles[i]);
                return EI_ERR_INVALID;
            }
            Chunk *c = it->second;
            if (c->failed) {
                if (eb && ebn) snprintf(eb, ebn, "%s", c->err.c_str());
                return c->err_code;
            }
            cs.push_back(c);
        }
    }
    std::map<cudaStream_t, Chunk *> latest;
    for (Chunk *c : cs) {
        if (!c->is_gpu || c->ev_done) continue;
        if (!c->ev) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: handle has no DMA event",
                         s->label.c_str());
            return EI_ERR_CUDA;
        }
        auto it = latest.find(c->stream);
        if (it == latest.end() || c->dma_seq > it->second->dma_seq) {
            latest[c->stream] = c;
        }
    }
    for (auto &kv : latest) {
        cudaError_t e = cudaEventSynchronize(kv.second->ev);
        if (e != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: cudaEventSynchronize: %s",
                         s->label.c_str(), cudaGetErrorString(e));
            return EI_ERR_CUDA;
        }
    }
    if (!latest.empty()) {
        std::lock_guard<std::mutex> lk(s->mu);
        for (Chunk *c : cs)
            if (c->is_gpu && c->ev && !c->ev_done) c->ev_done = true;
    }
    return EI_OK;
}

int ei_release(EiSource *s, uint64_t handle, char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    std::lock_guard<std::mutex> lk(s->mu);
    auto it = s->chunks.find(handle);
    if (it == s->chunks.end()) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: unknown handle %llu",
                     s->label.c_str(), (unsigned long long)handle);
        return EI_ERR_INVALID;
    }
    Chunk *c = it->second;
    if (c->is_gpu && c->ev && !c->ev_done) {
        /* Free-list reuse must not race the in-flight H2D copy: block
         * until this chunk's DMA completes. A front-end tensor deleter
         * may land here without an explicit ei_wait. */
        cudaError_t e = cudaEventSynchronize(c->ev);
        if (e != cudaSuccess) {
            fprintf(stderr, "expert_io: %s: ei_release event sync: %s\n",
                    s->label.c_str(), cudaGetErrorString(e));
            c->failed = true;
            c->err_code = EI_ERR_CUDA;
        } else {
            c->ev_done = true;
        }
    }
    if (c->slab) slab_give(s, c->slab, c->is_gpu);  /* resident chunks own no slab */
    if (c->ev) {
        s->ev_free.push_back(c->ev);
        c->ev = nullptr;
    }
    delete c;
    s->chunks.erase(it);
    return EI_OK;
}

int ei_handle_info(EiSource *s, uint64_t handle, void **host_ptr,
                   void **dev_ptr, int *is_gpu, const EiEntry **entries,
                   int *n_entries, char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    std::lock_guard<std::mutex> lk(s->mu);
    auto it = s->chunks.find(handle);
    if (it == s->chunks.end()) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: unknown handle %llu",
                     s->label.c_str(), (unsigned long long)handle);
        return EI_ERR_INVALID;
    }
    Chunk *c = it->second;
    if (host_ptr) *host_ptr = c->slab ? c->slab->host : nullptr;
    if (dev_ptr) *dev_ptr = c->slab ? c->slab->dev : nullptr;
    if (is_gpu) *is_gpu = c->is_gpu ? 1 : 0;
    if (entries) *entries = c->entries.data();
    if (n_entries) *n_entries = (int)c->entries.size();
    return EI_OK;
}

const char *ei_backend_name(EiSource *s) {
    if (!s) return "none";
    if (s->backend == EI_BACKEND_URING) return "uring";
    if (s->backend == EI_BACKEND_CUFILE) return "cufile";
    return "preadv-pool";
}

int ei_get_stats(EiSource *s, EiStats *out) {
    if (!s || !out) return EI_ERR_INVALID;
    *out = s->stats;
    return EI_OK;
}

int ei_reset_stats(EiSource *s) {
    if (!s) return EI_ERR_INVALID;
    s->stats = EiStats{};
    return EI_OK;
}

int ei_residency_set(EiSource *s, uint32_t key_id, uint64_t row, int tier,
                     void *host_buf, void *dev_buf, uint64_t len, char *eb,
                     size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    if (tier != 1 && tier != 2) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: residency tier must be 1 (gpu) or "
                     "2 (cpu)",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    if ((tier == 1 && !dev_buf) || (tier == 2 && !host_buf)) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: residency row %llu tier %d needs %s",
                     s->label.c_str(), (unsigned long long)row, tier,
                     tier == 1 ? "dev_buf" : "host_buf");
        return EI_ERR_INVALID;
    }
    auto it = s->key_index.find(key_id);
    if (it == s->key_index.end()) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: unknown key_id %u",
                     s->label.c_str(), key_id);
        return EI_ERR_INVALID;
    }
    const EiKeySpec &ks = s->keys[it->second];
    if (row >= ks.n_rows) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: residency row %llu out of range [0,%llu) "
                     "for key %s",
                     s->label.c_str(), (unsigned long long)row,
                     (unsigned long long)ks.n_rows, ename(s, key_id).c_str());
        return EI_ERR_INVALID;
    }
    EiKeyResidency &kr = s->residency[key_id];
    kr.slots[row] = ResidentSlot{tier, host_buf, dev_buf, len};
    return EI_OK;
}

int ei_residency_get(EiSource *s, uint32_t key_id, uint64_t row,
                     EiResidentSlot *out, char *eb, size_t ebn) {
    if (!s || !out) return EI_ERR_INVALID;
    out->tier = 0;
    out->host_buf = nullptr;
    out->dev_buf = nullptr;
    out->len = 0;
    auto kit = s->residency.find(key_id);
    if (kit == s->residency.end()) return EI_OK;
    auto sit = kit->second.slots.find(row);
    if (sit == kit->second.slots.end()) return EI_OK;
    out->tier = sit->second.tier;
    out->host_buf = sit->second.host_buf;
    out->dev_buf = sit->second.dev_buf;
    out->len = sit->second.len;
    return EI_OK;
}

int ei_residency_clear(EiSource *s, char *eb, size_t ebn) {
    if (!s) return EI_ERR_INVALID;
    for (auto &pl : s->pool_list) free_pool_arenas(pl);
    s->residency.clear();
    s->pool_list.clear();
    s->pool_index.clear();
    return EI_OK;
}

int ei_set_census(EiSource *s, int on) {
    if (!s) return EI_ERR_INVALID;
    s->census_on = on != 0;
    if (!on) return EI_OK;
    size_t max_rows = 1;
    for (const EiKeySpec &ks : s->keys)
        max_rows = std::max<size_t>(max_rows, (size_t)ks.n_rows);
    const size_t max_keys = std::max<size_t>(1, s->keys.size());
    s->census_keys_per_slot = max_keys;
    s->census_rows_per_slot = max_rows;
    s->census_records.assign(EiSource::kCensusSlots, CensusRecord{});
    s->census_keys.resize(EiSource::kCensusSlots * max_keys);
    s->census_rows.resize(EiSource::kCensusSlots * max_rows);
    s->census_seq = 0;
    return EI_OK;
}

int ei_census_count(EiSource *s) {
    if (!s) return 0;
    return (int)std::min<uint64_t>(s->census_seq,
                                   (uint64_t)EiSource::kCensusSlots);
}

int ei_set_debug_max_active(EiSource *s, int max_active) {
    if (!s || max_active < 0) return EI_ERR_INVALID;
    s->debug_max_active = max_active;
    return EI_OK;
}

int ei_census_get(EiSource *s, int idx, uint32_t *keys, int max_keys,
                  int *n_keys, uint64_t *rows, int max_rows, int *n_rows,
                  char *eb, size_t ebn) {
    const size_t count = s ? (size_t)ei_census_count(s) : 0;
    if (!s || idx < 0 || (size_t)idx >= count || !n_keys || !n_rows) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: bad census index",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    const uint64_t base = s->census_seq - count;
    const uint64_t seq = base + (uint64_t)idx;
    const size_t slot = (size_t)(seq % (uint64_t)EiSource::kCensusSlots);
    const CensusRecord &rec = s->census_records[slot];
    if (rec.seq != seq) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: census slot mismatch",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    *n_keys = (int)rec.n_keys;
    *n_rows = (int)rec.n_rows;
    if (max_keys > 0 && keys) {
        int nk = std::min((int)rec.n_keys, max_keys);
        for (int i = 0; i < nk; i++)
            keys[i] = s->census_keys[(size_t)rec.key_off + (size_t)i];
    }
    if (max_rows > 0 && rows) {
        int nr = std::min((int)rec.n_rows, max_rows);
        for (int i = 0; i < nr; i++)
            rows[i] = s->census_rows[(size_t)rec.row_off + (size_t)i];
    }
    return EI_OK;
}

int ei_pool_attach(EiSource *s, const uint32_t *key_ids, int n_keys,
                   const uint64_t *field_off, uint64_t slot_bytes,
                   uint64_t gpu_budget, uint64_t cpu_budget,
                   int64_t *out_handle, char *eb, size_t ebn) {
    if (!s || n_keys <= 0 || !key_ids || !field_off || slot_bytes == 0 ||
        (gpu_budget + cpu_budget) == 0 || !out_handle) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: ei_pool_attach: bad arguments",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    if ((gpu_budget > 0 && slot_bytes > std::numeric_limits<size_t>::max() /
                                         gpu_budget) ||
        (cpu_budget > 0 && slot_bytes > std::numeric_limits<size_t>::max() /
                                         cpu_budget)) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: ei_pool_attach: arena size overflow",
                     s->label.c_str());
        return EI_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lk(s->mu);
    EiPool pl;
    for (int i = 0; i < n_keys; i++) {
        for (int j = 0; j < i; j++) {
            if (key_ids[j] == key_ids[i]) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: pool attach: duplicate key_id %u",
                             s->label.c_str(), key_ids[i]);
                return EI_ERR_INVALID;
            }
        }
        auto it = s->key_index.find(key_ids[i]);
        if (it == s->key_index.end()) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: pool attach: unknown key_id "
                                  "%u",
                         s->label.c_str(), key_ids[i]);
            return EI_ERR_INVALID;
        }
        if (s->pool_index.count(key_ids[i])) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: pool attach: key %s already attached "
                         "to a pool",
                         s->label.c_str(), ename(s, key_ids[i]).c_str());
            return EI_ERR_INVALID;
        }
        const uint64_t rb = s->keys[it->second].row_bytes;
        if (field_off[i] > slot_bytes || slot_bytes - field_off[i] < rb) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: pool attach: key %s field_off %llu + "
                         "row_bytes %llu exceeds slot_bytes %llu",
                         s->label.c_str(), ename(s, key_ids[i]).c_str(),
                         (unsigned long long)field_off[i],
                         (unsigned long long)rb,
                         (unsigned long long)slot_bytes);
            return EI_ERR_INVALID;
        }
        pl.key_ids.push_back(key_ids[i]);
        pl.field_off.push_back(field_off[i]);
    }
    pl.slot_bytes = slot_bytes;
    pl.gpu_budget = gpu_budget;
    pl.cpu_budget = cpu_budget;
    if (gpu_budget > 0) {
        const size_t bytes = (size_t)slot_bytes * (size_t)gpu_budget;
        cudaError_t ce = cudaMalloc(&pl.gpu, bytes);
        if (ce != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: pool gpu arena %.2f GiB: %s",
                         s->label.c_str(), (double)bytes / (1024.0 * 1024.0 * 1024.0),
                         cudaGetErrorString(ce));
            return EI_ERR_CUDA;
        }
    }
    if (cpu_budget > 0) {
        const size_t bytes = (size_t)slot_bytes * (size_t)cpu_budget;
        cudaError_t ce = cudaHostAlloc(&pl.cpu, bytes, cudaHostAllocDefault);
        if (ce != cudaSuccess) {
            free_pool_arenas(pl);
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: pool cpu arena %.2f GiB: %s",
                         s->label.c_str(), (double)bytes / (1024.0 * 1024.0 * 1024.0),
                         cudaGetErrorString(ce));
            return EI_ERR_CUDA;
        }
    }
    size_t idx = s->pool_list.size();
    s->pool_list.push_back(std::move(pl));
    for (uint32_t kid : s->pool_list[idx].key_ids)
        s->pool_index[kid] = idx;
    *out_handle = (int64_t)(idx + 1);
    return EI_OK;
}

int ei_pool_prefill(EiSource *s, int64_t pool_handle,
                    const uint64_t *rows, int n_rows, int tier, char *eb,
                    size_t ebn) {
    if (!s || tier < 1 || tier > 2 || n_rows < 0 ||
        (n_rows > 0 && !rows)) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: ei_pool_prefill: bad arguments",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    EiPool *pl = pool_by_handle(s, pool_handle);
    if (!pl) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: pool prefill: no pool for handle %lld",
                     s->label.c_str(), (long long)pool_handle);
        return EI_ERR_INVALID;
    }
    const uint32_t *key_ids = pl->key_ids.data();
    const int n_keys = (int)pl->key_ids.size();
    std::vector<uint64_t> rset;
    for (int i = 0; i < n_rows; i++) rset.push_back(rows[i]);
    std::sort(rset.begin(), rset.end());
    rset.erase(std::unique(rset.begin(), rset.end()), rset.end());
    if (rset.empty()) return 0;
    uint64_t budget = tier == 1 ? pl->gpu_budget : pl->cpu_budget;
    uint64_t used0 = tier == 1 ? pl->gpu_used : pl->cpu_used;
    for (uint64_t r : rset) {
        for (int i = 0; i < n_keys; i++) {
            const EiKeySpec &ks = s->keys[s->key_index[key_ids[i]]];
            if (r >= ks.n_rows) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: pool prefill row %llu out of "
                             "range [0,%llu) for key %s",
                             s->label.c_str(), (unsigned long long)r,
                             (unsigned long long)ks.n_rows,
                             ename(s, key_ids[i]).c_str());
                return EI_ERR_INVALID;
            }
            auto kit = s->residency.find(key_ids[i]);
            if (kit != s->residency.end() && kit->second.slots.count(r)) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: pool prefill row %llu already "
                             "resident (key %s) -- pools are non-overlapping",
                             s->label.c_str(), (unsigned long long)r,
                             ename(s, key_ids[i]).c_str());
                return EI_ERR_INVALID;
            }
        }
    }
    if (used0 + rset.size() > budget) {
        if (eb && ebn)
            snprintf(eb, ebn,
                     "expert_io: %s: pool tier %d budget overflow: %llu held "
                     "+ %zu new > budget %llu",
                     s->label.c_str(), tier, (unsigned long long)used0,
                     rset.size(), (unsigned long long)budget);
        return EI_ERR_INVALID;
    }
    /* one batched cpu-target fault reads every row from the fd (the pool
     * admission path is gpu-target only, so nothing sticks yet); then each
     * entry lands in its arena slot and is marked. */
    uint64_t handles[1024];
    int nh = 0;
    int rc = fault_expanded(s, key_ids, n_keys, rset.data(),
                            (int)rset.size(), false, nullptr, handles, 1024,
                            &nh, eb, ebn);
    if (rc != EI_OK) return rc;
    for (int i = 0; i < nh; i++) {
        Chunk *c = nullptr;
        {
            std::lock_guard<std::mutex> lk(s->mu);
            auto it = s->chunks.find(handles[i]);
            if (it != s->chunks.end()) c = it->second;
        }
        if (!c) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: pool prefill: lost handle %llu",
                         s->label.c_str(), (unsigned long long)handles[i]);
            rc = EI_ERR_INVALID;
            break;
        }
        for (auto &e : c->entries) {
            auto rp = std::lower_bound(rset.begin(), rset.end(), e.row);
            uint64_t slot = used0 + (rp - rset.begin());
            int fpos = pool_field(*pl, e.key_id);
            char *dst = (char *)(tier == 1 ? pl->gpu : pl->cpu) +
                        slot * pl->slot_bytes + pl->field_off[fpos];
            if (tier == 2) {
                memcpy(dst, (char *)c->slab->host + e.offset_in_slab,
                       e.length);
            } else {
                cudaError_t ce = cudaMemcpy(
                    dst, (char *)c->slab->host + e.offset_in_slab, e.length,
                    cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    if (eb && ebn)
                        snprintf(eb, ebn,
                                 "expert_io: %s: pool prefill H2D row %llu: %s",
                                 s->label.c_str(),
                                 (unsigned long long)e.row,
                                 cudaGetErrorString(ce));
                    rc = EI_ERR_CUDA;
                    break;
                }
            }
            mark_resident(s, e.key_id, e.row, tier, dst, e.length);
        }
        if (rc != EI_OK) break;
    }
    char e2[256];
    for (int i = 0; i < nh; i++)
        if (ei_release(s, handles[i], e2, sizeof(e2)) != EI_OK)
            fprintf(stderr, "expert_io: %s: pool prefill release: %s\n",
                    s->label.c_str(), e2);
    if (rc != EI_OK) return rc;
    if (tier == 1) {
        pl->gpu_used += rset.size();
        pl->gpu_rows.insert(pl->gpu_rows.end(), rset.begin(), rset.end());
    } else {
        pl->cpu_used += rset.size();
        pl->cpu_rows.insert(pl->cpu_rows.end(), rset.begin(), rset.end());
    }
    return (int)rset.size();
}

int ei_pool_rows(EiSource *s, int64_t pool_handle, int tier,
                 uint64_t *rows_out, int cap, char *eb, size_t ebn) {
    if (!s || tier < 1 || tier > 2 || !rows_out || cap <= 0) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: ei_pool_rows: bad arguments",
                     s ? s->label.c_str() : "none");
        return EI_ERR_INVALID;
    }
    EiPool *pl = pool_by_handle(s, pool_handle);
    if (!pl) return -1;
    const std::vector<uint64_t> &v = tier == 1 ? pl->gpu_rows : pl->cpu_rows;
    int n = (int)std::min((size_t)cap, v.size());
    for (int i = 0; i < n; i++) rows_out[i] = v[i];
    return (int)v.size();
}

int ei_handle_entry_addrs(EiSource *s, uint64_t handle,
                          const uint64_t **addrs, int *n, char *eb,
                          size_t ebn) {
    if (!s || !addrs || !n) return EI_ERR_INVALID;
    std::lock_guard<std::mutex> lk(s->mu);
    auto it = s->chunks.find(handle);
    if (it == s->chunks.end()) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: %s: unknown handle %llu",
                     s->label.c_str(), (unsigned long long)handle);
        return EI_ERR_INVALID;
    }
    Chunk *c = it->second;
    if (c->entry_addrs.empty()) {
        *addrs = nullptr;
        *n = 0;
        return EI_OK;  /* pool chunk: address via ei_handle_info base + offset */
    }
    *addrs = c->entry_addrs.data();
    *n = (int)c->entry_addrs.size();
    return EI_OK;
}

}  /* extern "C" */
