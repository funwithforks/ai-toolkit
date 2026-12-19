#include "expert_io_cufile.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <cuda_runtime_api.h>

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

#if EI_HAVE_CUFILE
struct EiCufileSource {
    std::string label;
    void *lib = nullptr;
    CUfileHandle_t fh = nullptr;
    int fd = -1;
    CUfileError_t (*driver_open)(void) = nullptr;
    CUfileError_t (*driver_close)(void) = nullptr;
    CUfileError_t (*handle_register)(CUfileHandle_t *, CUfileDescr_t *) = nullptr;
    void (*handle_deregister)(CUfileHandle_t) = nullptr;
    CUfileError_t (*buf_register)(const void *, size_t, int) = nullptr;
    CUfileError_t (*buf_deregister)(const void *) = nullptr;
    CUfileError_t (*driver_get_properties)(CUfileDrvProps_t *) = nullptr;
    CUfileError_t (*driver_get_p2p_flags)(CUfileDriverStatusFlags_t,
                                          CUfileP2PFlags_t *) = nullptr;
    CUfileError_t (*get_param_size)(CUFileSizeTConfigParameter_t, size_t *) =
        nullptr;
    CUfileError_t (*read_async)(CUfileHandle_t, void *, size_t *, off_t *,
                                off_t *, ssize_t *, CUstream) = nullptr;
    CUfileError_t (*stream_register)(CUstream, unsigned) = nullptr;
    CUfileError_t (*stream_deregister)(CUstream) = nullptr;
    std::mutex stream_mu;
    std::vector<CUstream> owned_streams;
    size_t next_stream = 0;
    size_t max_direct_io_kb = 0;
    CUfileError_t (*set_param_bool)(CUFileBoolConfigParameter_t, bool) = nullptr;
    CUfileDrvProps_t props{};
    bool props_ok = false;
};

static std::mutex g_cf_mu;
static int g_cf_refs = 0;

static void *open_cufile_library() {
    const char *cuda_home = getenv("CUDA_HOME");
    if (!cuda_home || !*cuda_home) cuda_home = getenv("CUDA_PATH");
    if (cuda_home && *cuda_home) {
        std::string path = std::string(cuda_home) +
                           "/lib64/libcufile.so.0";
        void *lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (lib) return lib;
    }
    void *lib = dlopen("/usr/local/cuda/lib64/libcufile.so.0",
                       RTLD_NOW | RTLD_LOCAL);
    if (lib) return lib;
    return dlopen("libcufile.so.0", RTLD_NOW | RTLD_LOCAL);
}

static bool cufile_load_api(EiCufileSource *s, char *eb, size_t ebn) {
    s->lib = open_cufile_library();
    if (!s->lib) {
        const char *de = dlerror();
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: libcufile.so.0: %s",
                     de ? de : "dlopen failed");
        return false;
    }
#define CF_LOAD(field, sym)                                                 \
    s->field = reinterpret_cast<decltype(s->field)>(dlsym(s->lib, sym));    \
    if (!s->field) {                                                        \
        if (eb && ebn)                                                      \
            snprintf(eb, ebn, "expert_io: cuFile symbol %s missing", sym);  \
        dlclose(s->lib);                                                    \
        s->lib = nullptr;                                                   \
        return false;                                                       \
    }
    CF_LOAD(driver_open, "cuFileDriverOpen");
    CF_LOAD(driver_close, "cuFileDriverClose_v2");
    CF_LOAD(handle_register, "cuFileHandleRegister");
    CF_LOAD(handle_deregister, "cuFileHandleDeregister");
    CF_LOAD(buf_register, "cuFileBufRegister");
    CF_LOAD(buf_deregister, "cuFileBufDeregister");
    CF_LOAD(driver_get_properties, "cuFileDriverGetProperties");
    CF_LOAD(set_param_bool, "cuFileSetParameterBool");
    CF_LOAD(get_param_size, "cuFileGetParameterSizeT");
    CF_LOAD(read_async, "cuFileReadAsync");
    CF_LOAD(stream_register, "cuFileStreamRegister");
    CF_LOAD(stream_deregister, "cuFileStreamDeregister");
#undef CF_LOAD
    s->driver_get_p2p_flags = reinterpret_cast<decltype(s->driver_get_p2p_flags)>(
        dlsym(s->lib, "cuFileDriverGetP2PFlags"));
    return true;
}

bool ei_cufile_open(int fd, const char *label, EiCufileSource **out, char *eb,
                    size_t ebn) {
    if (fd < 0 || !out) {
        if (eb && ebn) snprintf(eb, ebn, "expert_io: cuFile: bad arguments");
        return false;
    }
    EiCufileSource *s = new EiCufileSource();
    s->label = label ? label : "source";
    if (!cufile_load_api(s, eb, ebn)) {
        delete s;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(g_cf_mu);
        if (g_cf_refs == 0) {
            CUfileError_t pe = s->set_param_bool(
                CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE, false);
            if (pe.err != CU_FILE_SUCCESS) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: cannot disable cuFile compat mode: %s",
                             cufileop_status_error(pe.err));
                dlclose(s->lib);
                delete s;
                return false;
            }
            pe = s->set_param_bool(CUFILE_PARAM_USE_PCIP2PDMA, true);
            if (pe.err != CU_FILE_SUCCESS) {
                if (eb && ebn)
                    snprintf(eb, ebn, "expert_io: cannot enable cuFile P2PDMA: %s",
                             cufileop_status_error(pe.err));
                dlclose(s->lib);
                delete s;
                return false;
            }
        }
        CUfileError_t ce = s->driver_open();
        if (ce.err != CU_FILE_SUCCESS &&
            ce.err != CU_FILE_DRIVER_ALREADY_OPEN) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: cuFileDriverOpen: %s",
                         cufileop_status_error(ce.err));
            dlclose(s->lib);
            delete s;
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
        ei_cufile_close(s);
        return false;
    }
    path[n] = '\0';
    s->fd = open(path, O_RDONLY | O_DIRECT);
    if (s->fd < 0) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFile O_DIRECT open %s: %s", path,
                     strerror(errno));
        ei_cufile_close(s);
        return false;
    }
    CUfileDescr_t descr{};
    descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    descr.handle.fd = s->fd;
    CUfileError_t ce = s->handle_register(&s->fh, &descr);
    if (ce.err != CU_FILE_SUCCESS) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFileHandleRegister: %s",
                     cufileop_status_error(ce.err));
        ei_cufile_close(s);
        return false;
    }
    if (s->driver_get_properties &&
        s->driver_get_properties(&s->props).err == CU_FILE_SUCCESS)
        s->props_ok = true;
    size_t max_kb = 0;
    if (s->get_param_size &&
        s->get_param_size(CUFILE_PARAM_PROPERTIES_MAX_DIRECT_IO_SIZE_KB,
                          &max_kb).err == CU_FILE_SUCCESS &&
        max_kb > 0)
        s->max_direct_io_kb = max_kb;
    else if (s->props_ok && s->props.nvfs.max_direct_io_size > 0)
        s->max_direct_io_kb = s->props.nvfs.max_direct_io_size;
    *out = s;
    return true;
}

void ei_cufile_close(EiCufileSource *s) {
    if (!s) return;
    {
        std::vector<CUstream> streams;
        {
            std::lock_guard<std::mutex> lk(s->stream_mu);
            streams.swap(s->owned_streams);
        }
        for (CUstream stream : streams) {
            (void)cudaStreamSynchronize((cudaStream_t)stream);
            if (s->stream_deregister) (void)s->stream_deregister(stream);
            (void)cudaStreamDestroy((cudaStream_t)stream);
        }
    }
    if (s->fh && s->handle_deregister) {
        s->handle_deregister(s->fh);
        s->fh = nullptr;
    }
    if (s->fd >= 0 && s->lib) {
        close(s->fd);
        s->fd = -1;
    }
    bool close_driver = false;
    if (s->lib) {
        CUfileError_t (*driver_close)(void) = s->driver_close;
        {
            std::lock_guard<std::mutex> lk(g_cf_mu);
            if (g_cf_refs > 0) g_cf_refs--;
            close_driver = (g_cf_refs == 0);
        }
        if (close_driver && driver_close) driver_close();
        dlclose(s->lib);
        s->lib = nullptr;
    }
    delete s;
}

bool ei_cufile_register_buffer(EiCufileSource *s, void *dev, size_t bytes,
                               char *eb, size_t ebn) {
    if (!s || !s->buf_register) return false;
    CUfileError_t ce = s->buf_register(dev, bytes, 0);
    if (ce.err != CU_FILE_SUCCESS) {
        if (eb && ebn)
            snprintf(eb, ebn, "expert_io: cuFileBufRegister %zu B: %s", bytes,
                     cufileop_status_error(ce.err));
        return false;
    }
    return true;
}

void ei_cufile_deregister_buffer(EiCufileSource *s, void *dev) {
    if (s && s->buf_deregister && dev) (void)s->buf_deregister(dev);
}

static bool ensure_streams(EiCufileSource *s, char *eb, size_t ebn) {
    std::lock_guard<std::mutex> lk(s->stream_mu);
    if (!s->owned_streams.empty()) return true;
    static constexpr size_t kStreams = 8;
    const unsigned flags =
        CU_FILE_STREAM_FIXED_BUF_OFFSET |
        CU_FILE_STREAM_FIXED_FILE_OFFSET |
        CU_FILE_STREAM_FIXED_FILE_SIZE |
        CU_FILE_STREAM_PAGE_ALIGNED_INPUTS;
    std::vector<CUstream> created;
    created.reserve(kStreams);
    for (size_t i = 0; i < kStreams; i++) {
        cudaStream_t cs = nullptr;
        cudaError_t ce =
            cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
        if (ce != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: cuFile stream create: %s",
                         s->label.c_str(), cudaGetErrorString(ce));
            for (CUstream st : created) {
                if (s->stream_deregister) (void)s->stream_deregister(st);
                (void)cudaStreamDestroy((cudaStream_t)st);
            }
            return false;
        }
        CUfileError_t fe = s->stream_register((CUstream)cs, flags);
        if (fe.err != CU_FILE_SUCCESS) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: cuFileStreamRegister: %s",
                         s->label.c_str(), cufileop_status_error(fe.err));
            (void)cudaStreamDestroy(cs);
            for (CUstream st : created) {
                if (s->stream_deregister) (void)s->stream_deregister(st);
                (void)cudaStreamDestroy((cudaStream_t)st);
            }
            return false;
        }
        created.push_back((CUstream)cs);
    }
    s->owned_streams = std::move(created);
    return true;
}

bool ei_cufile_sync(EiCufileSource *s, char *eb, size_t ebn) {
    if (!s) return true;
    std::vector<CUstream> streams;
    {
        std::lock_guard<std::mutex> lk(s->stream_mu);
        streams = s->owned_streams;
    }
    for (CUstream stream : streams) {
        cudaError_t ce = cudaStreamSynchronize((cudaStream_t)stream);
        if (ce != cudaSuccess) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: %s: cuFile stream sync: %s",
                         s->label.c_str(), cudaGetErrorString(ce));
            return false;
        }
    }
    return true;
}

void ei_cufile_print_props(EiCufileSource *s, const char *label) {
    if (!s || !s->props_ok) return;
    const CUfileDrvProps_t &pr = s->props;
    printf("[expert_io] %s: cufile props nvfs=%u.%u dstatus=0x%x "
           "dcontrol=0x%x fflags=0x%x max_direct_io=%zu poll_thresh=%zu "
           "max_batch_io_size=%u max_batch_timeout_ms=%u max_dev_cache=%u "
           "per_buf_cache=%u max_dev_pinned=%u\n",
           label ? label : s->label.c_str(), pr.nvfs.major_version,
           pr.nvfs.minor_version, pr.nvfs.dstatusflags, pr.nvfs.dcontrolflags,
           pr.fflags, pr.nvfs.max_direct_io_size, pr.nvfs.poll_thresh_size,
           pr.max_batch_io_size, pr.max_batch_io_timeout_msecs,
           pr.max_device_cache_size, pr.per_buffer_cache_size,
           pr.max_device_pinned_mem_size);
    printf("[expert_io] %s: cufile max_direct_io_kb=%zu\n",
           label ? label : s->label.c_str(), s->max_direct_io_kb);
    if (s->driver_get_p2p_flags) {
        CUfileP2PFlags_t flags = static_cast<CUfileP2PFlags_t>(0);
        CUfileError_t pe =
            s->driver_get_p2p_flags(CU_FILE_NVME_SUPPORTED, &flags);
        printf("[expert_io] %s: cufile p2p nvme err=%d flags=0x%x\n",
               label ? label : s->label.c_str(), (int)pe.err,
               (unsigned)flags);
    }
    fflush(stdout);
}

bool ei_cufile_key_aligned(uint64_t base_off, uint64_t row_bytes) {
    return !((base_off & 4095) || (row_bytes & 4095));
}

bool ei_cufile_slab_aligned(const void *dev, size_t bytes) {
    return dev && !(((uintptr_t)dev) & 4095) && !(bytes & 4095);
}

bool ei_cufile_size_aligned(uint64_t bytes) { return !(bytes & 4095); }

struct EiCufileChunk {
    struct Op {
        void *dev = nullptr;
        size_t size = 0;
        off_t file_off = 0;
        off_t buf_off = 0;
        ssize_t bytes_read = 0;
        uint64_t expected = 0;
    };
    EiCufileSource *src = nullptr;
    std::string label;
    std::vector<Op> ops;

    EiCufileChunk(EiCufileSource *context, const char *lbl)
        : src(context), label(lbl ? lbl : "source") {}

    void add_range(const EiCufileRange &r, uint64_t max_op) {
        uint64_t left = r.len;
        uint64_t file_off = r.file_off;
        uint64_t dev_off = r.dev_off;
        while (left > 0) {
            bool merged = false;
            if (!ops.empty()) {
                Op &last = ops.back();
                if (last.dev == r.dev_base && last.size < max_op &&
                    (uint64_t)last.file_off + last.size == file_off &&
                    (uint64_t)last.buf_off + last.size == dev_off) {
                    const uint64_t room = max_op - last.size;
                    const uint64_t take = std::min(left, room);
                    last.size += take;
                    last.expected += take;
                    left -= take;
                    file_off += take;
                    dev_off += take;
                    merged = true;
                }
            }
            if (merged) continue;
            const uint64_t take = std::min(left, max_op);
            Op op;
            op.dev = r.dev_base;
            op.size = (size_t)take;
            op.file_off = (off_t)file_off;
            op.buf_off = (off_t)dev_off;
            op.bytes_read = 0;
            op.expected = take;
            ops.push_back(op);
            left -= take;
            file_off += take;
            dev_off += take;
        }
    }
};

bool ei_cufile_chunk_submit(EiCufileSource *src, const EiCufileRange *ranges,
                            size_t n_ranges, EiCufileChunk **out,
                            void **out_stream, char *eb, size_t ebn) {
    if (!src || !ranges || n_ranges == 0 || !out || !out_stream) {
        if (eb && ebn) snprintf(eb, ebn, "expert_io: cuFile read: bad args");
        return false;
    }
    if (!ensure_streams(src, eb, ebn)) return false;
    CUstream stream;
    {
        std::lock_guard<std::mutex> lk(src->stream_mu);
        stream = src->owned_streams[src->next_stream++ %
                                    src->owned_streams.size()];
    }
    const uint64_t max_op = 32ull << 20;
    EiCufileChunk *chunk = new EiCufileChunk(src, src->label.c_str());
    for (size_t i = 0; i < n_ranges; i++) {
        const EiCufileRange &r = ranges[i];
        if (!r.dev_base || r.len == 0 || (r.file_off & 4095) ||
            (r.dev_off & 4095) || (r.len & 4095) ||
            (((uintptr_t)r.dev_base) & 4095)) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: cuFile range is not 4 KiB aligned");
            delete chunk;
            return false;
        }
        chunk->add_range(r, max_op);
    }
    for (EiCufileChunk::Op &op : chunk->ops) {
        CUfileError_t ce = src->read_async(
            src->fh, op.dev, &op.size, &op.file_off, &op.buf_off,
            &op.bytes_read, stream);
        if (ce.err != CU_FILE_SUCCESS) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: %s: cuFileReadAsync offset %llu: %s "
                         "(cu_err=%d)",
                         chunk->label.c_str(),
                         (unsigned long long)op.file_off,
                         cufileop_status_error(ce.err), (int)ce.cu_err);
            (void)cudaStreamSynchronize((cudaStream_t)stream);
            delete chunk;
            return false;
        }
    }
    *out = chunk;
    *out_stream = (void *)stream;
    return true;
}

bool ei_cufile_chunk_check(EiCufileChunk *chunk, char *eb, size_t ebn) {
    if (!chunk) return true;
    for (const EiCufileChunk::Op &op : chunk->ops) {
        if (op.bytes_read == (ssize_t)op.expected) continue;
        if (eb && ebn) {
            if (op.bytes_read < 0 &&
                -op.bytes_read >= (ssize_t)CUFILEOP_BASE_ERR)
                snprintf(eb, ebn,
                         "expert_io: %s: cuFileReadAsync offset %llu: %s",
                         chunk->label.c_str(),
                         (unsigned long long)op.file_off,
                         cufileop_status_error(
                             (CUfileOpError)(-op.bytes_read)));
            else if (op.bytes_read < 0)
                snprintf(eb, ebn,
                         "expert_io: %s: cuFileReadAsync offset %llu: "
                         "error %lld",
                         chunk->label.c_str(),
                         (unsigned long long)op.file_off,
                         (long long)op.bytes_read);
            else
                snprintf(eb, ebn,
                         "expert_io: %s: cuFileReadAsync short offset %llu: "
                         "%lld/%llu",
                         chunk->label.c_str(),
                         (unsigned long long)op.file_off,
                         (long long)op.bytes_read,
                         (unsigned long long)op.expected);
        }
        return false;
    }
    return true;
}

void ei_cufile_chunk_free(EiCufileChunk *chunk) { delete chunk; }
#else
struct EiCufileSource {};
struct EiCufileChunk {};

bool ei_cufile_open(int, const char *, EiCufileSource **, char *eb, size_t ebn) {
    if (eb && ebn)
        snprintf(eb, ebn, "expert_io: cuFile backend unavailable (no cufile.h)");
    return false;
}
void ei_cufile_close(EiCufileSource *) {}
bool ei_cufile_register_buffer(EiCufileSource *, void *, size_t, char *,
                               size_t) {
    return false;
}
void ei_cufile_deregister_buffer(EiCufileSource *, void *) {}
void ei_cufile_print_props(EiCufileSource *, const char *) {}
bool ei_cufile_sync(EiCufileSource *, char *, size_t) { return true; }
bool ei_cufile_key_aligned(uint64_t, uint64_t) { return false; }
bool ei_cufile_slab_aligned(const void *, size_t) { return false; }
bool ei_cufile_size_aligned(uint64_t) { return false; }
bool ei_cufile_chunk_submit(EiCufileSource *, const EiCufileRange *, size_t,
                            EiCufileChunk **, void **, char *, size_t) {
    return false;
}
bool ei_cufile_chunk_check(EiCufileChunk *, char *, size_t) { return false; }
void ei_cufile_chunk_free(EiCufileChunk *) {}
#endif
