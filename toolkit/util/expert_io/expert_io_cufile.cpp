#include "expert_io_cufile.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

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
    ssize_t (*read)(CUfileHandle_t, void *, size_t, off_t, off_t) = nullptr;
    size_t max_direct_io_kb = 0;
    CUfileError_t (*set_param_bool)(CUFileBoolConfigParameter_t, bool) = nullptr;
    CUfileDrvProps_t props{};
    bool props_ok = false;
};

static std::mutex g_cf_mu;
static int g_cf_refs = 0;

static bool cufile_load_api(EiCufileSource *s, char *eb, size_t ebn) {
    s->lib = dlopen("libcufile.so.0", RTLD_NOW | RTLD_LOCAL);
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
    CF_LOAD(read, "cuFileRead");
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

struct EiCufileBatch {
    struct Op {
        void *dev = nullptr;
        uint64_t len = 0;
        uint64_t file_off = 0;
        uint64_t dev_off = 0;
    };
    EiCufileSource *src = nullptr;
    std::string label;
    std::unordered_map<const void *, std::vector<Op>> ops;

    EiCufileBatch(EiCufileSource *context, const char *lbl)
        : src(context), label(lbl ? lbl : "source") {}

    bool add_range(const EiCufileRange &r, uint64_t max_op) {
        std::vector<Op> &v = ops[r.user];
        uint64_t left = r.len;
        uint64_t file_off = r.file_off;
        uint64_t dev_off = r.dev_off;
        while (left > 0) {
            bool merged = false;
            if (!v.empty()) {
                Op &last = v.back();
                if (last.dev == r.dev_base && last.len < max_op &&
                    last.file_off + last.len == file_off &&
                    last.dev_off + last.len == dev_off) {
                    const uint64_t room = max_op - last.len;
                    const uint64_t take = std::min(left, room);
                    last.len += take;
                    left -= take;
                    file_off += take;
                    dev_off += take;
                    merged = true;
                }
            }
            if (merged) continue;
            const uint64_t take = std::min(left, max_op);
            v.push_back(Op{r.dev_base, take, file_off, dev_off});
            left -= take;
            file_off += take;
            dev_off += take;
        }
        return true;
    }

    bool wait(const void *user, char *eb, size_t ebn) {
        auto it = ops.find(user);
        if (it == ops.end()) return true;
        for (const Op &op : it->second) {
            ssize_t got = src->read(src->fh, op.dev, (size_t)op.len,
                                    (off_t)op.file_off, (off_t)op.dev_off);
            if (got == (ssize_t)op.len) continue;
            if (got < 0 && -got >= CUFILEOP_BASE_ERR) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: cuFileRead offset %llu: %s",
                             label.c_str(), (unsigned long long)op.file_off,
                             cufileop_status_error((CUfileOpError)(-got)));
            } else if (got < 0) {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: cuFileRead offset %llu: %s",
                             label.c_str(), (unsigned long long)op.file_off,
                             strerror(errno));
            } else {
                if (eb && ebn)
                    snprintf(eb, ebn,
                             "expert_io: %s: cuFileRead short offset %llu: "
                             "%lld/%llu",
                             label.c_str(), (unsigned long long)op.file_off,
                             (long long)got, (unsigned long long)op.len);
            }
            return false;
        }
        return true;
    }
};

bool ei_cufile_batch_submit(EiCufileSource *src, const EiCufileRange *ranges,
                            size_t n_ranges, EiCufileBatch **out, char *eb,
                            size_t ebn) {
    if (!src || !ranges || n_ranges == 0 || !out) {
        if (eb && ebn) snprintf(eb, ebn, "expert_io: cuFile read: bad args");
        return false;
    }
    const uint64_t max_op = 32ull << 20;
    EiCufileBatch *b = new EiCufileBatch(src, src->label.c_str());
    for (size_t i = 0; i < n_ranges; i++) {
        const EiCufileRange &r = ranges[i];
        if (!r.user || !r.dev_base || r.len == 0 ||
            (r.file_off & 4095) || (r.dev_off & 4095) ||
            (r.len & 4095) || (((uintptr_t)r.dev_base) & 4095)) {
            if (eb && ebn)
                snprintf(eb, ebn,
                         "expert_io: cuFile range is not 4 KiB aligned");
            delete b;
            return false;
        }
        b->add_range(r, max_op);
    }
    *out = b;
    return true;
}

bool ei_cufile_batch_wait(EiCufileBatch *b, const void *user, char *eb,
                          size_t ebn) {
    if (!b || !b->src) return false;
    return b->wait(user, eb, ebn);
}

void ei_cufile_batch_finish(EiCufileBatch *b) { delete b; }
#else
struct EiCufileSource {};
struct EiCufileBatch {};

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
bool ei_cufile_key_aligned(uint64_t, uint64_t) { return false; }
bool ei_cufile_slab_aligned(const void *, size_t) { return false; }
bool ei_cufile_size_aligned(uint64_t) { return false; }
bool ei_cufile_batch_submit(EiCufileSource *, const EiCufileRange *, size_t,
                            EiCufileBatch **, char *, size_t) {
    return false;
}
bool ei_cufile_batch_wait(EiCufileBatch *, const void *, char *, size_t) {
    return false;
}
void ei_cufile_batch_finish(EiCufileBatch *) {}
#endif
