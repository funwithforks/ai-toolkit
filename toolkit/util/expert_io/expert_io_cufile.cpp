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
    CUfileError_t (*batch_setup)(CUfileBatchHandle_t *, unsigned) = nullptr;
    CUfileError_t (*batch_submit)(CUfileBatchHandle_t, unsigned,
                                  CUfileIOParams_t *, unsigned) = nullptr;
    CUfileError_t (*batch_get_status)(CUfileBatchHandle_t, unsigned,
                                      unsigned *, CUfileIOEvents_t *,
                                      struct timespec *) = nullptr;
    CUfileError_t (*batch_cancel)(CUfileBatchHandle_t) = nullptr;
    void (*batch_destroy)(CUfileBatchHandle_t) = nullptr;
    CUfileError_t (*driver_get_properties)(CUfileDrvProps_t *) = nullptr;
    CUfileError_t (*driver_get_p2p_flags)(CUfileDriverStatusFlags_t,
                                          CUfileP2PFlags_t *) = nullptr;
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
    CF_LOAD(batch_setup, "cuFileBatchIOSetUp");
    CF_LOAD(batch_submit, "cuFileBatchIOSubmit");
    CF_LOAD(batch_get_status, "cuFileBatchIOGetStatus");
    CF_LOAD(batch_cancel, "cuFileBatchIOCancel");
    CF_LOAD(batch_destroy, "cuFileBatchIODestroy");
    CF_LOAD(driver_get_properties, "cuFileDriverGetProperties");
    CF_LOAD(set_param_bool, "cuFileSetParameterBool");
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
    struct Cookie {
        void *user = nullptr;
        uint64_t len = 0;
        uint64_t off = 0;
    };
    struct Group {
        unsigned total = 0;
        unsigned completed = 0;
        std::vector<CUfileIOParams_t> params;
        std::vector<Cookie> cookies;
    };
    struct Op {
        void *user = nullptr;
        void *dev = nullptr;
        uint64_t len = 0;
        uint64_t file_off = 0;
        uint64_t dev_off = 0;
    };
    static constexpr unsigned kMaxGroup = 32;
    EiCufileSource *src = nullptr;
    std::string label;
    std::vector<Group> groups;
    CUfileBatchHandle_t handle = nullptr;
    size_t cur = 0;
    bool active = false;
    bool failed = false;
    std::string error;
    std::unordered_map<const void *, unsigned> pending;

    explicit EiCufileBatch(const char *lbl) : label(lbl ? lbl : "source") {}

    bool start_group(EiCufileSource *s) {
        if (cur >= groups.size() || active) return false;
        Group &g = groups[cur];
        CUfileError_t ce = s->batch_setup(&handle, g.total);
        if (ce.err != CU_FILE_SUCCESS) {
            error = "expert_io: " + label + ": cuFileBatchIOSetUp: " +
                    cufileop_status_error(ce.err);
            handle = nullptr;
            failed = true;
            return false;
        }
        ce = s->batch_submit(handle, g.total, g.params.data(), 0);
        if (ce.err != CU_FILE_SUCCESS) {
            error = "expert_io: " + label + ": cuFileBatchIOSubmit: " +
                    cufileop_status_error(ce.err);
            s->batch_destroy(handle);
            handle = nullptr;
            failed = true;
            return false;
        }
        active = true;
        return true;
    }

    bool poll_active(EiCufileSource *s) {
        if (!active) return true;
        Group &g = groups[cur];
        if (g.completed >= g.total) {
            s->batch_destroy(handle);
            handle = nullptr;
            active = false;
            cur++;
            return true;
        }
        const unsigned cap = std::min<unsigned>(64, g.total - g.completed);
        unsigned nr = cap;
        CUfileIOEvents_t events[64];
        CUfileError_t ce =
            s->batch_get_status(handle, cap, &nr, events, nullptr);
        if (ce.err != CU_FILE_SUCCESS) {
            error = "expert_io: " + label + ": cuFileBatchIOGetStatus: " +
                    cufileop_status_error(ce.err);
            failed = true;
            return false;
        }
        if (nr == 0) {
            error = "expert_io: " + label +
                    ": cuFileBatchIOGetStatus returned no events";
            failed = true;
            return false;
        }
        for (unsigned i = 0; i < nr; i++) {
            Cookie *ck = static_cast<Cookie *>(events[i].cookie);
            if (!ck) {
                error = "expert_io: " + label +
                        ": cuFile batch event missing cookie";
                failed = true;
                return false;
            }
            const bool ok = events[i].status == CUFILE_COMPLETE &&
                            events[i].ret == (size_t)ck->len;
            if (!ok && !failed) {
                if (events[i].status != CUFILE_COMPLETE)
                    error = "expert_io: " + label + ": cuFile batch status " +
                            std::to_string((int)events[i].status) + " offset " +
                            std::to_string(ck->off);
                else
                    error = "expert_io: " + label +
                            ": cuFile batch short read at offset " +
                            std::to_string(ck->off) + ": " +
                            std::to_string(events[i].ret) + "/" +
                            std::to_string(ck->len);
                failed = true;
            }
            auto pit = pending.find(ck->user);
            if (pit != pending.end() && pit->second > 0) pit->second--;
        }
        g.completed += nr;
        if (g.completed >= g.total) {
            s->batch_destroy(handle);
            handle = nullptr;
            active = false;
            cur++;
        }
        return !failed;
    }
};

bool ei_cufile_batch_submit(EiCufileSource *src, const EiCufileRange *ranges,
                            size_t n_ranges, EiCufileBatch **out, char *eb,
                            size_t ebn) {
    if (!src || !ranges || n_ranges == 0 || !out) {
        if (eb && ebn) snprintf(eb, ebn, "expert_io: cuFile batch: bad args");
        return false;
    }
    EiCufileBatch *b = new EiCufileBatch(src->label.c_str());
    b->src = src;
    size_t max_op = 32ull << 20;
    if (src->props_ok && src->props.nvfs.max_direct_io_size > 0)
        max_op = (size_t)src->props.nvfs.max_direct_io_size * 1024ull;
    max_op = (max_op / 4096ull) * 4096ull;
    if (max_op < 4096) max_op = 4096;

    std::vector<EiCufileBatch::Op> ops;
    ops.reserve(n_ranges);
    for (size_t i = 0; i < n_ranges; i++) {
        const EiCufileRange &r = ranges[i];
        if (!r.user || !r.dev_base || r.len == 0) {
            if (eb && ebn)
                snprintf(eb, ebn, "expert_io: cuFile range has zero geometry");
            delete b;
            return false;
        }
        uint64_t left = r.len;
        uint64_t file_off = r.file_off;
        uint64_t dev_off = r.dev_off;
        while (left > 0) {
            bool merged = false;
            if (!ops.empty()) {
                EiCufileBatch::Op &last = ops.back();
                if (last.user == r.user && last.dev == r.dev_base &&
                    last.len < max_op && last.file_off + last.len == file_off &&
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
            ops.push_back(EiCufileBatch::Op{r.user, r.dev_base, take, file_off,
                                            dev_off});
            b->pending[r.user]++;
            left -= take;
            file_off += take;
            dev_off += take;
        }
    }
    const unsigned total = (unsigned)ops.size();
    const unsigned ngroups =
        (total + EiCufileBatch::kMaxGroup - 1) / EiCufileBatch::kMaxGroup;
    b->groups.resize(ngroups);
    for (unsigned gi = 0; gi < ngroups; gi++) {
        const unsigned count =
            std::min(EiCufileBatch::kMaxGroup,
                     total - gi * EiCufileBatch::kMaxGroup);
        EiCufileBatch::Group &g = b->groups[gi];
        g.total = count;
        g.params.resize(count);
        g.cookies.resize(count);
    }
    for (unsigned idx = 0; idx < total; idx++) {
        const EiCufileBatch::Op &op = ops[idx];
        const unsigned gi = idx / EiCufileBatch::kMaxGroup;
        const unsigned li = idx % EiCufileBatch::kMaxGroup;
        EiCufileBatch::Group &g = b->groups[gi];
        EiCufileBatch::Cookie &ck = g.cookies[li];
        ck = EiCufileBatch::Cookie{op.user, op.len, op.file_off};
        CUfileIOParams_t &p = g.params[li];
        p = CUfileIOParams_t{};
        p.mode = CUFILE_BATCH;
        p.u.batch.devPtr_base = op.dev;
        p.u.batch.file_offset = (off_t)op.file_off;
        p.u.batch.devPtr_offset = (off_t)op.dev_off;
        p.u.batch.size = (size_t)op.len;
        p.fh = src->fh;
        p.opcode = CUFILE_READ;
        p.cookie = &ck;
    }
    if (!b->start_group(src)) {
        if (eb && ebn) snprintf(eb, ebn, "%s", b->error.c_str());
        delete b;
        return false;
    }
    *out = b;
    return true;
}

bool ei_cufile_batch_wait(EiCufileBatch *b, const void *user, char *eb,
                          size_t ebn) {
    if (!b || !b->src) return false;
    EiCufileSource *src = b->src;
    while (!b->failed) {
        auto it = b->pending.find(user);
        if (it == b->pending.end() || it->second == 0) return true;
        if (!b->active) {
            if (b->cur >= b->groups.size()) {
                b->error = "expert_io: " + b->label +
                           ": cuFile batch exhausted with pending entries";
                b->failed = true;
                break;
            }
            if (!b->start_group(src)) break;
        }
        if (!b->poll_active(src)) break;
    }
    if (b->failed) {
        if (eb && ebn) snprintf(eb, ebn, "%s", b->error.c_str());
        return false;
    }
    return true;
}

void ei_cufile_batch_finish(EiCufileBatch *b) {
    if (!b) return;
    while (b->active) {
        if (!b->poll_active(b->src)) {
            if (b->src && b->src->batch_cancel)
                (void)b->src->batch_cancel(b->handle);
            if (b->src && b->handle) b->src->batch_destroy(b->handle);
            b->handle = nullptr;
            b->active = false;
            break;
        }
    }
    if (b->src && b->handle) b->src->batch_destroy(b->handle);
    delete b;
}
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
