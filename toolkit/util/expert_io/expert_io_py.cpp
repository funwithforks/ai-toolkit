/* expert_io_py.cpp -- thin pybind front-end over the expert fault engine.
 *
 * All fault logic lives in the extern "C" core (expert_io.cpp); this file
 * only converts torch tensors <-> raw pointers and lifetimes. The deleter
 * on delivered tensors holds the slab reference, so bytes stay valid as
 * long as any tensor from the batch is alive; the slab returns to the
 * engine's pool when the last one dies.
 */
#include <torch/extension.h>

#include <cuda_runtime.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "expert_engine.h"

namespace py = pybind11;

#define EI_ABI_VERSION "ei-abi-21"

namespace {

struct HandleRef {
    EiSource *src;
    uint64_t handle;
    std::shared_ptr<std::atomic<int>> refs;
};

struct BatchLease {
    std::shared_ptr<void> owner;
    EiSource *src = nullptr;
    std::vector<uint64_t> handles;
    uint64_t async_batch = 0;
    int64_t compute_stream = 0;
    py::object next_ready() {
        if (!src || !async_batch) return py::none();
        int s0 = 0, ns = 0;
        char eb[512];
        int rc = ei_async_next_ready(src, async_batch,
                                     (void *)(intptr_t)compute_stream, &s0,
                                     &ns, eb, sizeof(eb));
        if (rc < 0) throw std::runtime_error(eb);
        if (rc == 0) return py::none();
        return py::make_tuple(s0, ns);
    }
    int active_count() {
        if (!src || !async_batch) return 0;
        int n = 0;
        char eb[512];
        int rc = ei_async_active_count(src, async_batch, &n, eb, sizeof(eb));
        if (rc != EI_OK) throw std::runtime_error(eb);
        return n;
    }
    ~BatchLease() {
        if (!src) return;
        char eb[256];
        if (async_batch) {
            if (ei_async_release(src, async_batch,
                                 (void *)(intptr_t)compute_stream, eb,
                                 sizeof(eb)) != EI_OK)
                fprintf(stderr, "expert_io: async batch release: %s\n", eb);
            return;
        }
        for (uint64_t h : handles) ei_release(src, h, eb, sizeof(eb));
    }
};

/* Finish a published batch; if any leg failed, release the published
 * handles so no chunk/slab is stranded (no delivered tensors exist to run
 * the deleter on this path). */
static int finish_release(EiSource *src, uint64_t *handles, int nh, char *eb,
                          size_t ebn) {
    int rc = ei_finish(src, handles, nh, eb, ebn);
    if (rc != EI_OK) {
        char e2[512];
        for (int i = 0; i < nh; i++) ei_release(src, handles[i], e2, sizeof(e2));
    }
    return rc;
}

class Engine {
  public:
    Engine(int fd, const std::string &label, const std::string &backend,
           uint64_t slab_bytes, int ring_depth) {
        int b;
        if (backend == "" || backend == "auto")
            b = EI_BACKEND_AUTO;
        else if (backend == "uring")
            b = EI_BACKEND_URING;
        else if (backend == "pool")
            b = EI_BACKEND_POOL;
        else if (backend == "cufile")
            b = EI_BACKEND_CUFILE;
        else
            throw std::runtime_error("expert_io: unknown backend '" + backend +
                                     "' (expected auto/uring/pool/cufile)");
        char eb[512];
        EiSource *raw = ei_open(fd, label.c_str(), nullptr, 0, b, slab_bytes,
                                ring_depth, eb, sizeof(eb));
        if (!raw) {
            throw std::runtime_error(eb);
        }
        /* Shared ownership: tensors delivered by fault() release their
         * slab through the source in their storage deleter, so the
         * source must outlive every tensor it ever delivered (the
         * header contract). The last owner runs ei_close. */
        src_ = std::shared_ptr<void>(
            raw, [](void *p) { ei_close(static_cast<EiSource *>(p)); });
    }
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;

    uint32_t ensure_key(const std::string &name, uint64_t base_off,
                        uint64_t row_bytes, uint64_t n_rows) {
        auto it = ids_.find(name);
        if (it != ids_.end()) {
            const EiKeySpec &ks = geoms_[it->second];
            if (ks.base_off != base_off || ks.row_bytes != row_bytes ||
                ks.n_rows != n_rows) {
                throw std::runtime_error(
                    "expert_io: registered geometry differs from request "
                    "for " + name);
            }
            return it->second;
        }
        uint32_t id = static_cast<uint32_t>(geoms_.size());
        names_.push_back(std::make_unique<std::string>(name));
        EiKeySpec ks{id, names_.back()->c_str(), base_off, row_bytes, n_rows};
        char eb[512];
        if (ei_add_keys(src(), &ks, 1, eb, sizeof(eb)) != EI_OK) {
            names_.pop_back();
            throw std::runtime_error(eb);
        }
        geoms_.push_back(ks);
        ids_[name] = id;
        return id;
    }

    std::vector<uint32_t> register_keys(
        const std::vector<std::tuple<std::string, uint64_t, uint64_t, uint64_t>>
            &specs) {
        std::vector<uint32_t> out;
        std::vector<EiKeySpec> add;
        std::vector<std::string> add_names;
        size_t n_new = 0;
        for (const auto &sp : specs) {
            const std::string &name = std::get<0>(sp);
            const uint64_t base_off = std::get<1>(sp);
            const uint64_t row_bytes = std::get<2>(sp);
            const uint64_t n_rows = std::get<3>(sp);
            if (row_bytes == 0 || n_rows == 0) {
                throw std::runtime_error(
                    "expert_io: key " + name + " has zero geometry");
            }
            auto it = ids_.find(name);
            if (it != ids_.end()) {
                const EiKeySpec &ks = geoms_[it->second];
                if (ks.base_off != base_off || ks.row_bytes != row_bytes ||
                    ks.n_rows != n_rows) {
                    throw std::runtime_error(
                        "expert_io: registered geometry differs from request "
                        "for " + name);
                }
                out.push_back(it->second);
                continue;
            }
            for (const auto &prev : add_names) {
                if (prev == name) {
                    throw std::runtime_error(
                        "expert_io: duplicate key in registration: " + name);
                }
            }
            const uint32_t id =
                static_cast<uint32_t>(geoms_.size() + n_new);
            names_.push_back(std::make_unique<std::string>(name));
            add.push_back(EiKeySpec{id, names_.back()->c_str(), base_off,
                                    row_bytes, n_rows});
            add_names.push_back(name);
            out.push_back(id);
            n_new++;
        }
        if (!add.empty()) {
            char eb[512];
            if (ei_add_keys(src(), add.data(), (int)add.size(), eb,
                            sizeof(eb)) != EI_OK) {
                for (size_t i = 0; i < add_names.size(); i++) names_.pop_back();
                throw std::runtime_error(eb);
            }
            for (const auto &ks : add) geoms_.push_back(ks);
            for (size_t i = 0; i < add.size(); i++) {
                ids_[add_names[i]] = add[i].key_id;
            }
        }
        return out;
    }

    std::vector<uint32_t> register_layers(
        const std::vector<std::tuple<std::string, std::vector<uint32_t>,
                                     std::vector<uint64_t>,
                                     std::vector<uint64_t>>> &specs) {
        std::vector<uint32_t> ids;
        std::vector<std::string> names;
        names.reserve(specs.size());
        for (const auto &sp : specs) names.push_back(std::get<0>(sp));
        std::vector<EiLayerSpec> add;
        add.reserve(specs.size());
        uint32_t first_id = next_layer_id_;
        for (size_t i = 0; i < specs.size(); i++) {
            const auto &key_ids = std::get<1>(specs[i]);
            const auto &field_off = std::get<2>(specs[i]);
            const auto &field_len = std::get<3>(specs[i]);
            if (key_ids.empty() || field_off.size() != field_len.size() ||
                (field_off.empty() && !field_len.empty())) {
                throw std::runtime_error(
                    "expert_io: layer registration has empty keys or "
                    "mismatched field arrays");
            }
            EiLayerSpec ls{};
            ls.layer_id = next_layer_id_++;
            ls.name = names[i].c_str();
            ls.key_ids = key_ids.data();
            ls.n_keys = (int)key_ids.size();
            ls.field_off = field_off.empty() ? nullptr : field_off.data();
            ls.field_len = field_len.empty() ? nullptr : field_len.data();
            ls.n_fields = (int)field_off.size();
            add.push_back(ls);
            ids.push_back(ls.layer_id);
        }
        if (!add.empty()) {
            char eb[512];
            if (ei_add_layers(src(), add.data(), (int)add.size(), eb,
                              sizeof(eb)) != EI_OK) {
                next_layer_id_ = first_id;
                throw std::runtime_error(eb);
            }
        }
        return ids;
    }

    template <typename F>
    static int run_fault(F &&fn, std::vector<uint64_t> &handles, int &nh) {
        if (handles.size() < 1024) handles.resize(1024);
        for (;;) {
            nh = 0;
            int rc = fn(handles.data(), (int)handles.size(), &nh);
            if (rc == EI_ERR_FULL && nh > (int)handles.size()) {
                handles.resize((size_t)nh);
                continue;
            }
            return rc;
        }
    }

    /* returns [(key_id, row, uint8 1-D tensor)] */
    py::list fault(const std::vector<uint32_t> &key_ids,
                   const std::vector<uint64_t> &rows, bool gpu,
                   int64_t stream) {
        std::vector<uint64_t> handles;
        int nh = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return gpu ? ei_fault_to_gpu(
                                     src(), key_ids.data(),
                                     (int)key_ids.size(), rows.data(),
                                     (int)rows.size(), (void *)(intptr_t)stream,
                                     h, cap, nout, eb, sizeof(eb))
                               : ei_fault_to_cpu(
                                     src(), key_ids.data(),
                                     (int)key_ids.size(), rows.data(),
                                     (int)rows.size(), h, cap, nout, eb,
                                     sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = finish_release(src(), handles.data(), nh, eb, sizeof(eb));
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        return deliver(handles.data(), nh, eb);
    }

    /* CSR form: offsets device pointer, engine derives active rows.
     * gather_ids_dev_ptr: the router's (T,) int32 device tensor pointer,
     * forwarded to the reserved ei_fault_from_csr argument: the engine
     * accepts it and does not dereference it yet (see expert_engine.h);
     * the front-end carries the real pointer so the kernel-side
     * row-supply seam is live. n_tokens is gather_ids.numel(); the engine
     * validates the CSR tail against it while copying the offsets. */
    py::list fault_csr(const std::vector<uint32_t> &key_ids,
                       int64_t offsets_dev_ptr, int64_t n_experts,
                       int64_t n_tokens, int64_t stream,
                       int64_t gather_ids_dev_ptr = 0) {
        std::vector<uint64_t> handles;
        int nh = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return ei_fault_from_csr(
                        src(),
                        gather_ids_dev_ptr
                            ? (void *)(intptr_t)gather_ids_dev_ptr
                            : nullptr,
                        (void *)(intptr_t)offsets_dev_ptr, n_experts,
                        n_tokens, key_ids.data(), (int)key_ids.size(),
                        (void *)(intptr_t)stream, h, cap, nout, eb,
                        sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = finish_release(src(), handles.data(), nh, eb, sizeof(eb));
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        return deliver(handles.data(), nh, eb);
    }

    /* Lease form of the CSR table pass: same fault and table output, but
     * keeps the chunk/slab lifetime on one opaque lease instead of building
     * one Python tensor per entry. */
    py::tuple fault_csr_tables_lease(
        const std::vector<uint32_t> &key_ids,
        int64_t offsets_dev_ptr, int64_t n_experts, int64_t n_tokens,
        int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        std::vector<uint64_t> handles;
        int nh = 0, n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return ei_fault_from_csr_tables(
                        src(),
                        gather_ids_dev_ptr
                            ? (void *)(intptr_t)gather_ids_dev_ptr
                            : nullptr,
                        (void *)(intptr_t)offsets_dev_ptr, n_experts,
                        n_tokens, key_ids.data(), (int)key_ids.size(),
                        (void *)(intptr_t)stream, h, cap, nout,
                        (void *)(intptr_t)table_dev_ptr,
                        (void *)(intptr_t)rowmap_dev_ptr, &n_active, eb,
                        sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = ei_finish(src(), handles.data(), nh, eb, sizeof(eb));
            if (rc != EI_OK) {
                char e2[256];
                for (int i = 0; i < nh; i++)
                    ei_release(src(), handles[i], e2, sizeof(e2));
            }
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->handles.assign(handles.begin(), handles.begin() + nh);
        return py::make_tuple(n_active, lease);
    }

    py::tuple fault_csr_tables_lease_async(
        const std::vector<uint32_t> &key_ids,
        int64_t offsets_dev_ptr, int64_t n_experts, int64_t n_tokens,
        int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        uint64_t batch = 0;
        int n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = ei_fault_from_csr_tables_async(
                src(),
                gather_ids_dev_ptr ? (void *)(intptr_t)gather_ids_dev_ptr
                                   : nullptr,
                (void *)(intptr_t)offsets_dev_ptr, n_experts, n_tokens,
                key_ids.data(), (int)key_ids.size(),
                (void *)(intptr_t)stream, (void *)(intptr_t)table_dev_ptr,
                (void *)(intptr_t)rowmap_dev_ptr, &batch, eb, sizeof(eb));
            if (rc == EI_OK)
                rc = ei_async_wait_stream(src(), batch,
                                          (void *)(intptr_t)stream, &n_active,
                                          eb, sizeof(eb));
            if (rc != EI_OK && batch) {
                char e2[256];
                ei_async_release(src(), batch, (void *)(intptr_t)stream, e2,
                                 sizeof(e2));
            }
        }
        if (rc != EI_OK) throw std::runtime_error(eb);
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->async_batch = batch;
        lease->compute_stream = stream;
        return py::make_tuple(n_active, lease);
    }

    py::object fault_csr_layer_tables_stream_async(
        uint32_t layer_id, int64_t offsets_dev_ptr, int64_t n_experts,
        int64_t n_tokens, int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        uint64_t batch = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = ei_fault_from_csr_layer_stream_async(
                src(), layer_id,
                gather_ids_dev_ptr ? (void *)(intptr_t)gather_ids_dev_ptr
                                   : nullptr,
                (void *)(intptr_t)offsets_dev_ptr, n_experts, n_tokens,
                (void *)(intptr_t)stream, (void *)(intptr_t)table_dev_ptr,
                (void *)(intptr_t)rowmap_dev_ptr, &batch, eb, sizeof(eb));
        }
        if (rc != EI_OK) throw std::runtime_error(eb);
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->async_batch = batch;
        lease->compute_stream = stream;
        return py::cast(lease);
    }

    py::tuple fault_csr_layer_tables_lease_async(
        uint32_t layer_id, int64_t offsets_dev_ptr, int64_t n_experts,
        int64_t n_tokens, int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        uint64_t batch = 0;
        int n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = ei_fault_from_csr_layer_async(
                src(), layer_id,
                gather_ids_dev_ptr ? (void *)(intptr_t)gather_ids_dev_ptr
                                   : nullptr,
                (void *)(intptr_t)offsets_dev_ptr, n_experts, n_tokens,
                (void *)(intptr_t)stream, (void *)(intptr_t)table_dev_ptr,
                (void *)(intptr_t)rowmap_dev_ptr, &batch, eb, sizeof(eb));
            if (rc == EI_OK)
                rc = ei_async_wait_stream(src(), batch,
                                          (void *)(intptr_t)stream, &n_active,
                                          eb, sizeof(eb));
            if (rc != EI_OK && batch) {
                char e2[256];
                ei_async_release(src(), batch, (void *)(intptr_t)stream, e2,
                                 sizeof(e2));
            }
        }
        if (rc != EI_OK) throw std::runtime_error(eb);
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->async_batch = batch;
        lease->compute_stream = stream;
        return py::make_tuple(n_active, lease);
    }

    py::tuple fault_csr_blob_tables_lease_async(
        uint32_t blob_key_id, const std::vector<uint64_t> &field_off,
        const std::vector<uint64_t> &field_len,
        int64_t offsets_dev_ptr, int64_t n_experts, int64_t n_tokens,
        int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        uint64_t batch = 0;
        int n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = ei_fault_from_csr_blob_tables_async(
                src(),
                gather_ids_dev_ptr ? (void *)(intptr_t)gather_ids_dev_ptr
                                   : nullptr,
                (void *)(intptr_t)offsets_dev_ptr, n_experts, n_tokens,
                blob_key_id, (int)field_off.size(), field_off.data(),
                field_len.data(), (void *)(intptr_t)stream,
                (void *)(intptr_t)table_dev_ptr,
                (void *)(intptr_t)rowmap_dev_ptr, &batch, eb, sizeof(eb));
            if (rc == EI_OK)
                rc = ei_async_wait_stream(src(), batch,
                                          (void *)(intptr_t)stream, &n_active,
                                          eb, sizeof(eb));
            if (rc != EI_OK && batch) {
                char e2[256];
                ei_async_release(src(), batch, (void *)(intptr_t)stream, e2,
                                 sizeof(e2));
            }
        }
        if (rc != EI_OK) throw std::runtime_error(eb);
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->async_batch = batch;
        lease->compute_stream = stream;
        return py::make_tuple(n_active, lease);
    }

    py::tuple fault_csr_blob_tables_lease(
        uint32_t blob_key_id, const std::vector<uint64_t> &field_off,
        const std::vector<uint64_t> &field_len,
        int64_t offsets_dev_ptr, int64_t n_experts, int64_t n_tokens,
        int64_t stream, int64_t gather_ids_dev_ptr,
        int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        std::vector<uint64_t> handles;
        int nh = 0, n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return ei_fault_from_csr_blob_tables(
                        src(),
                        gather_ids_dev_ptr
                            ? (void *)(intptr_t)gather_ids_dev_ptr
                            : nullptr,
                        (void *)(intptr_t)offsets_dev_ptr, n_experts,
                        n_tokens, blob_key_id, (int)field_off.size(),
                        field_off.data(), field_len.data(),
                        (void *)(intptr_t)stream, h, cap, nout,
                        (void *)(intptr_t)table_dev_ptr,
                        (void *)(intptr_t)rowmap_dev_ptr, &n_active, eb,
                        sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = ei_finish(src(), handles.data(), nh, eb, sizeof(eb));
            if (rc != EI_OK) {
                char e2[256];
                for (int i = 0; i < nh; i++)
                    ei_release(src(), handles[i], e2, sizeof(e2));
            }
        }
        if (rc != EI_OK) throw std::runtime_error(eb);
        auto lease = std::make_shared<BatchLease>();
        lease->owner = src_;
        lease->src = src();
        lease->handles.assign(handles.begin(), handles.begin() + nh);
        return py::make_tuple(n_active, lease);
    }

    /* Engine-placement variants: same faults, plus the
     * engine's own EiEntry table as [(key_id, row, address, byte_length)]
     * -- addresses are dev_ptr/host_ptr + offset_in_slab, the authoritative
     * placement the delivered tensors were built from. The tensors pin the
     * slab lifetime exactly as in fault()/fault_csr(). */
    py::tuple fault_table(const std::vector<uint32_t> &key_ids,
                          const std::vector<uint64_t> &rows, bool gpu,
                          int64_t stream) {
        std::vector<uint64_t> handles;
        int nh = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return gpu ? ei_fault_to_gpu(
                                     src(), key_ids.data(),
                                     (int)key_ids.size(), rows.data(),
                                     (int)rows.size(), (void *)(intptr_t)stream,
                                     h, cap, nout, eb, sizeof(eb))
                               : ei_fault_to_cpu(
                                     src(), key_ids.data(),
                                     (int)key_ids.size(), rows.data(),
                                     (int)rows.size(), h, cap, nout, eb,
                                     sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = finish_release(src(), handles.data(), nh, eb, sizeof(eb));
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        py::list entries;
        py::list out = deliver(handles.data(), nh, eb, &entries);
        return py::make_tuple(entries, out);
    }

    py::tuple fault_csr_table(const std::vector<uint32_t> &key_ids,
                              int64_t offsets_dev_ptr, int64_t n_experts,
                              int64_t n_tokens, int64_t stream,
                              int64_t gather_ids_dev_ptr) {
        std::vector<uint64_t> handles;
        int nh = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return ei_fault_from_csr(
                        src(),
                        gather_ids_dev_ptr
                            ? (void *)(intptr_t)gather_ids_dev_ptr
                            : nullptr,
                        (void *)(intptr_t)offsets_dev_ptr, n_experts,
                        n_tokens, key_ids.data(), (int)key_ids.size(),
                        (void *)(intptr_t)stream, h, cap, nout, eb,
                        sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = finish_release(src(), handles.data(), nh, eb, sizeof(eb));
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        py::list entries;
        py::list out = deliver(handles.data(), nh, eb, &entries);
        return py::make_tuple(entries, out);
    }

    /* Router hand-off (table pass): CSR fault that also has the engine
     * write the kernel placement table (device int64 [n_active*n_keys, 2]
     * (addr,len), fields in key_ids order, rows ascending) and the dense
     * rowmap (device int32 [n_experts], -1 = not staged) in the same pass.
     * Returns (n_active, [(key_id, row, uint8 1-D tensor)]). Callers own
     * the device buffers; contents are filled by the engine. */
    py::tuple fault_csr_tables(const std::vector<uint32_t> &key_ids,
                               int64_t offsets_dev_ptr, int64_t n_experts,
                               int64_t n_tokens, int64_t stream,
                               int64_t gather_ids_dev_ptr,
                               int64_t table_dev_ptr, int64_t rowmap_dev_ptr) {
        std::vector<uint64_t> handles;
        int nh = 0, n_active = 0;
        char eb[1024];
        int rc;
        {
            py::gil_scoped_release rel;
            rc = run_fault(
                [&](uint64_t *h, int cap, int *nout) {
                    return ei_fault_from_csr_tables(
                        src(),
                        gather_ids_dev_ptr
                            ? (void *)(intptr_t)gather_ids_dev_ptr
                            : nullptr,
                        (void *)(intptr_t)offsets_dev_ptr, n_experts,
                        n_tokens, key_ids.data(), (int)key_ids.size(),
                        (void *)(intptr_t)stream, h, cap, nout,
                        (void *)(intptr_t)table_dev_ptr,
                        (void *)(intptr_t)rowmap_dev_ptr, &n_active, eb,
                        sizeof(eb));
                },
                handles, nh);
            if (rc == EI_OK)
                rc = finish_release(src(), handles.data(), nh, eb, sizeof(eb));
        }
        if (rc != EI_OK) {
            throw std::runtime_error(eb);
        }
        return py::make_tuple(n_active, deliver(handles.data(), nh, eb));
    }

    /* Census: active rows of the most recent CSR fault for this key set.
     * Returns (rc, rows); rc >= 0 is the full count (rows capped at the
     * 65536-entry readback), -1 no record, -2 invalid arguments. */
    py::tuple csr_census(const std::vector<uint32_t> &key_ids) {
        std::vector<uint64_t> buf(65536);
        char eb[512];
        int rc = ei_csr_census(src(), key_ids.data(), (int)key_ids.size(),
                               buf.data(), (int)buf.size(), eb, sizeof(eb));
        if (rc == EI_ERR_INVALID) throw std::runtime_error(eb);
        py::list rows;
        if (rc > 0)
            for (int i = 0; i < std::min(rc, (int)buf.size()); i++)
                rows.append((int64_t)buf[i]);
        return py::make_tuple(rc, rows);
    }

    /* Residency (pool-tier): mark (key_id,row) resident in the gpu (tier 1)
     * or cpu (tier 2) pool. Buffers are the caller-owned pool arenas, passed
     * as raw pointers (int or None). */
    int residency_set(uint32_t key_id, uint64_t row, int tier,
                      py::object host_buf, py::object dev_buf, uint64_t len) {
        char eb[512];
        void *hb = host_buf.is_none()
                       ? nullptr
                       : reinterpret_cast<void *>(host_buf.cast<uintptr_t>());
        void *db = dev_buf.is_none()
                       ? nullptr
                       : reinterpret_cast<void *>(dev_buf.cast<uintptr_t>());
        int rc = ei_residency_set(src(), key_id, row, tier, hb, db, len, eb,
                                  sizeof(eb));
        if (rc != EI_OK) throw std::runtime_error(eb);
        return rc;
    }

    /* (tier, host_addr, dev_addr, len) or None when the row is not resident. */
    py::object residency_get(uint32_t key_id, uint64_t row) {
        EiResidentSlot slot;
        char eb[512];
        if (ei_residency_get(src(), key_id, row, &slot, eb, sizeof(eb)) !=
            EI_OK) {
            throw std::runtime_error(eb);
        }
        if (slot.tier == 0) return py::none();
        return py::make_tuple(slot.tier,
                              (int64_t)(uintptr_t)slot.host_buf,
                              (int64_t)(uintptr_t)slot.dev_buf,
                              (int64_t)slot.len);
    }

    void residency_clear() {
        char eb[512];
        if (ei_residency_clear(src(), eb, sizeof(eb)) != EI_OK) {
            throw std::runtime_error(eb);
        }
    }

    /* Pool machinery (the residency tiers' home): attach is the one-time
     * registration of a layer's field keys, slot offsets, and row budgets;
     * the engine allocates and owns both tier arenas. Admission
     * (sticky-on-use) runs inside the engine's fault path with no caller
     * bookkeeping. Returns the pool handle used by prefill/rows. */
    int64_t pool_attach(const std::vector<uint32_t> &key_ids,
                        const std::vector<uint64_t> &field_off,
                        uint64_t slot_bytes, uint64_t gpu_budget,
                        uint64_t cpu_budget) {
        char eb[512];
        int64_t handle = 0;
        int rc = ei_pool_attach(
            src(), key_ids.data(), (int)key_ids.size(), field_off.data(),
            slot_bytes, gpu_budget, cpu_budget, &handle, eb, sizeof(eb));
        if (rc != EI_OK) throw std::runtime_error(eb);
        return handle;
    }

    int pool_prefill(int64_t pool_handle, const std::vector<uint64_t> &rows,
                     int tier) {
        char eb[512];
        int rc = ei_pool_prefill(src(), pool_handle, rows.data(),
                                 (int)rows.size(), tier, eb, sizeof(eb));
        if (rc < 0) throw std::runtime_error(eb);
        return rc;
    }

    /* Rows held in one pool side, in admission (slot) order:
     * (count, rows); count -1 when the handle has no attached pool. */
    py::tuple pool_rows(int64_t pool_handle, int tier) {
        std::vector<uint64_t> buf(65536);
        char eb[512];
        int rc = ei_pool_rows(src(), pool_handle, tier, buf.data(),
                              (int)buf.size(), eb, sizeof(eb));
        if (rc == EI_ERR_INVALID) throw std::runtime_error(eb);
        py::list rows;
        if (rc > 0)
            for (int i = 0; i < std::min(rc, (int)buf.size()); i++)
                rows.append((int64_t)buf[i]);
        return py::make_tuple(rc, rows);
    }

    /* CSR census recording on/off (debug feed; off by default). */
    void set_census(bool on) {
        if (ei_set_census(src(), on ? 1 : 0) != EI_OK)
            throw std::runtime_error("expert_io: ei_set_census: no source");
    }

    int set_debug_max_active(int n) {
        if (ei_set_debug_max_active(src(), n) != EI_OK)
            throw std::runtime_error(
                "expert_io: ei_set_debug_max_active: invalid limit");
        return n;
    }

    py::list drain_census() {
        py::list out;
        int n = ei_census_count(src());
        for (int idx = 0; idx < n; idx++) {
            int nk = 0, nr = 0;
            char eb[512];
            if (ei_census_get(src(), idx, nullptr, 0, &nk, nullptr, 0, &nr,
                              eb, sizeof(eb)) != EI_OK)
                throw std::runtime_error(eb);
            std::vector<uint32_t> keys((size_t)(nk > 0 ? nk : 0));
            std::vector<uint64_t> rows((size_t)(nr > 0 ? nr : 0));
            if (ei_census_get(src(), idx, keys.data(), nk, &nk, rows.data(),
                              nr, &nr, eb, sizeof(eb)) != EI_OK)
                throw std::runtime_error(eb);
            if (nk <= 0) continue;
            uint32_t kid = keys[0];
            std::string name = kid < names_.size() ? *names_[kid]
                                                   : std::to_string(kid);
            py::list rowlist;
            for (uint64_t r : rows) rowlist.append((int64_t)r);
            out.append(py::make_tuple(name, rowlist));
        }
        return out;
    }

    std::string backend_name() { return ei_backend_name(src()); }

    py::dict stats() {
        EiStats st{};
        if (ei_get_stats(src(), &st) != EI_OK)
            throw std::runtime_error("expert_io: ei_get_stats failed");
        py::dict d;
        d["csr_calls"] = st.csr_calls;
        d["finish_calls"] = st.finish_calls;
        d["rows_raw"] = st.rows_raw;
        d["rows"] = st.rows;
        d["fd_bytes"] = st.fd_bytes;
        d["entries"] = st.entries;
        d["chunks"] = st.chunks;
        d["jobs"] = st.jobs;
        d["res_entries"] = st.res_entries;
        d["cpu_direct_bytes"] = st.cpu_direct_bytes;
        d["admit_gpu_bytes"] = st.admit_gpu_bytes;
        d["csr_total"] = st.csr_total;
        d["fault_total"] = st.fault_total;
        d["finish_total"] = st.finish_total;
        d["req_setup"] = st.req_setup;
        d["prep_launch"] = st.prep_launch;
        d["prep_wait"] = st.prep_wait;
        d["csr_host"] = st.csr_host;
        d["validate"] = st.validate;
        d["res_split"] = st.res_split;
        d["plan"] = st.plan;
        d["bind"] = st.bind;
        d["issue"] = st.issue;
        d["read_wait"] = st.read_wait;
        d["complete_dma"] = st.complete_dma;
        d["publish"] = st.publish;
        d["table"] = st.table;
        d["tab_wait"] = st.tab_wait;
        return d;
    }

    void reset_stats() {
        if (ei_reset_stats(src()) != EI_OK)
            throw std::runtime_error("expert_io: ei_reset_stats failed");
    }

    void trim_slabs() {
        char eb[512];
        if (ei_trim_slabs(src(), eb, sizeof(eb)) != EI_OK)
            throw std::runtime_error(eb);
    }

  private:
    py::list deliver(uint64_t *handles, int nh, char *eb,
                     py::list *entries_out = nullptr) {
        py::list out;
        for (int hi = 0; hi < nh; hi++) {
            void *host = nullptr, *dev = nullptr;
            int is_gpu = 0, ne = 0;
            const EiEntry *en = nullptr;
            if (ei_handle_info(src(), handles[hi], &host, &dev, &is_gpu, &en,
                               &ne, eb, 1024) != EI_OK) {
                throw std::runtime_error(eb);
            }
            if (ei_wait(src(), handles[hi], eb, 1024) != EI_OK) {
                throw std::runtime_error(eb);
            }
            EiSource *eng = src();
            const uint64_t *addrs = nullptr;
            int na = 0;
            if (is_gpu && ei_handle_entry_addrs(eng, handles[hi], &addrs, &na,
                                                eb, 1024) != EI_OK) {
                throw std::runtime_error(eb);
            }
            auto ref = std::make_shared<HandleRef>(
                HandleRef{eng, handles[hi],
                          std::make_shared<std::atomic<int>>(ne)});
            for (int i = 0; i < ne; i++) {
                void *addr = nullptr;
                if (addrs) {
                    addr = (void *)(uintptr_t)addrs[i];
                } else {
                    void *base = is_gpu ? dev : host;
                    addr = static_cast<char *>(base) + en[i].offset_in_slab;
                }
                if (entries_out != nullptr) {
                    /* authoritative engine placement: (key_id, row,
                     * address, byte length) -- the same address the
                     * delivered tensor view was built from */
                    entries_out->append(py::make_tuple(
                        en[i].key_id, en[i].row,
                        (int64_t)(uintptr_t)addr, (int64_t)en[i].length));
                }
                auto refs = ref->refs;
                auto owner = src_;  /* keeps the source alive with the slab */
                uint64_t h = handles[hi];
                auto opts = torch::TensorOptions()
                                .dtype(torch::kUInt8)
                                .device(is_gpu ? torch::kCUDA : torch::kCPU,
                                        is_gpu ? current_device() : -1);
                torch::Tensor t = torch::from_blob(
                    addr, {(int64_t)en[i].length},
                    [refs, eng, h, owner](void *) {
                        if (--(*refs) == 0) {
                            char e2[512];
                            if (ei_release(eng, h, e2, sizeof(e2)) != EI_OK) {
                                fprintf(stderr, "expert_io: slab release: %s\n",
                                        e2);
                            }
                        }
                    },
                    opts);
                out.append(py::make_tuple(en[i].key_id, en[i].row, t));
            }
        }
        return out;
    }

    static int current_device() {
        int d = 0;
        cudaGetDevice(&d);
        return d;
    }

    std::shared_ptr<void> src_;  /* ei_close on last owner (tensors too) */

    EiSource *src() const { return static_cast<EiSource *>(src_.get()); }
    std::vector<std::unique_ptr<std::string>> names_;
    std::vector<EiKeySpec> geoms_;
    std::unordered_map<std::string, uint32_t> ids_;
    uint32_t next_layer_id_ = 1;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("abi_version", []() { return EI_ABI_VERSION; });
    py::class_<BatchLease, std::shared_ptr<BatchLease>>(m, "BatchLease")
        .def("next_ready", &BatchLease::next_ready)
        .def("active_count", &BatchLease::active_count);
    py::class_<Engine>(m, "Engine")
        .def(py::init<int, const std::string &, const std::string &, uint64_t,
                      int>(),
             py::arg("fd"), py::arg("label"), py::arg("backend") = "auto",
             py::arg("slab_bytes") = 0, py::arg("ring_depth") = 0)
        .def("ensure_key", &Engine::ensure_key, py::arg("name"),
             py::arg("base_off"), py::arg("row_bytes"), py::arg("n_rows"))
        .def("register_keys", &Engine::register_keys, py::arg("specs"))
        .def("register_layers", &Engine::register_layers, py::arg("specs"))
        .def("fault", &Engine::fault, py::arg("key_ids"), py::arg("rows"),
             py::arg("gpu"), py::arg("stream") = 0)
        .def("fault_csr", &Engine::fault_csr, py::arg("key_ids"),
             py::arg("offsets_dev_ptr"), py::arg("n_experts"),
             py::arg("n_tokens"), py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0)
        .def("fault_table", &Engine::fault_table, py::arg("key_ids"),
             py::arg("rows"), py::arg("gpu"), py::arg("stream") = 0)
        .def("fault_csr_table", &Engine::fault_csr_table, py::arg("key_ids"),
             py::arg("offsets_dev_ptr"), py::arg("n_experts"),
             py::arg("n_tokens"), py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr"))
        .def("fault_csr_tables", &Engine::fault_csr_tables,
             py::arg("key_ids"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_tables_lease", &Engine::fault_csr_tables_lease,
             py::arg("key_ids"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_tables_lease_async",
             &Engine::fault_csr_tables_lease_async,
             py::arg("key_ids"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_layer_tables_lease_async",
             &Engine::fault_csr_layer_tables_lease_async,
             py::arg("layer_id"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_layer_tables_stream_async",
             &Engine::fault_csr_layer_tables_stream_async,
             py::arg("layer_id"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_blob_tables_lease_async",
             &Engine::fault_csr_blob_tables_lease_async,
             py::arg("blob_key_id"), py::arg("field_off"),
             py::arg("field_len"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("fault_csr_blob_tables_lease",
             &Engine::fault_csr_blob_tables_lease,
             py::arg("blob_key_id"), py::arg("field_off"),
             py::arg("field_len"), py::arg("offsets_dev_ptr"),
             py::arg("n_experts"), py::arg("n_tokens"),
             py::arg("stream") = 0,
             py::arg("gather_ids_dev_ptr") = 0, py::arg("table_dev_ptr"),
             py::arg("rowmap_dev_ptr"))
        .def("csr_census", &Engine::csr_census, py::arg("key_ids"))
        .def("residency_set", &Engine::residency_set, py::arg("key_id"),
             py::arg("row"), py::arg("tier"), py::arg("host_buf"),
             py::arg("dev_buf"), py::arg("len"))
        .def("residency_get", &Engine::residency_get, py::arg("key_id"),
             py::arg("row"))
        .def("residency_clear", &Engine::residency_clear)
        .def("pool_attach", &Engine::pool_attach, py::arg("key_ids"),
             py::arg("field_off"), py::arg("slot_bytes"),
             py::arg("gpu_budget"), py::arg("cpu_budget"))
        .def("pool_prefill", &Engine::pool_prefill, py::arg("pool_handle"),
             py::arg("rows"), py::arg("tier"))
        .def("pool_rows", &Engine::pool_rows, py::arg("pool_handle"),
             py::arg("tier"))
        .def("set_census", &Engine::set_census, py::arg("on"))
        .def("drain_census", &Engine::drain_census)
        .def("set_debug_max_active", &Engine::set_debug_max_active,
             py::arg("max_active"))
        .def("stats", &Engine::stats)
        .def("reset_stats", &Engine::reset_stats)
        .def("trim_slabs", &Engine::trim_slabs)
        .def("backend_name", &Engine::backend_name);
}
