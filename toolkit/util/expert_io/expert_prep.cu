#include "expert_prep.h"

#include <cuda_runtime.h>

#include <cstdio>

__global__ void prep_csr_kernel(const int64_t *offs, int64_t n_experts,
                                int64_t n_tokens, EiCsrRequest *req,
                                uint64_t seq) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    req->error = 0;
    req->bad_index = 0;
    req->bad_a = 0;
    req->bad_b = 0;
    req->n_rows = 0;
    if (offs[0] != 0) {
        req->error = 1;
        req->bad_a = (uint64_t)offs[0];
        __threadfence_system();
        req->ready_seq = seq;
        return;
    }
    uint64_t nrows = 0;
    for (int64_t i = 0; i < n_experts; i++) {
        const int64_t a = offs[i];
        const int64_t b = offs[i + 1];
        if (b < a) {
            req->error = 2;
            req->bad_index = (uint64_t)i;
            req->bad_a = (uint64_t)a;
            req->bad_b = (uint64_t)b;
            break;
        }
        if (b > a) req->rows[nrows++] = (uint64_t)i;
    }
    if (!req->error && offs[n_experts] != n_tokens) {
        req->error = 3;
        req->bad_a = (uint64_t)offs[n_experts];
        req->bad_b = (uint64_t)n_tokens;
    }
    req->n_rows = nrows;
    __threadfence_system();
    req->ready_seq = seq;
}

extern "C" int ei_prep_csr_request(void *request_dev, const void *offsets_dev,
                                   int64_t n_experts, int64_t n_tokens,
                                   void *cuda_stream, uint64_t seq,
                                   char *errbuf, size_t errbuf_len) {
    if (!request_dev || !offsets_dev || n_experts <= 0 || n_tokens < 0) {
        if (errbuf && errbuf_len)
            snprintf(errbuf, errbuf_len,
                     "expert_io: prep_csr_request: bad arguments");
        return -1;
    }
    prep_csr_kernel<<<1, 1, 0, (cudaStream_t)cuda_stream>>>(
        static_cast<const int64_t *>(offsets_dev), n_experts, n_tokens,
        static_cast<EiCsrRequest *>(request_dev), seq);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        if (errbuf && errbuf_len)
            snprintf(errbuf, errbuf_len, "expert_io: prep_csr_kernel: %s",
                     cudaGetErrorString(ce));
        return -1;
    }
    return 0;
}
