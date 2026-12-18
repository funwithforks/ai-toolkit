#ifndef EXPERT_PREP_H
#define EXPERT_PREP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t ready_seq;
    uint64_t error;
    uint64_t bad_index;
    uint64_t bad_a;
    uint64_t bad_b;
    uint64_t n_rows;
    uint64_t rows[];
} EiCsrRequest;

/* Launch the single-thread CSR prep kernel on cuda_stream. It validates the
 * CSR offsets, writes active rows into the pinned-mapped request buffer
 * (request_dev points at the mapped device alias of that buffer), fences,
 * and publishes ready_seq after all payload writes. */
int ei_prep_csr_request(void *request_dev, const void *offsets_dev,
                        int64_t n_experts, int64_t n_tokens,
                        void *cuda_stream, uint64_t seq,
                        char *errbuf, size_t errbuf_len);

#ifdef __cplusplus
}
#endif

#endif
