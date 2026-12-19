#ifndef EXPERT_IO_CUFILE_H
#define EXPERT_IO_CUFILE_H

#include <stddef.h>
#include <stdint.h>

struct EiCufileSource;
struct EiCufileChunk;

struct EiCufileRange {
    void *dev_base;
    uint64_t file_off;
    uint64_t dev_off;
    uint64_t len;
};

bool ei_cufile_open(int fd, const char *label, EiCufileSource **out, char *eb,
                    size_t ebn);
void ei_cufile_close(EiCufileSource *src);
bool ei_cufile_register_buffer(EiCufileSource *src, void *dev, size_t bytes,
                               char *eb, size_t ebn);
void ei_cufile_deregister_buffer(EiCufileSource *src, void *dev);
void ei_cufile_print_props(EiCufileSource *src, const char *label);
bool ei_cufile_sync(EiCufileSource *src, char *eb, size_t ebn);
bool ei_cufile_key_aligned(uint64_t base_off, uint64_t row_bytes);
bool ei_cufile_slab_aligned(const void *dev, size_t bytes);
bool ei_cufile_size_aligned(uint64_t bytes);
bool ei_cufile_chunk_submit(EiCufileSource *src, const EiCufileRange *ranges,
                            size_t n_ranges, EiCufileChunk **out,
                            void **out_stream, char *eb, size_t ebn);
bool ei_cufile_chunk_check(EiCufileChunk *chunk, char *eb, size_t ebn);
void ei_cufile_chunk_free(EiCufileChunk *chunk);

#endif
