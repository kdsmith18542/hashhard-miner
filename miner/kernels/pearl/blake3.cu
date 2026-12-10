// Keyed BLAKE3 tree over a zero-padded byte matrix (Pearl commitments).
#include <stdint.h>
#include "blake3.cuh"

// One thread per 1024-byte chunk: its chaining value (chunk counter = index).
// Bytes at or past `len` read as zero (pad_to_chunk_boundary).
extern "C" __global__ void pearl_b3_chunks(const uint8_t *__restrict__ data, unsigned long long len,
                                           unsigned int chunks, const uint32_t *__restrict__ key,
                                           uint32_t *__restrict__ cvs) {
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    uint32_t cv[8], m[16], out[16];
#pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = key[i];
    const unsigned long long base = (unsigned long long)c * 1024;
#pragma unroll 1
    for (int b = 0; b < 16; b++) {
        const unsigned long long off = base + b * 64;
        if (off + 64 <= len) {
            const uint4 *p = (const uint4 *)(data + off);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const uint4 v = __ldg(p + q);
                m[4 * q] = v.x; m[4 * q + 1] = v.y; m[4 * q + 2] = v.z; m[4 * q + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int w = 0; w < 16; w++) {
                uint32_t word = 0;
                for (int y = 0; y < 4; y++) {
                    const unsigned long long i = off + 4 * w + y;
                    if (i < len) word |= (uint32_t)data[i] << (8 * y);
                }
                m[w] = word;
            }
        }
        const uint32_t flags = B3_KEYED_HASH | (b == 0 ? B3_CHUNK_START : 0u) | (b == 15 ? B3_CHUNK_END : 0u);
        b3_compress(cv, m, c, 64, flags, out);
#pragma unroll
        for (int i = 0; i < 8; i++) cv[i] = out[i];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) cvs[(size_t)c * 8 + i] = cv[i];
}

// One tree level: out[i] = parent(in[2i], in[2i+1]), an odd last node is
// carried up unchanged; `root` sets the ROOT flag (the final pair).
extern "C" __global__ void pearl_b3_parents(const uint32_t *__restrict__ in, unsigned int n,
                                            const uint32_t *__restrict__ key, uint32_t *__restrict__ out,
                                            int root) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n + 1) / 2) return;
    if (2 * i + 1 < n) {
        uint32_t cv[8], m[16], o[16];
#pragma unroll
        for (int w = 0; w < 8; w++) cv[w] = key[w];
#pragma unroll
        for (int w = 0; w < 16; w++) m[w] = in[(size_t)2 * i * 8 + w];
        b3_compress(cv, m, 0, 64, B3_PARENT | B3_KEYED_HASH | (root ? B3_ROOT : 0u), o);
#pragma unroll
        for (int w = 0; w < 8; w++) out[(size_t)i * 8 + w] = o[w];
    } else {
#pragma unroll
        for (int w = 0; w < 8; w++) out[(size_t)i * 8 + w] = in[(size_t)2 * i * 8 + w];
    }
}
