// Pearl signal generation and noise (zk-pow v2 pearl_noise.rs, bit-exact).
#include <stdint.h>
#include "blake3.cuh"

#define PK 32      // K-panel width of the GEMM's input layout (gemm_dp4a.cu)
#define NRANK 128  // noise rank

// ---- Philox4x32-10 ---------------------------------------------------------
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
#pragma unroll
    for (int r = 0; r < 10; r++) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += 0x9E3779B9u;
        k.y += 0xBB67AE85u;
    }
    return c;
}

__device__ __forceinline__ uint32_t signal_byte(uint32_t x) {
    // Uniform-ish in [-64, 64] (the miner's own choice: any values in range
    // are valid; only the commitment binds them).
    return (uint32_t)(uint8_t)(int8_t)((int)__umulhi(x, 129u) - 64);
}

// Signal matrix (len bytes, a multiple of 16): 16 bytes per thread from four
// Philox blocks; counter = (16-byte group index, stream).
extern "C" __global__ void pearl_gen_signal(int8_t *out, unsigned long long len, uint32_t key0,
                                            uint32_t key1, uint32_t stream_lo, uint32_t stream_hi) {
    const unsigned long long groups = len / 16;
    for (unsigned long long g = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; g < groups;
         g += (unsigned long long)gridDim.x * blockDim.x) {
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const unsigned long long ctr = g * 4 + q;
            const uint4 r = philox4x32_10(make_uint4((uint32_t)ctr, (uint32_t)(ctr >> 32), stream_lo, stream_hi),
                                          make_uint2(key0, key1));
            w[q] = signal_byte(r.x) | signal_byte(r.y) << 8 | signal_byte(r.z) << 16 | signal_byte(r.w) << 24;
        }
        *(uint4 *)(out + g * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// ---- get_random_hash(index, label, key, prepend) ----------------------------
// Keyed BLAKE3 of 64 bytes: eight i32 slots (slot `prepend` = 1 + index),
// then the 32-byte label.
__device__ __forceinline__ void random_hash(uint32_t index, const uint32_t *label, const uint32_t *key,
                                            int prepend, uint32_t out8[8]) {
    uint32_t m[16], cv[8], o[16];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        m[i] = (i == prepend) ? 1u + index : 0u;
        m[8 + i] = label[i];
        cv[i] = key[i];
    }
    b3_compress(cv, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED_HASH, o);
#pragma unroll
    for (int i = 0; i < 8; i++) out8[i] = o[i];
}

// generate_uniform_random_matrix: rows x 128 int8 in [-32, 31]; one thread
// per 32-byte hash block (block b covers flat bytes 32b .. 32b+31).
extern "C" __global__ void pearl_uniform(const uint32_t *__restrict__ label, const uint32_t *__restrict__ key,
                                         unsigned int rows, int8_t *__restrict__ out) {
    const unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= rows * (NRANK / 32)) return;
    uint32_t h[8];
    random_hash(b, label, key, 0, h);
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t x = 0;
#pragma unroll
        for (int y = 0; y < 4; y++) {
            const uint32_t byte = (h[i] >> (8 * y)) & 63u;
            x |= ((uint32_t)(uint8_t)(int8_t)((int)byte - 32)) << (8 * y);
        }
        w[i] = x;
    }
    uint4 *o = (uint4 *)(out + (size_t)b * 32);
    o[0] = make_uint4(w[0], w[1], w[2], w[3]);
    o[1] = make_uint4(w[4], w[5], w[6], w[7]);
}

// generate_permutation_matrix: k pairs (first, second); one thread per hash
// (8 lines each).
extern "C" __global__ void pearl_perm(const uint32_t *__restrict__ label, const uint32_t *__restrict__ key,
                                      unsigned int k, uint32_t *__restrict__ out) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (k + 7) / 8) return;
    uint32_t h[8];
    random_hash(i, label, key, 1, h);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const unsigned int line = i * 8 + j;
        if (line >= k) break;
        const uint32_t first = h[j] & (NRANK - 1);
        const uint32_t second = first ^ (1u + __umulhi(NRANK - 1, h[j]));
        out[2 * line] = first;
        out[2 * line + 1] = second;
    }
}

// out = signal + E[row] * perm, written in the GEMM's K-panel layout:
// noise[row][kk] = E[row][perm[kk].first] - E[row][perm[kk].second].
// One thread per 16 bytes.
extern "C" __global__ void pearl_noise_apply(const int8_t *__restrict__ sig, const int8_t *__restrict__ e,
                                             const uint32_t *__restrict__ perm, int8_t *__restrict__ out,
                                             unsigned int rows, unsigned int k, int rot) {
    const unsigned long long chunks = (unsigned long long)rows * (k / 16);
    for (unsigned long long c = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; c < chunks;
         c += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned int r = (unsigned int)(c / (k / 16));
        const unsigned int kk = (unsigned int)(c % (k / 16)) * 16;
        const uint4 s = __ldg((const uint4 *)(sig + (size_t)r * k + kk));
        const uint32_t sw[4] = {s.x, s.y, s.z, s.w};
        const int8_t *er = e + (size_t)r * NRANK;
        uint32_t ow[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t x = 0;
#pragma unroll
            for (int y = 0; y < 4; y++) {
                const unsigned int col = kk + 4 * q + y;
                const uint2 p = __ldg((const uint2 *)(perm + 2 * col));
                const int v = (int)(int8_t)(sw[q] >> (8 * y)) + (int)__ldg(er + p.x) - (int)__ldg(er + p.y);
                x |= ((uint32_t)(uint8_t)(int8_t)v) << (8 * y);
            }
            ow[q] = x;
        }
        // rot (Bᵀ only): words rotated by two within the chunk, the order
        // the GEMM kernels pair against A.
        *(uint4 *)(out + (size_t)(kk / PK) * rows * PK + (size_t)r * PK + kk % PK) =
            rot ? make_uint4(ow[2], ow[3], ow[0], ow[1]) : make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}
