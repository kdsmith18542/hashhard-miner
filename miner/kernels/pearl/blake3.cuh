// BLAKE3 compression for Pearl kernels (one 64-byte block).
#pragma once
#include <stdint.h>

#define B3_CHUNK_START 1u
#define B3_CHUNK_END 2u
#define B3_PARENT 4u
#define B3_ROOT 8u
#define B3_KEYED_HASH 16u

__device__ __constant__ uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};

__device__ __forceinline__ uint32_t b3_rotr(uint32_t x, int n) { return __funnelshift_r(x, x, n); }

#define B3_G(a, b, c, d, x, y)                         \
    a = a + b + (x); d = b3_rotr(d ^ a, 16);           \
    c = c + d;       b = b3_rotr(b ^ c, 12);           \
    a = a + b + (y); d = b3_rotr(d ^ a, 8);            \
    c = c + d;       b = b3_rotr(b ^ c, 7);

// out[0..8] = chaining value (out[8..16] = extended output words).
__device__ __forceinline__ void b3_compress(const uint32_t cv[8], const uint32_t block[16],
                                            uint64_t counter, uint32_t block_len,
                                            uint32_t flags, uint32_t out[16]) {
    uint32_t s[16] = {cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                      0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                      (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags};
    uint32_t m[16];
#pragma unroll
    for (int i = 0; i < 16; i++) m[i] = block[i];
#pragma unroll
    for (int r = 0; r < 7; r++) {
        B3_G(s[0], s[4], s[8], s[12], m[0], m[1]);
        B3_G(s[1], s[5], s[9], s[13], m[2], m[3]);
        B3_G(s[2], s[6], s[10], s[14], m[4], m[5]);
        B3_G(s[3], s[7], s[11], s[15], m[6], m[7]);
        B3_G(s[0], s[5], s[10], s[15], m[8], m[9]);
        B3_G(s[1], s[6], s[11], s[12], m[10], m[11]);
        B3_G(s[2], s[7], s[8], s[13], m[12], m[13]);
        B3_G(s[3], s[4], s[9], s[14], m[14], m[15]);
        if (r < 6) {
            uint32_t t[16] = {m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13],
                              m[1], m[11], m[12], m[5], m[9], m[14], m[15], m[8]};
#pragma unroll
            for (int i = 0; i < 16; i++) m[i] = t[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        out[i] = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}
