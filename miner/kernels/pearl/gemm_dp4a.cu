// Pearl noisy GEMM with jackpot folding (DP4A, sm_61+).
//
// Inputs: noised A (m x k) and noised B^T (n x k), int8, in K-panel layout:
// byte (row, kk) is at (kk / PK) * rows * PK + row * PK + kk % PK, so one
// block's stage is one contiguous run (row-major with a 64 KiB row stride
// thrashes DRAM pages: half the throughput at K = 65536). One thread owns one jackpot tile: 8 rows
// (off + {0,1,8,9,16,17,24,25}) x 16 columns (off + 8j). A 256-thread block
// covers 128 rows (4 row periods x 4 row tiles) x 256 columns (2 column
// periods x 8 column tiles), so every tile lives inside one block.
#include <stdint.h>
#include "blake3.cuh"

#define BM 128
#define BN 256
#define PK 32              // k bytes per panel of the input layout
#ifndef NP
#define NP 1               // panels per shared-memory stage
#endif
#define KS (PK * NP)       // k bytes per stage
#define KC (KS / 16)       // int4 chunks per row per stage
#ifndef SWAP
#define SWAP 0             // 1: threads of a warp share columns, not rows
#endif
#define RANK 128
#define LROT 13

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) { return __funnelshift_l(x, x, n); }

extern "C" __global__ void __launch_bounds__(256, 1)
pearl_gemm(const int8_t *__restrict__ A, const int8_t *__restrict__ Bt, int m, int n, int k,
           const uint32_t *__restrict__ key, const uint32_t *__restrict__ bound,
           uint32_t *hit_count, uint32_t *hits, uint32_t max_hits,
           uint32_t *jackpots, int want_jackpots) {
    __shared__ int4 As[2][KC][BM];
    __shared__ int4 Bs[2][KC][BN];

    const int t = threadIdx.x;
#if SWAP
    const int trt = t & 15, tct = t >> 4;
#else
    const int trt = t >> 4, tct = t & 15;
#endif
    const int rb = blockIdx.y * BM, cb = blockIdx.x * BN;
    const int lr0 = (trt >> 2) * 32 + (trt & 3) * 2;
    const int lc0 = (tct >> 3) * 128 + (tct & 7);
    const int ROFF[8] = {0, 1, 8, 9, 16, 17, 24, 25};

    uint32_t jp[16];  // local memory: indexed by a block-uniform step
#pragma unroll
    for (int i = 0; i < 16; i++) jp[i] = 0;

    int acc[8][16];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 16; j++) acc[i][j] = 0;

    // Global -> shared. Panel p of a stage: A is BM*2 int4 (one per thread),
    // B is BN*2 (two per thread); int4 c of a panel is row c/2, half c%2.
    const int8_t *ga = A + (size_t)rb * PK + t * 16;
    const int8_t *gb = Bt + (size_t)cb * PK + t * 16;
    const size_t a_panel = (size_t)m * PK, b_panel = (size_t)n * PK;
    int4 pa[NP], pb[NP][2];
#define LOAD_STAGE(st)                                                         \
    _Pragma("unroll") for (int p = 0; p < NP; p++) {                           \
        const size_t pp = (size_t)(st) * NP + p;                               \
        pa[p] = *(const int4 *)(ga + pp * a_panel);                            \
        pb[p][0] = *(const int4 *)(gb + pp * b_panel);                         \
        pb[p][1] = *(const int4 *)(gb + pp * b_panel + 256 * 16);              \
    }
#define STORE_STAGE(bf)                                                        \
    _Pragma("unroll") for (int p = 0; p < NP; p++) {                           \
        As[bf][p * 2 + (t & 1)][t >> 1] = pa[p];                               \
        Bs[bf][p * 2 + (t & 1)][t >> 1] = pb[p][0];                            \
        Bs[bf][p * 2 + (t & 1)][128 + (t >> 1)] = pb[p][1];                    \
    }
    LOAD_STAGE(0);
    STORE_STAGE(0);
    __syncthreads();

    const int stages = k / KS;
    for (int s = 0; s < stages; s++) {
        const int buf = s & 1;
        if (s + 1 < stages) {
            LOAD_STAGE(s + 1);
        }
#pragma unroll
        for (int h = 0; h < KC; h++) {
            int4 a[8];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[buf][h][lr0 + ROFF[i]];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int4 b = Bs[buf][h][lc0 + 8 * j];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int c = acc[i][j];  // B is k-word rotated (pearl_panelize)
                    c = __dp4a(a[i].x, b.z, c);
                    c = __dp4a(a[i].y, b.w, c);
                    c = __dp4a(a[i].z, b.x, c);
                    c = __dp4a(a[i].w, b.y, c);
                    acc[i][j] = c;
                }
            }
        }
        const int kdone = (s + 1) * KS;
        if (kdone % RANK == 0) {
            uint32_t fold = 0;
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 16; j++) fold ^= (uint32_t)acc[i][j];
            const int w = (kdone / RANK - 1) & 15;
            jp[w] = rotl32(jp[w], LROT) ^ fold;
        }
        if (s + 1 < stages) {
            STORE_STAGE(buf ^ 1);
        }
        __syncthreads();
    }

    // Tile id in oracle order.
    const int R = rb + lr0, C = cb + lc0;
    const uint32_t rt = (uint32_t)((R >> 5) * 4 + ((R & 31) >> 1));
    const uint32_t ct = (uint32_t)((C >> 7) * 8 + (C & 127));
    const uint32_t id = rt * (uint32_t)(n / 16) + ct;

    uint32_t msg[16], cv[8], out[16];
#pragma unroll
    for (int i = 0; i < 16; i++) msg[i] = jp[i];
    if (want_jackpots) {
#pragma unroll
        for (int i = 0; i < 16; i++) jackpots[(size_t)id * 16 + i] = msg[i];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = key[i];
    b3_compress(cv, msg, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED_HASH, out);
    // Little-endian U256 compare: word 7 is most significant.
    bool le = true;
#pragma unroll
    for (int i = 7; i >= 0; i--) {
        if (out[i] != bound[i]) { le = out[i] < bound[i]; break; }
    }
    if (le) {
        const uint32_t slot = atomicAdd(hit_count, 1u);
        if (slot < max_hits) hits[slot] = id;
    }
}

// Half-tile kernels: a thread owns 8 rows x 8 columns (half of one tile's
// 16 columns); its partner (lane ^ 8) owns the other half and the two folds
// combine with one shuffle per 128 k. A block covers ROWS rows x 128 columns
// (one column period) with 2*ROWS threads at <= 128 registers. The GEMM is
// bound by L2->SM bandwidth; the 256-row block moves 25 % less per MAC but
// runs one block per SM, and its barriers then cost more than that saves on
// the GTX 1080, so the 128-row block (2 per SM) is the default.
#define HBN 128
#define HKC 2  // int4 chunks per row per stage (one 32-byte panel)

// One 16-byte k chunk from shared A chunk `as` and B chunk `bs`.
__device__ __forceinline__ void h_chunk(int (&acc)[8][8], const int4 *as, const int4 *bs, int lr0, int lc0) {
    const int ROFF[8] = {0, 1, 8, 9, 16, 17, 24, 25};
    int4 a[8];
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = as[lr0 + ROFF[i]];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int4 b = bs[lc0 + 8 * j];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            // B's K-panel copy stores each 16-byte chunk's words rotated by
            // two (pearl_panelize / pearl_noise_apply with rot), so A word w
            // (register bank w) meets B in bank w+2: fewer bank conflicts.
            int c = acc[i][j];
            c = __dp4a(a[i].x, b.z, c);
            c = __dp4a(a[i].y, b.w, c);
            c = __dp4a(a[i].z, b.x, c);
            c = __dp4a(a[i].w, b.y, c);
            acc[i][j] = c;
        }
    }
}

template <int ROWS>
__device__ __forceinline__ void gemm_h(const int8_t *__restrict__ A, const int8_t *__restrict__ Bt, int m, int n,
                                       int k, const uint32_t *__restrict__ key, const uint32_t *__restrict__ bound,
                                       uint32_t *hit_count, uint32_t *hits, uint32_t max_hits, uint32_t *jackpots,
                                       int want_jackpots) {
    constexpr int THREADS = 2 * ROWS;
    __shared__ int4 As[2][HKC][ROWS];
    __shared__ int4 Bs[2][HKC][HBN];

    const int t = threadIdx.x;
    const int trt = t >> 4, tcol = t & 15;
    const int ctl = tcol & 7, half = tcol >> 3;
    const int rb = blockIdx.y * ROWS, cb = blockIdx.x * HBN;
    const int lr0 = (trt >> 2) * 32 + (trt & 3) * 2;
    const int lc0 = ctl + 64 * half;  // columns lc0 + 8j, j < 8

    uint32_t jp[16];  // local memory: indexed by a block-uniform step
#pragma unroll
    for (int i = 0; i < 16; i++) jp[i] = 0;
    int acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0;

    // One panel per stage: A is ROWS*2 int4 (one per thread), B is 256 int4
    // (threads < 256). int4 c of a panel block is row c/2, half c%2.
    const bool loads_b = (THREADS == HBN * HKC) || t < HBN * HKC;
    const int8_t *ga = A + (size_t)rb * PK + t * 16;
    const int8_t *gb = Bt + (size_t)cb * PK + (loads_b ? t : 0) * 16;
    const size_t a_panel = (size_t)m * PK, b_panel = (size_t)n * PK;
    int4 pa, pb = make_int4(0, 0, 0, 0);
    auto load = [&](int st) {
        pa = *(const int4 *)(ga + (size_t)st * a_panel);
        if (loads_b) pb = *(const int4 *)(gb + (size_t)st * b_panel);
    };
    auto store = [&](int bf) {
        As[bf][t & 1][t >> 1] = pa;
        if (loads_b) Bs[bf][t & 1][t >> 1] = pb;
    };
    load(0);
    store(0);
    __syncthreads();

    // Register pipeline: stage s+1's data (loaded during stage s-1) is stored
    // mid-stage, then stage s+2 is loaded; the loads' consumer is past the
    // next barrier and half a stage of compute (ptxas sinks loads next to
    // their use, which otherwise exposes the full latency every stage).
    const int stages = k / PK;
    if (stages > 1) load(1);
    for (int s = 0; s < stages; s++) {
        const int buf = s & 1;
        h_chunk(acc, As[buf][0], Bs[buf][0], lr0, lc0);
        if (s + 1 < stages) store(buf ^ 1);
        if (s + 2 < stages) load(s + 2);
        h_chunk(acc, As[buf][1], Bs[buf][1], lr0, lc0);
        const int kdone = (s + 1) * PK;
        if (kdone % RANK == 0) {
            uint32_t fold = 0;
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) fold ^= (uint32_t)acc[i][j];
            fold ^= __shfl_xor_sync(0xffffffffu, fold, 8);
            const int w = (kdone / RANK - 1) & 15;
            jp[w] = rotl32(jp[w], LROT) ^ fold;
        }
        __syncthreads();
    }
    (void)THREADS;
    if (half) return;

    const int R = rb + lr0, C = cb + ctl;
    const uint32_t rt = (uint32_t)((R >> 5) * 4 + ((R & 31) >> 1));
    const uint32_t ct = (uint32_t)((C >> 7) * 8 + (C & 127));
    const uint32_t id = rt * (uint32_t)(n / 16) + ct;
    uint32_t cv[8], out[16];
    if (want_jackpots) {
#pragma unroll
        for (int i = 0; i < 16; i++) jackpots[(size_t)id * 16 + i] = jp[i];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = key[i];
    b3_compress(cv, jp, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT | B3_KEYED_HASH, out);
    bool le = true;
#pragma unroll
    for (int i = 7; i >= 0; i--) {
        if (out[i] != bound[i]) { le = out[i] < bound[i]; break; }
    }
    if (le) {
        const uint32_t slot = atomicAdd(hit_count, 1u);
        if (slot < max_hits) hits[slot] = id;
    }
}

#define GEMM_H_ARGS                                                                                  \
    const int8_t *__restrict__ A, const int8_t *__restrict__ Bt, int m, int n, int k,                \
        const uint32_t *__restrict__ key, const uint32_t *__restrict__ bound, uint32_t *hit_count,   \
        uint32_t *hits, uint32_t max_hits, uint32_t *jackpots, int want_jackpots
#define GEMM_H_PASS A, Bt, m, n, k, key, bound, hit_count, hits, max_hits, jackpots, want_jackpots

extern "C" __global__ void __launch_bounds__(256, 2) pearl_gemm_h(GEMM_H_ARGS) { gemm_h<128>(GEMM_H_PASS); }
extern "C" __global__ void __launch_bounds__(512, 1) pearl_gemm_h256(GEMM_H_ARGS) { gemm_h<256>(GEMM_H_PASS); }

// Row-major (rows x k) -> K-panel layout; one thread per 16 bytes.
// K-panel layout; rot (Bᵀ only) rotates each 16-byte chunk's words by two,
// the order the GEMM kernels pair against A.
extern "C" __global__ void pearl_panelize(const int8_t *__restrict__ src, int8_t *__restrict__ dst,
                                          int rows, int k, int rot) {
    const unsigned long long chunks = (unsigned long long)rows * (k / 16);
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < chunks;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const int r = (int)(i / (k / 16));
        const int kk = (int)(i % (k / 16)) * 16;
        const int4 v = *(const int4 *)(src + (size_t)r * k + kk);
        *(int4 *)(dst + (size_t)(kk / PK) * rows * PK + (size_t)r * PK + kk % PK) =
            rot ? make_int4(v.z, v.w, v.x, v.y) : v;
    }
}

// Deterministic int8 fill in [-127, 127] (bench and tests only).
extern "C" __global__ void pearl_fill(int8_t *p, unsigned long long len, uint32_t seed) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < len;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 0x9E3779B1u ^ (uint32_t)(i >> 32) * 0x85EBCA77u ^ seed;
        x ^= x >> 15; x *= 0x2C1B3C6Du; x ^= x >> 12; x *= 0x297A2D39u; x ^= x >> 15;
        p[i] = (int8_t)((int)(x % 255u) - 127);
    }
}
