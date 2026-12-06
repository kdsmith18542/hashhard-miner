// SPDX-License-Identifier: GPL-3.0-only
// Litecoin-family Scrypt PoW (N=1024, r=1, p=1, 32-byte output) over an
// 80-byte header that is both password and salt (docs/14). One work-item
// per nonce; OpenCL 1.2 only (NVIDIA Pascal).
//
// Inputs: the header as 20 big-endian words (word 19 = nonce, replaced
// per work-item), the nonce base, and the top 32 bits of the share target
// (big-endian). A work-item whose hash's top word is <= that bound writes
// its nonce to `found` (found[0] = count, nonces from found[1]). The host
// rechecks every candidate on the CPU against the full target.
//
// Scratchpad: N * 128 bytes per work-item, contiguous per work-item.

#define ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))
#define ROTL(x, n) rotate((uint)(x), (uint)(n))
#define BSWAP(x) (as_uint(as_uchar4(x).s3210))

#define SCRYPT_N 1024
#define MAX_FOUND 63

__constant uint K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

static void sha256_iv(uint s[8]) {
    s[0] = 0x6a09e667; s[1] = 0xbb67ae85; s[2] = 0x3c6ef372; s[3] = 0xa54ff53a;
    s[4] = 0x510e527f; s[5] = 0x9b05688c; s[6] = 0x1f83d9ab; s[7] = 0x5be0cd19;
}

// One SHA-256 compression of `w` (16 big-endian words) into `s`.
static void sha256_block(uint s[8], const uint m[16]) {
    uint w[64];
    for (int i = 0; i < 16; i++) w[i] = m[i];
    for (int i = 16; i < 64; i++) {
        uint s0 = ROTR(w[i - 15], 7) ^ ROTR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint s1 = ROTR(w[i - 2], 17) ^ ROTR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
    for (int i = 0; i < 64; i++) {
        uint t1 = h + (ROTR(e, 6) ^ ROTR(e, 11) ^ ROTR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint t2 = (ROTR(a, 2) ^ ROTR(a, 13) ^ ROTR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s[0] += a; s[1] += b; s[2] += c; s[3] += d; s[4] += e; s[5] += f; s[6] += g; s[7] += h;
}

// HMAC outer step: ostate over the 32-byte inner digest.
static void hmac_outer(const uint ostate[8], const uint inner[8], uint out[8]) {
    uint m[16];
    for (int i = 0; i < 8; i++) { out[i] = ostate[i]; m[i] = inner[i]; }
    m[8] = 0x80000000;
    for (int i = 9; i < 15; i++) m[i] = 0;
    m[15] = (64 + 32) * 8;
    sha256_block(out, m);
}

// Salsa20/8 on one 64-byte block held in a vector register (an array
// here would be spilled to slow local memory on NVIDIA).
static uint16 salsa8(const uint16 B) {
    uint16 x = B;
    for (int i = 0; i < 4; i++) {
        x.s4 ^= ROTL(x.s0 + x.sc, 7);  x.s8 ^= ROTL(x.s4 + x.s0, 9);
        x.sc ^= ROTL(x.s8 + x.s4, 13); x.s0 ^= ROTL(x.sc + x.s8, 18);
        x.s9 ^= ROTL(x.s5 + x.s1, 7);  x.sd ^= ROTL(x.s9 + x.s5, 9);
        x.s1 ^= ROTL(x.sd + x.s9, 13); x.s5 ^= ROTL(x.s1 + x.sd, 18);
        x.se ^= ROTL(x.sa + x.s6, 7);  x.s2 ^= ROTL(x.se + x.sa, 9);
        x.s6 ^= ROTL(x.s2 + x.se, 13); x.sa ^= ROTL(x.s6 + x.s2, 18);
        x.s3 ^= ROTL(x.sf + x.sb, 7);  x.s7 ^= ROTL(x.s3 + x.sf, 9);
        x.sb ^= ROTL(x.s7 + x.s3, 13); x.sf ^= ROTL(x.sb + x.s7, 18);
        x.s1 ^= ROTL(x.s0 + x.s3, 7);  x.s2 ^= ROTL(x.s1 + x.s0, 9);
        x.s3 ^= ROTL(x.s2 + x.s1, 13); x.s0 ^= ROTL(x.s3 + x.s2, 18);
        x.s6 ^= ROTL(x.s5 + x.s4, 7);  x.s7 ^= ROTL(x.s6 + x.s5, 9);
        x.s4 ^= ROTL(x.s7 + x.s6, 13); x.s5 ^= ROTL(x.s4 + x.s7, 18);
        x.sb ^= ROTL(x.sa + x.s9, 7);  x.s8 ^= ROTL(x.sb + x.sa, 9);
        x.s9 ^= ROTL(x.s8 + x.sb, 13); x.sa ^= ROTL(x.s9 + x.s8, 18);
        x.sc ^= ROTL(x.sf + x.se, 7);  x.sd ^= ROTL(x.sc + x.sf, 9);
        x.se ^= ROTL(x.sd + x.sc, 13); x.sf ^= ROTL(x.se + x.sd, 18);
    }
    return B + x;
}

// The header words (nonce in word 19) and the HMAC inner/outer states
// keyed by SHA-256(header).
static void hmac_states(__constant const uint* header, const uint nonce, uint hw[20], uint istate[8],
                        uint ostate[8]) {
    for (int i = 0; i < 19; i++) hw[i] = header[i];
    hw[19] = BSWAP(nonce); // header bytes 76..80 hold the nonce little-endian
    // HMAC key: the 80-byte header is longer than 64 bytes -> SHA-256 of it.
    uint key[8], m[16];
    sha256_iv(key);
    sha256_block(key, hw);
    m[0] = hw[16]; m[1] = hw[17]; m[2] = hw[18]; m[3] = hw[19];
    m[4] = 0x80000000;
    for (int i = 5; i < 15; i++) m[i] = 0;
    m[15] = 80 * 8;
    sha256_block(key, m);
    sha256_iv(istate);
    sha256_iv(ostate);
    for (int i = 0; i < 8; i++) m[i] = key[i] ^ 0x36363636;
    for (int i = 8; i < 16; i++) m[i] = 0x36363636;
    sha256_block(istate, m);
    for (int i = 0; i < 8; i++) m[i] = key[i] ^ 0x5c5c5c5c;
    for (int i = 8; i < 16; i++) m[i] = 0x5c5c5c5c;
    sha256_block(ostate, m);
}

// The three stages run as separate kernels so the memory-bound ROMix
// stage carries only its two vectors (high occupancy). X (128 bytes per
// work-item) passes between them in `Xb`, word-major like the scratchpad.

// Stage 1: X = PBKDF2-HMAC-SHA256(header, header, 1, 128).
__kernel void scrypt_pre(__constant const uint* header, const uint nonce_base, __global uint4* Xb) {
    const uint gid = get_global_id(0);
    const uint G = get_global_size(0);
    uint hw[20], istate[8], ostate[8], m[16];
    hmac_states(header, nonce_base + gid, hw, istate, ostate);
    uint ihead[8];
    for (int i = 0; i < 8; i++) ihead[i] = istate[i];
    sha256_block(ihead, hw); // first 64 header bytes, shared by all four blocks
    for (uint blk = 1; blk <= 4; blk++) {
        uint inner[8], outer[8];
        for (int i = 0; i < 8; i++) inner[i] = ihead[i];
        m[0] = hw[16]; m[1] = hw[17]; m[2] = hw[18]; m[3] = hw[19];
        m[4] = blk;
        m[5] = 0x80000000;
        for (int i = 6; i < 15; i++) m[i] = 0;
        m[15] = (64 + 84) * 8;
        sha256_block(inner, m);
        hmac_outer(ostate, inner, outer);
        // scrypt works on little-endian words of the derived bytes.
        Xb[((blk - 1) * 2) * G + gid] = (uint4)(BSWAP(outer[0]), BSWAP(outer[1]), BSWAP(outer[2]), BSWAP(outer[3]));
        Xb[((blk - 1) * 2 + 1) * G + gid] = (uint4)(BSWAP(outer[4]), BSWAP(outer[5]), BSWAP(outer[6]), BSWAP(outer[7]));
    }
}

// Stage 2: ROMix (N = 1024, r = 1). Each work-item's scratchpad is one
// contiguous run (entry k at uint4 offset k * 8): the random reads of the
// second loop then fetch a whole 128-byte block from adjacent sectors
// instead of eight scattered ones (~2x faster on Pascal than a
// grid-interleaved layout).
//
// LOOKUP_GAP (build define, 1/2/4/8): store only every LOOKUP_GAP-th
// entry and recompute the others on demand (time-memory trade-off: a
// fraction of the scratchpad traffic for (LOOKUP_GAP - 1) / 2 extra mixes
// per read on average). The host picks the gap; --autotune measures it.
#ifndef LOOKUP_GAP
#define LOOKUP_GAP 1
#endif
#define SLOTS (SCRYPT_N / LOOKUP_GAP)

__kernel void scrypt_mix(__global uint4* V, __global uint4* Xb) {
    const uint gid = get_global_id(0);
    const uint G = get_global_size(0);
    uint16 B0 = (uint16)(Xb[gid], Xb[G + gid], Xb[2 * G + gid], Xb[3 * G + gid]);
    uint16 B1 = (uint16)(Xb[4 * G + gid], Xb[5 * G + gid], Xb[6 * G + gid], Xb[7 * G + gid]);
    __global uint4* base = V + (size_t)gid * SLOTS * 8;
    for (uint i = 0; i < SCRYPT_N; i++) {
        if (i % LOOKUP_GAP == 0) {
            __global uint4* p = base + (i / LOOKUP_GAP) * 8;
            p[0] = B0.s0123; p[1] = B0.s4567; p[2] = B0.s89ab; p[3] = B0.scdef;
            p[4] = B1.s0123; p[5] = B1.s4567; p[6] = B1.s89ab; p[7] = B1.scdef;
        }
        B0 = salsa8(B0 ^ B1);
        B1 = salsa8(B1 ^ B0);
    }
    for (uint i = 0; i < SCRYPT_N; i++) {
        const uint j = B1.s0 & (SCRYPT_N - 1); // Integerify: first word of B1
        __global const uint4* p = base + (j / LOOKUP_GAP) * 8;
        uint16 C0 = (uint16)(p[0], p[1], p[2], p[3]);
        uint16 C1 = (uint16)(p[4], p[5], p[6], p[7]);
#if LOOKUP_GAP > 1
        // Walk forward from the stored entry to entry j.
        for (uint r = 0; r < j % LOOKUP_GAP; r++) {
            C0 = salsa8(C0 ^ C1);
            C1 = salsa8(C1 ^ C0);
        }
#endif
        B0 ^= C0;
        B1 ^= C1;
        B0 = salsa8(B0 ^ B1);
        B1 = salsa8(B1 ^ B0);
    }
    Xb[gid] = B0.s0123; Xb[G + gid] = B0.s4567; Xb[2 * G + gid] = B0.s89ab; Xb[3 * G + gid] = B0.scdef;
    Xb[4 * G + gid] = B1.s0123; Xb[5 * G + gid] = B1.s4567; Xb[6 * G + gid] = B1.s89ab; Xb[7 * G + gid] = B1.scdef;
}

// Stage 3: digest = PBKDF2-HMAC-SHA256(header, X, 1, 32), as 8 BE words.
static void scrypt_post(__constant const uint* header, const uint nonce, __global const uint4* Xb, const uint gid,
                        const uint G, uint out[8]) {
    uint hw[20], istate[8], ostate[8], m[16];
    hmac_states(header, nonce, hw, istate, ostate);
    uint inner[8];
    for (int i = 0; i < 8; i++) inner[i] = istate[i];
    for (int hb = 0; hb < 2; hb++) {
        for (int q = 0; q < 4; q++) {
            uint4 v = Xb[(hb * 4 + q) * G + gid];
            m[q * 4] = BSWAP(v.x); m[q * 4 + 1] = BSWAP(v.y); m[q * 4 + 2] = BSWAP(v.z); m[q * 4 + 3] = BSWAP(v.w);
        }
        sha256_block(inner, m);
    }
    m[0] = 1;
    m[1] = 0x80000000;
    for (int i = 2; i < 15; i++) m[i] = 0;
    m[15] = (64 + 132) * 8;
    sha256_block(inner, m);
    hmac_outer(ostate, inner, out);
}

__kernel void scrypt_post_search(__constant const uint* header, const uint nonce_base, const uint target_hi,
                                 __global const uint4* Xb, __global volatile uint* found) {
    const uint gid = get_global_id(0);
    const uint nonce = nonce_base + gid;
    uint out[8];
    scrypt_post(header, nonce, Xb, gid, get_global_size(0), out);
    // The digest is a little-endian uint256: its top word is bytes 28..31.
    if (BSWAP(out[7]) <= target_hi) {
        uint slot = atomic_inc(&found[0]);
        if (slot < MAX_FOUND) found[1 + slot] = nonce;
    }
}

// Known-answer path: the full digest of every nonce in the range.
__kernel void scrypt_post_digest(__constant const uint* header, const uint nonce_base, __global const uint4* Xb,
                                 __global uint* digests) {
    const uint gid = get_global_id(0);
    uint out[8];
    scrypt_post(header, nonce_base + gid, Xb, gid, get_global_size(0), out);
    for (int i = 0; i < 8; i++) digests[gid * 8 + i] = out[i];
}
