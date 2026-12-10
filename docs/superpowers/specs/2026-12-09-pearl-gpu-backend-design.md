# Pearl (PRL) GPU backend for hashhard-miner — design

Status: **approved by the operator 2026-12-09** ("approve it, pascal-only first release is fine we
will rent other gpus later to test other cards").
Date: 2026-12-09. Supersedes the work list in `hashhard/docs/16-phase-plan.md` §6.4
(PR1–PR6) where they differ; see "Changes to §6.4" below.

## 1. Intent

Let miners choose Pearl in HashHard Miner (`--algo pearlhash` in the CLI, "Pearl" in the
GUI) and mine to HashHard's live Pearl pool `stratum+tcp://hashhard.cc:3350`, using **our
own GPU code** with no third-party dev fee. The operator chose this route (option B, D-P2
"build") over wrapping OneZeroMiner/SRBMiner on 2026-12-09.

What success looks like: on the operator's GTX 1080 the backend earns at least as much pool
credit per second as OneZeroMiner 1.8.7 does on the same card (D-P2's ship bar), and the
GUI treats Pearl like Scrypt and LuckyHash (profiles, start/stop, hashrate, shares, thermal
guard).

## 2. Goals, non-goals, anti-goals

Goals
- `--algo pearlhash` in the CLI, with `--bench`, `--kat` and `--json` working as for the
  other algorithms.
- A Pearl profile in the GUI, with a HashHard pool preset (`hashhard.cc:3350`) and a wallet field that checks
  `prl1p…` Taproot addresses.
- A CUDA backend for NVIDIA Pascal (sm_61, DP4A int8), tuned on the GTX 1080.
- A Rust client for the pool's plain-proof dialect (the one `hh-stratum/src/pearl_server.rs`
  speaks to OneZeroMiner and SRBMiner).
- A CPU reference that is bit-exact with `zk_pow::v2::mine` and is the test oracle for the
  GPU kernel.

Non-goals (this version)
- AMD GPUs and OpenCL for Pearl. Our existing OpenCL path stays for Scrypt/LuckyHash only.
- Tensor-core int8 (sm_75+) and FP8/cert v4. They can follow once the Pascal path ships
  (see §9, open question Q2).
- CPU mining of Pearl for real. The CPU path is a reference and test tool only.
- Local ZK proving. The plain-proof dialect makes the pool prove blocks, so the miner never
  proves (this drops §6.4 PR3).
- The ZK-certificate Stratum dialect (`mining.submit [.., certificate_hex]`). Other Pearl pools
  that speak only that dialect are out of scope.
- Mixture-of-experts (MoE) mining configurations.

Anti-goals (failure even if it "works")
- Shipping a Pearl backend that earns less than OneZeroMiner on the same card. Below the
  bar we do not ship it in a release (D-P2).
- Any all-core CPU load on the operator's desktop: tests and tuning are GPU-only, and CPU
  test runs use small matrix sizes on few threads (stock cooler, >90 °C under CPU proving).
- Copying code from `Muskwak/Open-Pearl-Miner` (2% dev-fee licence, D-P1) or from closed miners.
- Breaking the Scrypt/LuckyHash sidecars or the CPU-only build for users without NVIDIA.

## 3. Constraints and facts the design rests on

From reading `zk-pow` v2 (`src/v2/mine.rs`, `circuit/pearl_noise.rs`, `api/sanity_checks.rs`,
pinned rev `c205b5e`, the same rev `hh-pearl` uses) and the pool:

1. **One mining attempt** (one `try_mine_one`):
   - Draw random int7 matrices A (m×k) and B (k×n), values in [-64, 64].
   - `job_key = blake3(header_bytes ‖ config_bytes)`.
   - Commit: `hash_A = blake3_keyed(job_key, pad(A row-major))`,
     `hash_B = blake3_keyed(job_key, pad(Bᵀ row-major))`. The seeds come from those two
     hashes with `SeedDerivation::Salted` (mainnet, cert v3), which also binds m and n.
   - Noise, rank r = 128: `noise_A = E_AL · E_AR`, where E_AL is m×r with uniform values in
     [-32, 31] and E_AR is a sparse ±1 "permutation" (each k column has one +1 and one −1).
     So `noise_A[i][l] = E_AL[i][p1(l)] − E_AL[i][p2(l)]`, which lies in [-63, 63]; noise_B is
     built the same way. **Therefore A + noise_A and B + noise_B fit in int8**: the GEMM can run
     on DP4A directly over the noised int8 matrices, with no low-rank correction terms.
   - Noisy GEMM C = (A+N_A)(B+N_B) with int32 accumulators. Output elements are grouped
     into tiles by `rows_pattern` × `cols_pattern` (e.g. rows {o, o+8, o+64, o+72} × 8 columns
     = 32 elements per tile). After every r = 128 steps along k, each tile XOR-folds its
     32 **running** (not reset) accumulators into one u32 and mixes it into
     `jackpot[(step/r − 1) % 16] = rotl(jackpot[..], 13) ^ fold`.
   - After k steps, each tile gives `jackpot_hash = compute_jackpot_hash(jackpot, a_noise_seed)`.
     A share is found when `jackpot_hash ≤ bound(share_bits, config)`.
   - The submitted PlainProof holds m, n, k, r and Merkle multi-proofs (keyed BLAKE3 tree,
     1024-byte chunks) for the tile's rows of A and columns of B (rows of Bᵀ), built from the
     **un-noised** matrices.
2. **Work units are multiply-adds.** The share bound is scaled by
   `tile_size × dot_product_length`, so pool "work/s" ≈ int8 MAC/s. OneZeroMiner's
   13.7–15.3 TH/s on the 1080 is ≈ 1.4–1.5e13 MAC/s. The card's DP4A peak is about
   2560 cores × ~1.9 GHz × 4 ≈ 1.9e13 MAC/s, so **the bar is ~75–80 % of DP4A peak**.
3. At OneZeroMiner's sizes (m 2560, n 24576, k 65536) one attempt is 4.1e12 MACs (~0.27 s at
   the bar), with 1.97 M tiles. A is 168 MB and Bᵀ is 1.6 GB of int8; the 1080 has 8 GB.
4. Changing only A per attempt is valid: every seed changes because hash_A does, so all noise
   changes. B and hash_B (1.6 GB of hashing) can be **kept for the whole job** and only
   re-noised. Per attempt this leaves: generate A, hash A (168 MB), derive seeds, noise A and
   B, then the GEMM.
5. The pool (port 3350, `pearl_server.rs` plain dialect):
   - `mining.authorize {wallet, worker, encoding:["zstd",…], type?}` → ack (may carry
     `encoding`), then `mining.notify {header (76-byte hex), height, job_id, target (hex)}`.
   - `mining.submit {job_id, plain_proof}`, where plain_proof is base64 of bincode
     (fixint) bytes, optionally zstd. The pool accepts proofs up to 6 MB raw / 8 M base64 chars.
   - Vardiff aims at about 30 s per share and changes the target only through a new notify.
     Reject codes: 21 stale, 22 duplicate, 23 low difficulty / rank penalty, 25 bad
     input, 26 invalid, 27 unauthorized.
   - Cert v1–v3 only; mainnet mines v3 and `Fp8ForkHeight` is unset.
6. Licences: `zk-pow`/`pearl-blake3` are ISC (D-P1), compatible with our GPL-3.0-only;
   keep their notices.
7. The local toolchain has `nvcc`, NVIDIA driver 580.196.07 and a GTX 1080 (max SM clock
   2025 MHz). Users need only the NVIDIA driver (`libcuda.so`), not the CUDA toolkit.

## 4. Approaches considered (decided)

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | Launch OneZeroMiner/SRBMiner as an outside process from the CLI/GUI (downloaded on demand, sha256-pinned) | About a week and proven (154/0 on mainnet), but a 1% vendor fee, closed, and no redistribution licence (so no bundling) | Not chosen |
| **B** | **Our own CUDA kernel, Rust plain-dialect client, CPU reference** | **No fee and fully ours, but several weeks, and a real risk of missing the ~75–80 %-of-peak bar** | **Chosen by the operator 2026-12-09** |
| C | A now, plus B's foundations and a gated kernel spike | Fastest to users, two paths to maintain | Not chosen |

CPU mining was rejected outright: at OneZeroMiner's sizes one attempt is 4e12 MACs, and
local all-core CPU work is ruled out.

## 5. Design

### 5.1 Shape in the codebase (builder's latitude on names)

```
miner/src/pearl/
  mod.rs        PearlJob (header, height, job_id, target), config + dims, share bound
  reference.rs  CPU oracle: thin wrapper over zk_pow v2 (mine/try_mine_one pieces) at small dims
  proof.rs      PlainProof assembly from GPU outputs (Merkle openings) + bincode/zstd/base64
  cuda/         CUDA device mgmt (cudarc, dynamic libcuda), kernels (.cu → PTX at build)
    kernels/{gen.cu, blake3.cu, noise.cu, gemm_dp4a.cu, jackpot.cu}
  backend.rs    PearlGpu: one attempt loop per device; hashrate in work/s; temp via NVML/existing reader
miner/src/wire/pearl_plain.rs   plain-dialect session on the existing Conn/PoolStream (TLS, reconnect, failover)
```

- **Rig integration (my call):** Pearl does not fit the nonce-range `Backend::scan` model (one
  "scan" is a whole 0.3 s GEMM, and a hit carries a ~1.6 MB proof, not a nonce). Add a
  `Work::Pearl`/`TemplateKind::Pearl` and a `Candidate` payload variant carrying the encoded
  proof, so `Rig`, job generations, stale dropping, the thermal guard and `Reporter` are reused.
  If that bends the existing types too much, a parallel `PearlRig` with the same `Reporter`
  and thermal guard is acceptable. The builder picks, keeping Scrypt/LuckyHash untouched.
- **CUDA, not OpenCL (my call):** DP4A (`__dp4a`), mature tooling, and `nvcc` is here.
  Kernels are compiled at build time to PTX for `compute_61` plus SASS for `sm_61` and
  embedded in the binary. Newer cards JIT from PTX. `libcuda` is loaded dynamically at
  runtime (`cudarc` with dynamic loading), so the binary still starts on machines without
  NVIDIA; Pearl then reports "no CUDA device".
- **Build gating (my call):** a cargo feature `cuda` (off by default for dev builds, on in
  the GPU release sidecar). `build.rs` needs `nvcc` only with the feature on. The `-cpu`
  sidecar stays without it. `app/build-sidecars.sh` turns on `cuda` for the GPU sidecar.
- **zk-pow dependency:** pinned to the same rev as `hh-pearl` (`c205b5e`), with
  `default-features = false`, for `PlainProof`, the config types, jackpot hash, bound, noise
  derivation and Merkle proofs. If it bloats the sidecar (plonky2), the builder may limit it
  to a dev-dependency for the oracle and vendor the few pure functions with ISC notices.

### 5.2 GPU pipeline per attempt (all on the GPU; the CPU stays idle)

1. **Per job:** upload header + config, compute job_key. Generate B with a counter-based RNG
   (Philox), store Bᵀ int8 (n×k), and hash it with GPU keyed BLAKE3 → hash_B. Keep the
   **chunk chaining values** (leaf CVs) of Bᵀ for later Merkle openings.
2. **Per attempt:** generate A (m×k int8) on the GPU, BLAKE3 it (keep leaf CVs) → hash_A.
   Derive seeds (Salted), generate E_AL/E_BR (uniform) and the ±1 permutations, and write
   noised A and noised Bᵀ as int8. Noised Bᵀ can be overwritten in place from a pristine
   copy, or produced inside the GEMM's load stage (preferred, if it doesn't cost throughput:
   saves 1.6 GB of writes per attempt).
3. **GEMM:** DP4A int8 GEMM with int32 accumulators. The thread-block tiling is aligned to the
   jackpot tile pattern, so each 32-element jackpot tile's accumulators sit in registers of
   one warp (or are cheaply reducible). Every 128 k-steps: XOR-fold plus rotate-mix into that
   tile's 16-word jackpot state. At the end: jackpot hash, compare to the share bound, and
   append hits (tile id) to a small device buffer.
4. **On a hit (about every 30 s at pool difficulty):** copy back the tile's rows of A, the
   tile's rows of Bᵀ and the leaf CVs. The CPU builds the two Merkle multi-proofs (shown
   byte-identical to `pearl_blake3::MerkleTree::get_multileaf_proof`), assembles the
   PlainProof, re-verifies it with `zk_pow::v2::api::verify::verify_plain_proof` at the share
   bits (cheap; it catches kernel bugs before the pool does), then compresses (zstd) and submits.
5. **Job switches:** a new job id with the same header continues the attempt loop. A clean
   job or a new header aborts the current attempt (between k-blocks) and restarts at step 1.
   Re-hashing B costs about 1.6 GB of BLAKE3 per new header (every ~200 s plus pool
   refreshes), so it must be fast. If it measurably hurts, consider a smaller n.

Dimensions (m, n, k) and the row/column patterns are tuning parameters, within what
`public_params_sanity_check` and the rank-penalty rule allow. Start from OneZeroMiner's
observed m 2560, n 24576, k 65536, r 128, and read its patterns from a captured proof (§7).

### 5.3 Pool client (`--algo pearlhash`)

- URL schemes are the same as today (`stratum+tcp://`, `stratum+ssl://`, failover, failback,
  silence timeout).
- `--user` is the PRL address, optionally `ADDR.worker`; the worker name goes in the `worker` field.
- Authorize offers `encoding:["zstd","plain"]` and compresses only if the ack chooses zstd.
- The target comes from each notify. Per job_id the backend gets (header, target). Submits use
  the job_id the proof was mined on. A stale reply (21) is counted, not retried.
- `--json` events: reuse `job`, `share`, `status` (hashrate in work/s, labelled "TH/s" like
  OneZeroMiner so rates compare directly) and add `proof_bytes` to share events.

### 5.4 GUI

- `app/core/src/profile.rs`: allow `algo = "pearlhash"`, and require the GPU sidecar plus a CUDA
  device. The wallet field checks for `prl1p…` (bech32m, Taproot). Add the preset
  `stratum+tcp://hashhard.cc:3350`.
- The device list shows CUDA devices for Pearl (a new `--list-devices` section). Thermal
  limit and intensity map to the CUDA backend's knobs (`--pearl-intensity`: attempts in flight /
  sleep between attempts; an optional power-limit hint is left out of v1 — it needs root via NVML).

### 5.5 Tests (each work package lands with its own)

- **KAT, CPU oracle vs `zk_pow::v2::mine`:** fixed RNG seed and small dims (e.g. m 256, n 512,
  k 2048, as in `hh-pearl`'s tests). Bit-exact noise, jackpot, hash and PlainProof bytes.
- **KAT, GPU vs CPU oracle:** same fixed A/B and small dims. Identical noised matrices,
  per-tile jackpot states, hashes and Merkle proofs. A forced-easy target must produce a proof
  that `verify_plain_proof` accepts. Run as `--kat` on the device.
- **GPU BLAKE3:** keyed tree roots and leaf CVs match the `blake3` crate on random buffers
  of awkward lengths.
- **Mock pool:** a test server speaking the plain dialect (or `hh-stratum`'s `pearl_server`
  with a stub verifier) covers authorize/ack encoding, notify → work, submit accept and reject
  codes 21/22/23/26, reconnect and failover, and the TLS path.
- **Regtest end-to-end** (as in PP7): a local `pearld` regtest plus a local pool. Blocks found by our
  miner are proved by the pool and accepted.
- CPU-side tests use small dims and ≤ 4 threads (heat constraint).

## 6. Acceptance (ship gate)

1. KATs bit-exact (CPU oracle; GPU vs oracle; BLAKE3).
2. `--bench --algo pearlhash` on the GTX 1080: **≥ OneZeroMiner 1.8.7's rate on the same card
   and settings** (13.7–15.3 TH/s measured), measured as GEMM MAC/s **and** confirmed pool-side.
3. 30 min mainnet on `hashhard.cc:3350`: ≥ 80 accepted, 0 rejected (stale excepted), and a
   pool-side work rate within 10 % of the miner's own figure. Pool deploys and restarts
   follow the usual rule: none during an MRR rental.
4. GUI: start/stop Pearl without stalls, hashrate and shares shown, thermal guard pauses the GPU.
5. Below gate 2 → we don't ship Pearl in a release (D-P2). The code may stay on a branch.

**Early go/no-go (my call):** after the GEMM kernel alone (WP3), measure raw DP4A GEMM
MAC/s at the chosen dims, without hashing. If it is below ~70 % of OneZeroMiner's rate after
a reasonable tuning pass, stop and report before WP4–WP6.

## 7. Work packages (order; detail goes in the implementation plan)

- **WP0 Fixture capture:** run OneZeroMiner briefly (GPU only) against a local test pool that
  dumps one accepted plain proof, to record its real config, dims and size. This gives the
  target config and a decode fixture. Uses the existing `pearl-miner/` setup; no new download.
- **WP1 CPU oracle + PlainProof I/O** (`pearl/reference.rs`, `proof.rs`) with KATs.
- **WP2 Plain-dialect client + mock pool + `--algo pearlhash` CLI wiring**, CPU oracle as the
  "device" at tiny dims, so the full loop runs before any CUDA.
- **WP3 CUDA scaffolding + DP4A GEMM with jackpot folding** (+ early go/no-go benchmark).
- **WP4 GPU RNG, BLAKE3 commit, noise generation; GPU-vs-oracle KAT; Merkle openings from leaf CVs.**
- **WP5 Tuning on the 1080** (tiling, dims, fused noise-on-load, overlap of commit with GEMM).
- **WP6 GUI profile, presets, sidecar build (`cuda` feature), docs/README, release notes.**
- **WP7 Acceptance runs** (regtest end-to-end, 30-min mainnet, GUI check).

## 8. Changes to `hashhard/docs/16-phase-plan.md` §6.4 (to record once approved)

- PR3 (local ZK proving) dropped: the plain dialect has the pool prove.
- PR4 is the plain-proof dialect, not ZK-cert submits.
- PR2's sm_75+ tensor-core path is deferred.
- D-P4 ("no Pascal backend; target v4 FP8") is superseded for now. v4 is not in the plain
  dialect, and mainnet has not scheduled the FP8 fork, so the shipping target is v3 int7 on Pascal
  (pending Q1).
- Pool presets: HashHard `:3350` first. Third-party presets (LuckyPool, Kryptex) only if they
  speak the plain dialect.

## 9. Scope decisions (resolved 2026-12-09)

- **Q2 answered by the operator:** a Pascal-only (sm_61) first release is fine. Other NVIDIA
  generations will be tested later on rented GPUs; until then they are not a ship gate.
- **Q1 (D-P4), my call:** the operator did not answer separately. The Pascal-only answer
  covers the first release, so this design treats D-P4 as superseded for now: ship v3 int7 on
  Pascal, and revisit FP8/v4 when mainnet sets `Fp8ForkHeight`. The §6.4 note in the
  phase plan should say so when it is next updated.

## 10. Left to the builder

Kernel tiling and register blocking; how noise is fused; how commit and GEMM overlap;
exact type changes in `Rig`/`Candidate` (keeping the other algorithms unchanged); the choice
between `cudarc` and raw driver FFI; zk-pow as a full dependency vs vendored pure functions;
the exact JSON field names (keep `docs/miner-json-v1.md` backward compatible).
