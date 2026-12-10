# Pearl (PRL) GPU backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hashhard-miner --algo pearlhash` (CLI and GUI) mines Pearl cert v3 on NVIDIA Pascal with our own CUDA DP4A kernel, submitting plain proofs to `stratum+tcp://hashhard.cc:3350`, at least as fast as OneZeroMiner 1.8.7 on the GTX 1080.

**Architecture:** A `miner/src/pearl/` module holds the job model, a CPU oracle that reproduces `zk_pow::v2::mine` bit for bit, and PlainProof assembly. A plain-dialect pool session in `miner/src/wire/pearl_plain.rs` reuses `Conn`, `Rig`, `Reporter` and the thermal guard. A `cuda` feature adds `miner/src/pearl/cuda/`: kernels compiled to PTX by `build.rs` and loaded through a dynamically loaded `libcuda`. Each GPU attempt runs entirely on the device: generate A, BLAKE3-commit it, apply noise, run the GEMM with jackpot folding, and check the share bound. The CPU only assembles and self-verifies proofs for hits.

**Tech Stack:** Rust 2021, `zk-pow` + `pearl-blake3` (git `pearl-research-labs/pearl` rev `c205b5e5737f4ba5a82b37464a9b46d1860519a9`, ISC), `rand 0.9` (same as zk-pow), `zstd`, `base64`, `bincode 1.3`, `cudarc` (dynamic-loading), CUDA C compiled by `nvcc` for `sm_61` + PTX `compute_61`.

**Spec:** `docs/superpowers/specs/2026-12-09-pearl-gpu-backend-design.md` (approved 2026-12-09)

## Global Constraints

- Builds use `-j 8` (`cargo build -j 8`, `cargo test -j 8`). CPU tests use small dims (m 256, n 512, k 2048) and `-- --test-threads=4`, with `RAYON_NUM_THREADS=4`. No all-core CPU work on the operator's desktop; tuning and benches are GPU-only.
- New crates (`cudarc`, `zstd`, `base64`, `bincode`, `rand`, `primitive-types`, any not in `~/.cargo`) are downloads: ask the operator before the first `cargo fetch`/build that pulls them. `zk-pow` at the pinned rev is already in `~/.cargo/git/checkouts`.
- Commit steps run only after the operator has said commits are OK for this branch. Work on a new branch `pearl-gpu` (never `main`), started **after** the uncommitted GUI work now in the working tree is committed by its owner.
- Licence: `hashhard-miner` is GPL-3.0-only. Keep the ISC notice for zk-pow/pearl-blake3 in `README.md` third-party notices. Do not copy code from `Muskwak/Open-Pearl-Miner` or from closed miners.
- Cert version is a parameter (`CertVersion` / `SeedDerivation`), never a hard-coded 3, so v4 can be added later. v3 + `SeedDerivation::Salted` is the only supported value now.
- Scrypt/LuckyHash behaviour, the `-cpu` sidecar and the `--json` v1 contract stay backward compatible (new fields/events only).
- Pearl mining is NVIDIA-only: `--algo pearlhash --cpu` is a usage error ("Pearl mines on NVIDIA GPUs only"). The CPU path exists for `--kat` and tests.
- Ship gate (spec §6): `--bench` ≥ OneZeroMiner on the GTX 1080 (13.7–15.3 TH/s) **and** confirmed pool-side. Early stop: GEMM-only < 70 % of OneZeroMiner after tuning → stop and report (Task 6).
- No pool deploys/restarts during an MRR rental.
- Spec §5.4's `--pearl-intensity` knob is dropped (my call, YAGNI): the existing `--max-temp` guard and `--max-power` cover heat and power. Add it only if tuning shows a need.

## Review Focus

1. **Vardiff re-notify mid-attempt** (same `job_id`, new `target`, same header): the attempt must not restart, the new bound applies to hits checked after it arrives, and hits keep the same job_id. Test in Task 4.
2. **No CUDA driver / no NVIDIA GPU / `cuda` feature off** with `--algo pearlhash`: exit code 2 with a one-line reason. Scrypt and LuckyHash still start. Test in Task 5.
3. **VRAM too small for the chosen dims** (8 GB card, or another process holding memory): a clear error naming `--pearl-dims` before mining starts, not a mid-run crash. Test in Task 5 (allocation planner) and Task 8.
4. **Pool rejects the wallet at authorize** (code 24/25, not a `prl1p` address): one `error` event, no fast reconnect loop (normal 1→60 s backoff), and the GUI rejects it before launch. Tests in Task 4 and Task 10.
5. **Kernel bug producing a proof the pool would reject:** every hit is re-verified on the CPU with `verify_plain_proof` at the share bits before submit. A failing hit is dropped with an `error` event and counted, never submitted. Test in Task 8.

---

### Task 0: Capture a real OneZeroMiner proof (fixture + target config)

**Files:**
- Create: `miner/examples/pearl_capture_pool.rs`
- Create: `miner/tests/data/pearl-ozm-config.json` (committed: dims, patterns, proof size)
- Local only (gitignored): `miner/tests/data/pearl-ozm-proof.b64`

**Interfaces:**
- Produces: the constants `pearl::DEFAULT_DIMS`, `pearl::ROWS_PATTERN` and `pearl::COLS_PATTERN` used in Task 1, taken from the captured proof's `MiningConfiguration`.

- [ ] **Step 1:** Write the example: a single-connection TCP server on `127.0.0.1:3399` speaking the plain dialect. It answers `mining.authorize` with `{"id":..,"result":true,"error":null}` (no `encoding`, so the proof arrives uncompressed), then sends `mining.notify {header: <hashhard/hh-pearl/testdata/header-regtest-h1.hex first 76 bytes>, height:1, job_id:"cap", target: hex(bits_to_target(0x207fffff))}`. On the first `mining.submit` it writes `plain_proof` to `tests/data/pearl-ozm-proof.b64`, replies `true` and exits.
- [ ] **Step 2:** Run `cargo run -j 8 --example pearl_capture_pool` and point the existing OneZeroMiner 1.8.7 at it (GPU only: `/mnt/data/block/pearl-miner/dl-onezero-1.8.7/onezerominer-linux/onezerominer -a pearl -w <operator test address> -o 127.0.0.1:3399`, same flags as `run-pearl.sh`). Expected: the file exists and is about 2 MB of base64.
- [ ] **Step 3:** Decode it with `hh_pearl::plain` logic (base64 → bincode `PlainProof::deserialize_compat`). Recover the `MiningConfiguration` the way `verify_plain_proof` does, and record m, n, k, noise_rank, rows/cols pattern lists and the byte size in `pearl-ozm-config.json`. Expected m 2560, n 24576, k 65536, rank 128.
- [ ] **Step 4:** Commit the example and the JSON (not the `.b64`; add it to `.gitignore`).

### Task 1: zk-pow dependency, Pearl job model and share bound

**Files:**
- Modify: `miner/Cargo.toml` (deps `zk-pow`, `pearl-blake3` at the pinned rev with `default-features = false`; `rand = "0.9"`, `primitive-types = "0.12"`, `base64`, `bincode = "1.3"`, `zstd`)
- Create: `miner/src/pearl/mod.rs`; Modify: `miner/src/lib.rs` (`pub mod pearl;`)

**Interfaces:**
- Produces:
  - `pub const RANK: usize = 128;`
  - `pub struct Dims { pub m: usize, pub n: usize, pub k: usize }`
  - `pub const DEFAULT_DIMS: Dims` (Task 0 values); `pub const TEST_DIMS: Dims = Dims { m: 256, n: 512, k: 2048 };`
  - `pub const ROWS_PATTERN: &[u32]`, `pub const COLS_PATTERN: &[u32]` (Task 0 values)
  - `pub enum CertVersion { V3 }` with `fn seed(&self) -> SeedDerivation` (V3 → `Salted`)
  - `pub fn mining_config(d: &Dims) -> MiningConfiguration` (Int7xInt7ToInt32, rank 128, the two patterns, `moe: None`)
  - `pub struct PearlJob { pub job_id: String, pub header: IncompleteBlockHeader, pub height: u64, pub target: [u8; 32] /* big-endian */ }`
  - `pub fn parse_notify(params: &serde_json::Value) -> Result<PearlJob, String>` (object params `{header, height, job_id, target}`; header is 76-byte hex → `IncompleteBlockHeader::from_bytes`)
  - `pub fn share_bound(target_be: &[u8; 32], cfg: &MiningConfiguration) -> Option<U256>` (= `penalized_target_bound(U256::from_big_endian(target), cfg)`)
  - `pub fn target_work(target_be: &[u8; 32]) -> f64` (2^256 / target, for `job.difficulty` and the hashrate unit)

- [ ] **Step 1: Write failing tests** in `pearl/mod.rs`:
  - `parse_notify_reads_the_pool_fields`: params from `pearl_server.rs` `send_job` (header = 152 hex chars, height 7, job_id "j1", target 64 hex) → fields equal; header round-trips via `to_bytes()`.
  - `parse_notify_rejects_bad_input`: header of 75 bytes, non-hex target, missing job_id → `Err`.
  - `share_bound_scales_by_tile_times_k`: for `TEST_DIMS`, bound == target × (ROWS_PATTERN.len() × COLS_PATTERN.len() × 2048).
  - `share_bound_overflow_is_none`: target = 2^255 → `None`.
- [ ] **Step 2:** Run `cargo test -j 8 -p hashhard-miner pearl:: -- --test-threads=4`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Rerun. Expected: PASS. Also run `cargo build -j 8 -p hashhard-miner --no-default-features` (the `-cpu` sidecar still builds).
- [ ] **Step 5:** Commit `feat(pearl): job model, mining config and share bound`.

### Task 2: CPU oracle (bit-exact with zk_pow::v2::mine)

**Files:**
- Create: `miner/src/pearl/reference.rs`

**Interfaces:**
- Consumes: Task 1 (`Dims`, `mining_config`, `CertVersion`).
- Produces:
  - `pub struct Matrices { pub dims: Dims, pub a: Vec<i8> /* m×k row-major */, pub bt: Vec<i8> /* n×k row-major (= Bᵀ) */ }`
  - `pub fn random_matrices<R: rand::Rng>(rng: &mut R, d: &Dims) -> Matrices`. It must draw exactly as `try_mine_one` does: all of A row by row, then B (k×n) row by row, each `rng.random_range(-64..=64)`, then transpose B.
  - `pub struct Commit { pub job_key: [u8; 32], pub hash_a: [u8; 32], pub hash_b: [u8; 32], pub a_seed: [u8; 32], pub b_seed: [u8; 32] }`
  - `pub fn job_key(h: &IncompleteBlockHeader, cfg: &MiningConfiguration) -> [u8; 32]` (blake3 of `h.to_bytes() ‖ cfg.to_bytes()`)
  - `pub fn commit_b(job_key: &[u8;32], bt: &[i8]) -> [u8; 32]` and `pub fn commit(job_key, m: &Matrices, hash_b: [u8;32], v: CertVersion) -> Commit` (`blake3_digest(pad_to_chunk_boundary(..), Some(job_key))`, then `(ha, hb) = seed().bind_roots(&hash_a, &hash_b, m, n)`, `b_seed = blake3_digest(job_key ‖ hb, None)`, `a_seed = blake3_digest(b_seed ‖ ha, None)`, as in zk-pow `mine.rs` `compute_commitment_hash_with_offsets` (dense case: hash_activations = ha). `compute_noise_for_indices` takes `(b_seed, a_seed)`, and the jackpot hash is keyed by `a_seed`)
  - `pub fn noised(m: &Matrices, c: &Commit) -> (Vec<i8>, Vec<i8>)` (via `zk_pow::v2::circuit::pearl_noise::compute_noise_for_indices(k, RANK, (c.b_seed, c.a_seed), all rows, all cols)`; values must stay in i8)
  - `pub fn tiles(d: &Dims) -> Vec<(Vec<usize>, Vec<usize>)>` (same order as `try_mine_one`: for each row tile, for each col tile; offsets where `PeriodicPattern::offset_is_valid`)
  - `pub fn tile_jackpot(na: &[i8], nbt: &[i8], d: &Dims, rows: &[usize], cols: &[usize]) -> [u32; 16]` (running int32 sums, fold every 128 k-steps: `jackpot[(step/128 - 1) % 16] = rotl(jackpot[..], 13) ^ xor_of_tile`)
  - `pub struct Hit { pub tile: usize, pub a_rows: Vec<usize>, pub b_cols: Vec<usize> }`
  - `pub fn search(m: &Matrices, c: &Commit, bound: U256) -> Option<Hit>` (first tile with `U256::from_little_endian(compute_jackpot_hash(&jp, c.a_seed)) <= bound`)

- [ ] **Step 1: Write failing tests:**
  - `oracle_matches_try_mine_one`: header = regtest h1 (copy `hashhard/hh-pearl/testdata/header-regtest-h1.hex` to `miner/tests/data/`) with nbits `0x1e010000`. Seed two `StdRng::seed_from_u64(7)` instances. Loop `zk_pow::v2::mine::try_mine_one(&mut r1, 256, 512, 2048, h, cfg, None, false, Salted)` until `Some(proof)`. Mirror it with the oracle on `r2` (`random_matrices`, commit, `search` with the bound from `extract_difficulty_bound(nbits, cfg)`) until `Some(hit)`. Assert the same number of attempts and `proof.a.row_indices == hit.a_rows`, `proof.bt.row_indices == hit.b_cols`.
  - `noised_values_fit_i8`: for one attempt, every noised value is in -127..=127 (checks the spec §3 claim).
  - `tiles_cover_every_output_once`: for TEST_DIMS, the union of tile cells == m×n with no duplicates.
- [ ] **Step 2:** Run `RAYON_NUM_THREADS=4 cargo test -j 8 -p hashhard-miner pearl::reference -- --test-threads=4`. Expected: FAIL.
- [ ] **Step 3:** Implement. The private zk-pow helpers (`compute_job_key`, `compute_commitment_hash_with_offsets`, `threads_partition`) are re-implemented with a comment naming the zk-pow source line.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat(pearl): CPU oracle bit-exact with zk-pow v2 mine`.

### Task 3: PlainProof assembly from leaf CVs and wire encoding

**Files:**
- Create: `miner/src/pearl/proof.rs`

**Interfaces:**
- Consumes: Task 2 (`Matrices`, `Commit`, `Hit`).
- Produces:
  - `pub fn leaf_cvs(matrix: &[i8], key: &[u8; 32]) -> Vec<[u8; 32]>` (CPU: `MerkleTree::new(pad_to_chunk_boundary(bytes), key).leaf_hashes()`; the GPU must match this in Task 7)
  - `pub fn matrix_proof(leaf_cvs: &[[u8; 32]], key: &[u8; 32], rows: &[usize], row_bytes: &[Vec<u8>], num_rows: usize, num_cols: usize) -> MatrixMerkleProof`. It builds the tree layers from `leaf_cvs` with `Blake3Hasher::with_key(key).parent_cv` / `root_cv`, mirroring `MerkleTree::with_chunk_len` (`combine_layer` is crate-private: re-implement it, odd node carried up). Then it emits `MerkleProof { leaf_data, leaf_indices, total_leaves, root, siblings }` in `get_multileaf_proof` order. `row_bytes` holds only the opened rows (k bytes each).
  - `pub fn plain_proof(d: &Dims, a: MatrixMerkleProof, bt: MatrixMerkleProof) -> PlainProof`
  - `pub fn encode(p: &PlainProof, zstd: bool) -> String` (bincode `options().with_fixint_encoding()`, optional `zstd::encode_all(.., 3)`, base64 STANDARD)
  - `pub fn self_verify(h: &IncompleteBlockHeader, p: &PlainProof, share_bits: u32, v: CertVersion) -> Result<(), String>` (wraps `verify_plain_proof(h, p, Some(share_bits), v.seed())` in `catch_unwind`)

- [ ] **Step 1: Write failing tests:**
  - `proof_from_cvs_equals_merkle_tree_proof`: random 256×2048 matrix and rows {3, 11, 67, 75} → `matrix_proof(leaf_cvs(..), ..)` serializes byte-equal to `build_matrix_proof`'s output (`MerkleTree::get_multileaf_proof` over the same leaves from `compute_leaf_indices_from_rows`).
  - `oracle_proof_equals_zk_pow_bytes`: the Task 2 seeded attempt → bincode bytes of our `PlainProof` == bincode bytes of `try_mine_one`'s proof.
  - `encode_round_trips_through_the_pool_decoder`: `encode(p, true)` and `encode(p, false)` both decode with a copy of `hh_pearl::plain::decode_plain_proof` logic (zstd magic / raw) to the same bincode bytes.
  - `self_verify_accepts_oracle_proof_and_rejects_a_flipped_byte`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(pearl): plain proof from leaf CVs, encode, self-verify`.

### Task 4: Plain-dialect pool client, `--algo pearlhash`, rig wiring (CPU oracle backend)

**Files:**
- Create: `miner/src/wire/pearl_plain.rs`; Modify: `miner/src/wire/mod.rs` (`Algo::Pearlhash`, dispatch)
- Modify: `miner/src/backend.rs` (`Work::Pearl`, `TemplateKind::Pearl`, `Candidate.payload`)
- Create: `miner/src/pearl/cpu.rs` (`PearlCpu`, tests/KAT only)
- Modify: `miner/src/cli.rs`, `miner/src/app.rs`, `miner/src/report.rs`, `docs/miner-json-v1.md`
- Test: `miner/tests/mock_pool.rs` (new plain-dialect mock)

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `Algo::Pearlhash` (CLI string `pearlhash`).
  - `Work::Pearl { job: Arc<PearlJob>, dims: Dims, bound: U256 }`, `TemplateKind::Pearl { job: Arc<PearlJob>, dims: Dims }`.
  - `Candidate { .., pub payload: Option<Arc<str>> }` (base64 proof; `None` for other algos; `nonce`/`hash` unused for Pearl).
  - For Pearl, `Backend::scan(&mut self, w, stop)` runs attempts for about 1 s (or one attempt if longer) and returns one candidate per hit, each already self-verified. `hashrate()` returns work/s = tiles checked × tile_size × k per second.
  - `pub struct PearlCpu` with `PearlCpu::new(dims: Dims, threads: usize)` (rayon pool of `threads`, max 4).
  - CLI: `--pearl-dims M,N,K` (default `DEFAULT_DIMS`; `Args.pearl_dims: Option<Dims>`). `--algo pearlhash --cpu` → usage error unless the command is `--kat`.
  - JSON: `share` events gain `proof_bytes` (number, Pearl only). `status` hashrate for Pearl is work/s (shown as TH/s). `job.difficulty` = `target_work`.
- Session behaviour: authorize `{"id":1,"method":"mining.authorize","params":{"wallet":<user before first '.'>,"worker":<rest or "">,"encoding":["zstd","plain"]}}`. If the ack's `encoding` is `"zstd"`, compress. Each notify becomes a `WorkTemplate`: a new header → `clean: true`; the same header with a new target → `clean: false`, same generation family, and the bound is updated. Submit `{"id":N,"method":"mining.submit","params":{"job_id":..,"plain_proof":..}}`. Replies with `result:true` count as accepted. Error codes 21–27 are rejected with the pool's message. An authorize error → `error` event and the session ends (the normal backoff applies).

- [ ] **Step 1: Write failing tests** in `mock_pool.rs` (mock = a plain-dialect server built like the existing mocks; it verifies submits with `self_verify` at the target's bits, TEST_DIMS, `PearlCpu::new(TEST_DIMS, 2)`, easy target `0x207fffff`):
  - `pearl_shares_are_accepted_by_the_plain_mock` (≥ 2 accepted, proof decodes, `encoding` zstd negotiated).
  - `pearl_plain_encoding_when_pool_does_not_offer_zstd` (raw bincode base64 accepted).
  - `pearl_stale_and_low_rejects_are_counted` (mock answers code 21 then 23 → `Reporter::rejected() == 2`, session continues).
  - `pearl_vardiff_renotify_keeps_mining_same_job` (Review Focus 1: same job_id + header, harder target → no clean restart, next submit carries job_id "j1" and meets the new target).
  - `pearl_bad_wallet_authorize_error_ends_session_without_hot_loop` (Review Focus 4: mock returns code 25 → one `error` event; second connect attempt ≥ 1 s later).
  - `pearl_reconnects_and_fails_over` (mirror the existing Scrypt reconnect/failover test).
  - In `cli.rs`: `pearlhash_parses`, `pearlhash_cpu_is_rejected_for_mining`, `pearl_dims_parse_and_reject_bad_values` (non-multiples of the pattern period, k < 16×128 → error).
- [ ] **Step 2:** Run `RAYON_NUM_THREADS=4 cargo test -j 8 -p hashhard-miner pearl -- --test-threads=4`. Expected: FAIL.
- [ ] **Step 3:** Implement. Keep the Scrypt/Lucky code paths unchanged apart from the new enum arms.
- [ ] **Step 4:** Rerun those tests plus the whole suite (`cargo test -j 8 -- --test-threads=4`). Expected: all PASS, including `json_contract.rs`.
- [ ] **Step 5:** Commit `feat(pearl): plain-dialect client and --algo pearlhash`.

### Task 5: CUDA scaffolding (feature, build, device list, allocation planner)

**Files:**
- Modify: `miner/Cargo.toml` (`cuda = ["dep:cudarc"]`, `cudarc` with `dynamic-loading` + `driver` features only); Create: `miner/build.rs`
- Create: `miner/src/pearl/cuda/mod.rs`, `miner/kernels/pearl/common.cuh`
- Modify: `miner/src/app.rs` (`--list-devices` CUDA rows, `open_pearl_gpu`), `miner/src/report.rs` (`device` event `"api":"cuda"`)

**Interfaces:**
- Produces:
  - `build.rs`: with `CARGO_FEATURE_CUDA`, run `nvcc -O3 -arch=sm_61 -gencode arch=compute_61,code=[sm_61,compute_61] --ptx` per `.cu` in `miner/kernels/pearl/` into `OUT_DIR`. A missing `nvcc` → build error naming the feature.
  - `pub struct CudaInfo { pub ordinal: usize, pub name: String, pub sm: (u32, u32), pub mem_bytes: u64 }`; `pub fn cuda_devices() -> Result<Vec<CudaInfo>, String>` (`Err("no CUDA driver (libcuda.so) found")` when loading fails).
  - `pub fn plan_memory(d: &Dims, free_bytes: u64) -> Result<u64, String>`: bytes needed = A + Bᵀ + noised Bᵀ (or fused: none) + leaf CVs + E_AL/E_BR + slack 256 MiB. `Err` names `--pearl-dims` and the shortfall.
  - `--device N` for Pearl means CUDA ordinal N.
- [ ] **Step 1: Write failing tests:**
  - `plan_memory_fits_default_dims_on_8gb` and `plan_memory_rejects_when_short` (Review Focus 3).
  - `pearlhash_without_cuda_feature_is_a_clear_error` (build with default features: `--algo pearlhash` → exit 2, message "this build has no CUDA support"). `scrypt_still_runs_without_cuda` (an existing bench path still OK) (Review Focus 2).
  - `#[ignore]` GPU test `cuda_lists_the_gtx_1080`: `cuda_devices()` contains a device with sm (6,1).
- [ ] **Step 2:** Run with and without `--features cuda`. Expected: FAIL.
- [ ] **Step 3:** Implement. `cudarc` loads `libcuda` at runtime, so the binary starts on machines without NVIDIA.
- [ ] **Step 4:** Run `cargo test -j 8 --features cuda -- --test-threads=4 --include-ignored cuda_lists`. Expected: PASS. Run `cargo build -j 8 --no-default-features` too. Expected: OK.
- [ ] **Step 5:** Commit `feat(pearl): CUDA feature, PTX build, device listing`.

### Task 6: DP4A GEMM with jackpot folding (+ go/no-go)

**Files:**
- Create: `miner/kernels/pearl/gemm_dp4a.cu`, `miner/src/pearl/cuda/gemm.rs`
- Create: `miner/src/bin/pearl_gemm_bench.rs` (or a `--bench-gemm` subcommand behind `cuda`)

**Interfaces:**
- Consumes: Task 2 `tiles`, `tile_jackpot`; Task 5 device.
- Produces: `pub fn gemm_jackpots(dev: &Device, na: &DevBuf<i8>, nbt: &DevBuf<i8>, d: &Dims, a_seed: [u8;32], bound: U256) -> Result<GemmOut, String>`, where `GemmOut { pub hits: Vec<usize> /* tile ids, ascending */, pub jackpots: Option<Vec<[u32;16]>> /* only in test mode */ }`. The kernel also computes `compute_jackpot_hash` (BLAKE3 of 64 bytes keyed by a_seed) per tile and compares to the bound on the device.
- Kernel contract: int32 accumulators per output element. At every 128-step k boundary, the XOR of a tile's 32 running sums is mixed in exactly as `tile_jackpot`. Inputs are row-major A (m×k) and row-major Bᵀ (n×k), both int8, so both are k-contiguous for `__dp4a` (`int4` loads). Thread-block tiles align with the pattern period, so each jackpot tile lives inside one block.
- [ ] **Step 1: Write failing `#[ignore]` GPU tests:**
  - `gpu_jackpots_equal_oracle_test_dims`: random noised matrices at TEST_DIMS → every tile's `[u32;16]` equals `tile_jackpot`.
  - `gpu_hits_equal_oracle_search`: bound chosen so that about 1 % of tiles hit → identical hit set.
- [ ] **Step 2:** Run `cargo test -j 8 --features cuda -- --ignored gpu_` . Expected: FAIL.
- [ ] **Step 3:** Implement a correct kernel, then tune at `DEFAULT_DIMS`: register blocking, shared-memory double buffering, `int4` loads, unroll the 128-step inner block.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run the bench (GPU only, 60 s, `nvidia-smi` temperature ≤ 80 °C). Record MAC/s, W and SM clock in `docs/pearl-tuning.md`.
- [ ] **Step 5: Go/no-go gate.** If GEMM MAC/s is < 70 % of 13.7e12 (= 9.6e12) after the tuning pass, **stop**. Report numbers to the operator and do not start Task 7 without their go-ahead.
- [ ] **Step 6:** Commit `feat(pearl): DP4A GEMM with jackpot folding`.

### Task 7: GPU keyed BLAKE3 commitment with leaf CVs

**Files:**
- Create: `miner/kernels/pearl/blake3.cu`, `miner/src/pearl/cuda/commit.rs`

**Interfaces:**
- Consumes: Task 3 `leaf_cvs` (oracle).
- Produces: `pub fn commit_gpu(dev: &Device, data: &DevBuf<i8>, rows: usize, k: usize, key: [u8;32]) -> Result<(/*root*/ [u8;32], DevBuf<[u8;32]> /* leaf CVs */), String>`. It does chunk CVs in parallel (1024-byte chunks, chunk counter = index, keyed flag), then a parent tree reduction matching `MerkleTree` (odd node carried, ROOT flag on the last combine), plus a single-chunk special case.
- [ ] **Step 1: Write failing `#[ignore]` GPU tests:** `gpu_blake3_root_and_cvs_match_cpu` for byte lengths {1, 1023, 1024, 1025, 3×1024+7, 256×2048, 2560×65536}. Root == `blake3_digest(pad(data), Some(key))`, CVs == `leaf_cvs`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Record GB/s in `docs/pearl-tuning.md`.
- [ ] **Step 5:** Commit `feat(pearl): GPU keyed BLAKE3 tree`.

### Task 8: Full GPU attempt, `PearlGpu` backend, `--kat`/`--bench`

**Files:**
- Create: `miner/kernels/pearl/gen_noise.cu`, `miner/src/pearl/cuda/attempt.rs`, `miner/src/pearl/gpu.rs`
- Modify: `miner/src/app.rs` (`open_pearl_gpu`, `kat`, `bench` arms for Pearl)

**Interfaces:**
- Consumes: Tasks 2, 3, 5, 6, 7.
- Produces:
  - `pub struct PearlGpu`, `PearlGpu::open(ordinal: usize, dims: Dims) -> Result<Self, String>` (runs `plan_memory` first), implementing `Backend` as in Task 4.
  - Per job: generate Bᵀ (Philox4x32-10, key = per-device random u64, counter = element index), `commit_gpu` → hash_b, keep CVs. Per attempt: new A, `commit_gpu` → hash_a, seeds via `bind_roots` on the CPU (two 32-byte hashes, cheap), E_AL/E_BR/permutations on the GPU (`get_random_hash` = keyed BLAKE3 of 64 bytes), noise applied on load into the GEMM if it keeps throughput, else into a noised copy. Then `gemm_jackpots`.
  - On a hit: copy the tile's A rows, Bᵀ rows and both CV arrays to the host → `matrix_proof` ×2 → `plain_proof` → `self_verify` → `encode`. A failed self-verify → `error` event "pearl: GPU proof failed self-check (dropped)", counter `pearl_selfcheck_failed`, no submit (Review Focus 5).
  - A new header (clean template) aborts between k-blocks and reloads B. A same-header target change only updates the bound.
  - `--kat --algo pearlhash`: fixed seed, TEST_DIMS, GPU matrices downloaded and fed to the oracle: noised matrices, hash_a/hash_b, hit set and proof bytes must be identical. The CPU oracle step runs single-threaded.
  - `--bench --algo pearlhash`: work/s over N seconds at `--pearl-dims`.
- [ ] **Step 1: Write failing `#[ignore]` GPU tests:** `gpu_attempt_matches_oracle_end_to_end` (TEST_DIMS, fixed seed), `gpu_selfcheck_drops_corrupted_proof` (test hook flips one leaf byte → no candidate, one error), `gpu_clean_job_reloads_b`, and `pearl_kat_passes_on_gpu` via the CLI.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Then run the plain-mock end-to-end test from Task 4 with `PearlGpu` at TEST_DIMS (`#[ignore]`, `pearl_gpu_shares_accepted_by_plain_mock`). Expected: PASS.
- [ ] **Step 5:** Commit `feat(pearl): GPU attempt pipeline and PearlGpu backend`.

### Task 9: Tuning on the GTX 1080 and the throughput gate

**Files:**
- Modify: kernels and `attempt.rs` as needed; `docs/pearl-tuning.md`; `pearl::DEFAULT_DIMS` if other dims win.

- [ ] **Step 1:** Profile one attempt at DEFAULT_DIMS (`nsys`/`ncu` if installed, else CUDA events) and record the time split: gen A, commit A, noise, GEMM, B reload per header.
- [ ] **Step 2:** Tune: fuse noise into GEMM loads, overlap the next attempt's gen/commit with the current GEMM (two streams, double-buffered A), and try other dims allowed by `public_params_sanity_check` (smaller n cuts the B reload). Keep the KATs green after each change.
- [ ] **Step 3: Gate:** run `hashhard-miner --algo pearlhash --bench` for 300 s at the same power and clock conditions as the OneZeroMiner run (no `-pl`, stock clocks). Expected: ≥ 13.7 TH/s. Run OneZeroMiner's own benchmark immediately before it for a same-day comparison. Record both. Below → stop and report (no release, spec §6.5).
- [ ] **Step 4:** Commit `perf(pearl): tuning on GTX 1080` with the numbers in the message.

### Task 10: GUI, presets, sidecar build, docs

**Files:**
- Modify: `app/core/src/profile.rs`, `app/ui/index.html`, `app/ui/app.js`, `app/build-sidecars.sh`, `README.md`, `RELEASE_NOTES.md`, `docs/miner-json-v1.md`

**Interfaces:**
- `Profile::validate`: `algo` ∈ {scrypt, luckyhash, pearlhash}. For pearlhash: `gpu == true`, `cpu == false`, and `user`'s address part matches `^prl1p[02-9ac-hj-np-z]{58}$` (bech32m, 62 chars; check the length against an address the pool accepts, e.g. the operator's test address). Otherwise the error is `profile '<name>': Pearl needs a prl1p… wallet address`.
- `miner_args` passes `--pearl-dims` only when set.
- UI preset button: `data-algo="pearlhash" data-pool="hashhard.cc:3350"`, label "Pearl 3350".
- `build-sidecars.sh`: the GPU sidecar is built with `--features cuda` (the `-cpu` sidecar is unchanged); the manifest is unchanged in shape.
- [ ] **Step 1: Write failing tests** in `profile.rs`: `pearl_profile_validates_and_builds_args`, `pearl_profile_rejects_cpu_and_non_prl_wallet` (Review Focus 4: GUI side), and `pearl_preset_has_port_3350` (parse `index.html` the way existing preset tests do, if any; else skip and check by hand in Step 4).
- [ ] **Step 2:** Run `cargo test -j 8 -p hashhard-miner-core -- --test-threads=4` (use the crate name in `app/core/Cargo.toml`). Expected: FAIL.
- [ ] **Step 3:** Implement. Document `--algo pearlhash`, `--pearl-dims`, NVIDIA-only/Pascal-first scope and the ISC notice in `README.md`; add a release-notes entry.
- [ ] **Step 4:** Run the tests and `app/build-sidecars.sh`. Expected: PASS, both sidecars built. Launch the GUI (`run` skill), create a Pearl profile, start/stop twice, and confirm hashrate and shares show with no UI stall.
- [ ] **Step 5:** Commit `feat(app): Pearl profile, preset and CUDA sidecar`.

### Task 11: Acceptance runs

- [ ] **Step 1: Regtest end-to-end:** local regtest `pearld` + local HashHard pool (`pool-server --coin pearl`, as in PP7) with our miner on the 1080. Expected: blocks found by our miner are proved by the pool and accepted by `pearld`; 0 invalid. The pool's prover is CPU-heavy: run that part on the dedi (one SSH connection, per the SSH rule) or with ≤ 4 prover threads at nice 19.
- [ ] **Step 2: 30-min mainnet** on `stratum+tcp://hashhard.cc:3350` with the operator's address. Expected: ≥ 80 accepted, 0 rejected (stale aside), and pool-side work rate (from the pool's stats / admin) within 10 % of the miner's reported TH/s. Same window: GPU ≤ 80 °C, local CPU ≤ 70 °C.
- [ ] **Step 3:** Record results in `docs/pearl-tuning.md`. Update `hashhard/docs/16-phase-plan.md` §6.4 (PR list replaced by this plan, D-P4 superseded for now, results) — that file is in the other repo; hand the text to the operator or the session that owns it.
- [ ] **Step 4:** Commit `docs(pearl): acceptance results`.
