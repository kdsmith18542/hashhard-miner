# Pearl GPU tuning log

Test card: GTX 1080 (GP104, sm_61, 20 SMs), driver power limit 215 W,
stock cooler and fan curve. DP4A peak = 2560 lanes × 4 MAC × SM clock
(2.06e13 MAC/s at 2012 MHz, 1.92e13 at 1879 MHz). Pool work/s = MAC/s.
Reference: OneZeroMiner 13.7–15.3e12 on this card.

Bench: `cargo build --release --features cuda --bin pearl_gemm_bench`, then
`target/release/pearl_gemm_bench 60` (2560×24576×65536, random int8, bound 0).

## Task 6: DP4A GEMM (go/no-go ≥ 9.6e12)

| Kernel | MAC/s | Notes |
|---|---|---|
| `pearl_gemm`, row-major inputs | 4.41e12 | 20 s; ≥ 9.6e12 at K ≤ 16384, halves at K = 32768 (64 KiB row stride: DRAM page/TLB thrash) |
| `pearl_gemm`, K-panel layout (32 B panels) | 8.77e12 | 6 s |
| `pearl_gemm`, 2 panels per stage | 9.24e12 | 255 regs, small spill |
| probe: no global loads / no barrier (not correct) | 1.18e13 | inner-loop ceiling at 8 warps/SM (236 regs) |
| probe: 1 of 16 B shared loads (not correct) | 9.10e12 | shared-memory B traffic is not the limit |
| `pearl_gemm_h` half-tile, 1 panel/stage | 1.043e13 | 6 s, 128 regs, 2 blocks/SM |
| `pearl_gemm_h`, 60 s | **9.90e12** | avg 1879 MHz, 185 W, 81 °C avg / 83 °C max (thermal boost limit) |

Go/no-go: **go** (9.90e12 sustained ≥ 9.6e12). The 60 s run is at the
card's thermal limit: clocks fall from ~2012 to ~1820 MHz, so per-clock
efficiency is ~51 % of DP4A peak against OneZeroMiner's ~71 %. Task 9 owns
the rest: inner loop at 2 blocks/SM, register-bank conflicts, barrier cost
(~25 % in the probes), L2-friendly block rasterisation.

## Task 7: keyed BLAKE3 commitment (`commit_gpu`)

One thread per 1024-byte chunk, then one launch per tree level.

| Matrix | Bytes | Time | GB/s |
|---|---|---|---|
| A (2560×65536) | 0.17 GB | 4.2 ms | 39.5 |
| Bᵀ (24576×65536) | 1.61 GB | 37.0 ms | 43.5 |

Bᵀ's commitment depends only on the job (b_seed = H(job_key ‖ hb)), so it
is paid once per job; per attempt only A's (~4 ms against a ~0.41 s GEMM).
The chunk kernel reads 16 B per thread at a 1 KiB stride (far below DRAM
bandwidth); a cooperative shared-memory load is the Task 9 fix if needed.

## Task 8: full attempt (`hashhard-miner --bench --algo pearlhash`)

| Dims | Work/s | Notes |
|---|---|---|
| 2560×24576×65536 | 9.59e12 | 20 s; signal + commit A + noise A + GEMM per attempt; Bᵀ once per job |

Per-attempt overhead over the GEMM alone is ~3 %.

## Task 9: tuning pass and the ship gate

Short runs (5–6 s, ~1940–1970 MHz) of `pearl_gemm_bench`, half-tile kernel
unless named. Probes are deliberately incorrect variants that remove one cost.

| Variant | MAC/s | Finding |
|---|---|---|
| baseline `pearl_gemm_h` (Task 6) | 1.01e13 | |
| loop order: a reused / component-outer | 0.95e13 / 0.99e13 | ptxas leaves 48–50 % of IDP4A with a register-bank conflict whatever the order (LDS.128 puts k-words 0–3 in banks 0–3) |
| probe: no global loads, no barrier | 1.42e13 | compute ceiling ≈ 70 % of DP4A peak at this clock |
| probe: no global loads (barrier kept) | 1.35e13 | barrier ≈ 5 % |
| probe: global loads kept, no barrier | 1.08e13 | staging ≈ 25 % |
| probe: loads always hit L2 (panel 0/1) | 1.08e13 | not DRAM |
| probe: B loads dropped (half the traffic) | 1.21e13 | L2→SM bandwidth bound |
| `prefetch.global.L1` 1–2 stages ahead | 0.93–0.96e13 | worse |
| register pipeline (store mid-stage, load 2 ahead) | **1.085e13** | ptxas had sunk the next stage's LDG next to its STS (latency exposed every stage); now default |
| 256-row block, 512 threads, 1 block/SM | 0.95e13 | 25 % less traffic, but barriers stall the whole SM |
| pair co-resident blocks on the same A rows | 1.07e13 | no L1 reuse effect |

### Gate (2026-12-09)

| Run | Result | Conditions |
|---|---|---|
| `pearl_gemm_bench 300` (GEMM, 300 s) | **1.064e13 MAC/s** | avg 1786 MHz, 177 W, 81 °C avg / 83 °C max, stock clocks, no `-pl` |
| `hashhard-miner --bench --algo pearlhash` (20 s, full attempt) | **10.2 TH/s** | right after the 300 s run |
| OneZeroMiner 1.8.7 (operator bench; own log 2026-12-08) | **~14 TH/s** (13.71 at 1645 MHz, 119.5 W, 65 °C) | |

**Gate not met: ~73–76 % of OneZeroMiner.** Per clock, OneZeroMiner reaches
~81 % of DP4A peak (13.71e12 / (20 SMs × 512 MAC × 1645 MHz)); ours is
~58 % sustained, and our compute-only probe ceiling is ~70 %. Closing the gap
needs (1) bank-conflict-free register allocation in the inner loop, which
ptxas will not produce from CUDA C (SASS-level work: e.g. CuAssembler for
sm_61), and (2) less L2→SM traffic per MAC without dropping to one block per
SM (needs fewer registers per accumulator, again SASS-level).

## Task 11: acceptance (2026-12-09)

**Regtest end-to-end** (local `pearld` 1.5.8 regtest, `pool_server --coin pearl`
with 4 prover threads at nice 19, our miner on the GTX 1080 at
`--pearl-dims 256,512,2048`): 13 blocks in a row (heights 106–118) found by
our miner, proved by the pool and accepted by `pearld`; `invalid=0`,
`submit_rejected=0`. Stopped after ~7 minutes at 87 °C CPU. Regtest share
difficulty is the trivial network difficulty, so the miner submits thousands
of shares per second there; the pool backlog made its per-share replies arrive
after the miner had dropped them (miner showed 0 accepted / 16,841 rejected
while the pool counted 23,310 accepted and 65,958 stale). Mainnet is unaffected.

**Mainnet (partial, stopped by the operator after 7.5 of 30 min)** on
`stratum+tcp://hashhard.cc:3350`: 21 accepted, 0 rejected, ~10.08 TH/s
reported; one pool-side connection reset, reconnected in 1 s on the same job.
CPU 72.9 °C avg / 74.2 max (plan limit 70); GPU 80.6 °C avg / 83 max (plan
limit 80, the card's stock thermal target). Earlier the same day: 26/26
accepted in 10 min (CLI) and two GUI start/stop runs with accepted shares.

**Mainnet, full 30 min (2026-12-11, 16:02:33–16:32:33Z, worker
`gtx1080-old`, the code that ships: 3fbdadc, identical kernels to the
revert a54e25b):** 61 accepted, 0 rejected, one pool-side connection reset
(right after the first vardiff re-notify; reconnected in 1 s, cause not in
the pool's log). Miner-reported average 9.81 TH/s; pool-side credited work
(sum of `work_for_bits(share_bits)` in the Pearl ledger over the window)
1.676e16 / 1800 s = 9.31 TH/s, **−5 %**, inside the 10 % bound. The card ran
at its default 215 W for the first 9 minutes (GPU max 85 °C, sustained
82–84 °C at the stock thermal target, fan 100 %) and at 150 W after that;
CPU max 76.9 °C.

Against the plan's Step 2: pool-side rate met; 0 rejected met; 61 accepted
below the plan's 80 (the pool's vardiff targets about 2 shares a minute, so
80 in 30 min is not reachable at any hashrate; the count is set by the pool,
not the miner); GPU ≤ 80 °C and CPU ≤ 70 °C not met uncapped. The GTX 1080
holds its own 83 °C thermal target; operators who want it cooler should set
a power limit (`nvidia-smi -pl 150`: 71 °C max, about 6 % less hashrate).

A faster kernel (B k-word rotation, below) hard-crashed the test PC twice at
215 W and was reverted. Same check at 150 W on that kernel (17:01–17:31Z,
59/0): miner 10.52 TH/s, pool 7.47 TH/s (−29 %, 59 shares; the
Poisson spread at this count is ±13 % per σ, so one window this short is a
loose check).

## SASS level (CuAssembler 96a9f72, 2026-12-11)

`PEARL_MODULE_<STEM>=file.cubin` loads a module in place of the embedded one.
CuAssembler round-trips `gemm_dp4a` with identical SASS (1.08–1.10e13, same as
embedded).

| Variant | MAC/s | Finding |
|---|---|---|
| probe: every IDP4A bank conflict removed (wrong results) | 1.223e13 | conflicts cost ~12 % |
| B k-words rotated by 2 in shared memory (correct) | 1.05–1.10e13 | conflicts 53 % → 35 %, but the store-side permute costs more; reverted |

The +12 % is not reachable correctly at 128 registers: ptxas streams each B
column quad through one register quad, so A is never reused and every
accumulator meets A's word in all four banks, a floor of 25 % conflicts for
any correct order or renaming (estimated +2–3 % at best). Reaching OneZeroMiner
(~81 % of DP4A peak per clock) needs a different kernel shape: both fragment
sets live (e.g. one 256-thread block per SM at up to 255 registers, larger
per-thread tile), which also halves shared-memory traffic per MAC.

### Full tile per thread, one block per SM (2026-12-11)

`pearl_gemm_r`: whole 8×16 tile per thread (240 registers, no spills),
128×256 block of 256 threads, with the register pipeline. Correct (GEMM
tests pass) but slower: 1.03e13 vs 1.07–1.09e13 for `pearl_gemm_h` (15 s
runs, alternated). Its compute-only ceiling (global loads removed) is
1.07e13, against 1.35e13 for the half-tile kernel, and removing every bank
conflict (timing probe) adds only 1.5 % (1.053e13). At 8 warps per SM the
shared-memory latency and barriers are not hidden; making it pay off would
need the next chunk's fragments loaded into registers during the current
chunk (no registers left at 240) or hand-scheduled SASS. Not kept.

**Where this leaves the gap:** `pearl_gemm_h` stays the default
(~1.09e13 GEMM, ~10.2–10.8 TH/s mining). Every lever reachable from CUDA C
and from register renaming has now been measured; what remains is
hand-scheduled SASS for the whole inner loop (instruction order, register
allocation and control codes together), a multi-week effort with an
uncertain result.

### B k-word rotation: measured, then reverted (2026-12-11)

Not a Pascal limit: raw IDP4A peaks at 1.82e13 MAC/s on the GTX 1080 (91 % of
20×128×4×clock). Storing Bt's 16-byte K-panel chunks with words rotated by
two, and pairing `a.x·b.z, a.y·b.w, a.z·b.x, a.w·b.y`, cut IDP4A bank
conflicts from 53 % to 31 % and gave +6–7 % GEMM (about 11.4 TH/s uncapped).
It was reverted: at the card's default 215 W the extra draw hard-crashed the
test PC twice (no Xid or thermal record), while the unrotated kernel mined a
full 30-minute pool run uncapped. With `nvidia-smi -pl 150` the rotated
kernel was stable (10.5 vs 9.9 TH/s for unrotated at the same cap), but a
miner that needs a power cap to stay up is not worth 6 %. Revisit only with
a built-in power or clock limit.

### CUTLASS 2.11 Pascal int8 GEMM vs `pearl_gemm_h` (2026-12-11)

Question: does an open (BSD-3) kernel get near OneZeroMiner's ~81 % of DP4A
peak? CUTLASS v2.11.0 (66d9cdd, shallow clone, header-only), device-level
`cutlass::gemm::device::Gemm<int8 RowMajor, int8 ColumnMajor, int8 RowMajor,
int32, OpClassSimt, Sm61, TB, Warp, GemmShape<1,1,4>, LinearCombinationClamp,
2 stages>`, alignment 4: both operands k-contiguous, as in our K-panel
layout. The five tile shapes CUTLASS ships for Sm61 int8 (default config,
`simt_int8_igemm_sm61_perf.cu`, `simt_int8_igemm_sm61.cu`). Shape
2560×24576×65536, 15 s each, GTX 1080 at the 150 W power limit, nvcc 12.0
`-O3 -arch sm_61`. Harness and counter: `/mnt/data/block/cutlass-bench/`
(`igemm_sm61.cu`, `bank.py`). Peak = 20 SM × 128 × 4 MAC × SM clock.

| Kernel (threadblock / warp) | MAC/s | SM MHz | % of peak | Regs | Spills | IDP4A bank conflicts (reuse-aware) |
|---|---|---|---|---|---|---|
| `pearl_gemm_h` (ours, 128×128 block, 8×8 per thread) | 1.00–1.02e13 | ~1770 | 55 % | 128 | 0 | 53 % |
| CUTLASS 128×128×32 / 32×64×32 (default) | 4.13e12 | ~2010 | 20 % | 118 | 0 | 10 % |
| CUTLASS 128×256×32 / 64×64×32 (perf test) | 6.11e12 | ~1980 | 30 % | 212 | 0 | 11 % |
| CUTLASS 256×128×64 / 64×64×64 | **7.57e12** | ~1920 | 38 % | 222 | 0 | 12 % |
| CUTLASS 256×256×16 / 128×64×16 | 3.65e11 | — | 2 % | 255 | 1968 B | 53 % |
| CUTLASS 64×64×16 / 64×64×16 (1 warp) | 1.15e12 | — | 6 % | 213 | 0 | 12 % |

(Clock and percent are from the power log's per-section averages; the two
slowest configs ran too briefly to separate. Bank-conflict column: IDP4A
whose distinct source registers share a bank, not counting an operand
served from the reuse cache; this rule reproduces our earlier 53 % for
`pearl_gemm_h`.) GPU max 67 °C, CPU max 70.1 °C during the whole run.

**Result: no.** The best CUTLASS configuration reaches 38 % of DP4A peak,
about 75 % of `pearl_gemm_h`, nowhere near OneZeroMiner's ~81 %. CUTLASS's
register allocation is much better for banks (10–12 % conflicts vs our
53 %, with large per-thread tiles at 212–222 registers), so bank conflicts
are not what holds it back: its 2-stage `MmaPipelined` Simt mainloop
(shared-memory round trips, barriers, and a lower-occupancy 1-block-per-SM
shape) costs more than the conflicts it avoids. Taking CUTLASS as-is would
make the miner slower; the useful hint is its register layout (warp tile
64×64, 8×8 per thread with A/B fragments placed in distinct banks), which
could inform a hand-scheduled inner loop.
