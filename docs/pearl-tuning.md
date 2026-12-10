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
