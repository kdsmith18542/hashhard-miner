# hashhard-miner

CPU and GPU miner for the [HashHard](https://hashhard.cc) pools, covering every
algorithm the pool hosts:

| `--algo` | Pool | Coins |
|---|---|---|
| `scrypt` | `hashhard.cc:3345` (TLS `:3355`) | Litecoin, with Dogecoin, Soqucoin and other merged children |
| `luckyhash` | `hashhard.cc:3344` | Lucky Lode, with Trellis merged |
| `pearlhash` | `stratum+tcp://hashhard.cc:3350` | Pearl (PRL); NVIDIA GPUs only |

Linux and Windows, x86_64. GPL-3.0-only. No dev fee and no telemetry: the
miner talks only to the pools you name. A Linux desktop shell is in
[`app/`](app/README.md) (Tauri T2; no wallet, keys or signing).

## Usage

    hashhard-miner --algo scrypt    --pool hashhard.cc:3345 --user LTC_ADDR.rig --pass "doge=D...,soq=sq1..."
    hashhard-miner --algo scrypt    --pool stratum+ssl://hashhard.cc:3355 --user LTC_ADDR.rig --pass "doge=D...,soq=sq1..."
    hashhard-miner --algo luckyhash --pool hashhard.cc:3344 --user LKYL_ADDR.TRL_ADDR.rig
    hashhard-miner --algo pearlhash --pool stratum+tcp://hashhard.cc:3350 --user prl1p....rig

- **TLS:** prefix the pool with `stratum+ssl://` (HashHard serves Scrypt TLS
  on port 3355). The certificate is verified against the Mozilla root store;
  self-signed or expired certificates are refused. A bare `HOST:PORT` stays
  plaintext, and `stratum+tcp://` is accepted as an explicit plaintext form.

- **Login:** your addresses pick the coins you are paid in. Scrypt: your
  Litecoin address (`.rig` optional), with child-chain payout addresses in
  `--pass` as `coin=address`, comma-separated; or one coin's address alone
  (e.g. `--user D....rig`) to be paid in that coin only. LuckyHash: your Lucky
  Lode address, then your Trellis address (`LKYL.TRL[.rig]`); give only one of
  them (`LKYL[.rig]` or `TRL[.rig]`) to be paid in that coin only. If you leave
  out a merged coin's address, your share of its rewards is forfeited to the
  pool and its operator.
- **Pearl:** NVIDIA only, through CUDA (driver 525 or newer; no toolkit
  needed at run time). First release is tuned and tested on Pascal (GTX 10xx,
  sm_61); newer cards run the same kernel through the driver's JIT but are not
  yet tuned. `--device N` takes the CUDA index from `--list-devices`; `--cpu`
  is refused. `--pearl-dims M,N,K` sets the matrix sizes (default
  2560,24576,65536, about 3.9 GB of GPU memory). Every proof is checked on the
  CPU before it is sent. Hash rate is reported as pool work per second
  (M·N·K per attempt), the unit Pearl pools use.
- **Devices:** every GPU by default, else the CPU. `--cpu`, `--gpu` (both
  allowed), `--threads N`, `--device N` (see `--list-devices`).
- **Failover:** repeat `--pool`; pools are tried in order and reconnects back off
  from 1 s to 60 s. A pool that stops talking (30 s at login, 10 min while
  mining) counts as down. On a backup pool the miner tries the first pool
  again every 10 minutes and stays there once it answers.
- **Safety:** `--max-temp C` pauses a device above C °C and resumes at C−5.
  It reads the first GPU's temperature only, so it is refused with more than
  one GPU selected: run one miner per card (`--device N`).
- **Checks:** `--kat` makes every device find a known block's nonce; `--bench`
  measures hash rate; `--autotune` tunes the Scrypt GPU kernel.
- **Output:** a status line per device every 30 s; `--json` prints one
  `{"v":1,...}` object per line instead. The frozen event schema (`job`,
  `share`, `status`, `device`, `kat`, `bench`, `info`, `error`) is
  [docs/miner-json-v1.md](docs/miner-json-v1.md).

Two builds per OS: `hashhard-miner` (GPU + CPU; needs an OpenCL driver to start)
and `hashhard-miner-cpu` (CPU only, starts anywhere). ASIC miners don't need this
program: point the ASIC at `stratum+tcp://hashhard.cc:3345`, or
`stratum+ssl://hashhard.cc:3355` if its firmware offers TLS.

## Building

    cargo build --release                         # GPU + CPU (links OpenCL)
    cargo build --release --no-default-features   # CPU only
    cargo build --release --features cuda         # + Pearl (needs nvcc 12.x to build)

LuckyHash comes from the public [LuckyLode](https://github.com/kdsmith18542/LuckyLode)
repository, pinned to a commit in `miner/Cargo.toml`. The Pearl proof
format, noise and commitment code follow `zk-pow` and `pearl-blake3` by Pearl
Research Labs (ISC licence, compatible with GPL-3.0-only); the CUDA kernels
in `miner/kernels/pearl/` are our own. Release notes and support
status: [RELEASE_NOTES.md](RELEASE_NOTES.md).
