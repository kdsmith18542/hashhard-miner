# hashhard-miner

CPU and GPU miner for the [HashHard](https://hashhard.cc) pools. GPL-3.0-only;
source: https://github.com/kdsmith18542/hashhard-miner. No dev fee, no telemetry.

## Unreleased

- **Pearl (PRL), NVIDIA:** `--algo pearlhash` mines Pearl cert v3 on
  `stratum+tcp://hashhard.cc:3350` with our own CUDA DP4A kernel, sending
  plain proofs that are checked on the CPU first. Pascal (GTX 10xx) only in
  this release; other generations run but are untested. GTX 1080: about
  11.4 TH/s (OneZeroMiner 1.8.7: about 14 TH/s on the same card). The desktop
  app has a Pearl profile type and a "Pearl 3350" preset.

- **Stratum TLS:** `--pool stratum+ssl://host:port` (also `stratum+tls://`)
  connects over TLS and verifies the pool's certificate against the Mozilla
  root store. A bare `host:port` stays plaintext, and `stratum+tcp://` is an
  explicit plaintext form. The desktop app now offers TCP 3345 / TLS 3355
  presets and keeps the scheme in the saved profile.

## Changes in v0.1.2

- **JSON v1 desktop contract:** `--json` now emits structured `job`,
  `device`, `kat`, `bench` and `autotune` events in addition to `status`,
  `share`, `info` and `error`. The frozen schema is
  [docs/miner-json-v1.md](docs/miner-json-v1.md); unknown events/fields are
  ignored, so the desktop app can never depend on console text.
- **No change to mining:** the pool dialects, backends and plain-text
  output remain the same.

## Changes in v0.1.1

- **Failback:** with more than one `--pool`, the miner on a backup pool tries
  the first pool again every 10 minutes and stays once it answers.
- **Temperature:** the 30-second status line and `--json` status show each
  device's last temperature reading.

## Downloads

| File | Contents |
|---|---|
| `hashhard-miner-<version>-linux-x86_64.tar.gz` | `hashhard-miner` (GPU + CPU) and `hashhard-miner-cpu` |
| `hashhard-miner-<version>-windows-x86_64.zip` | `hashhard-miner.exe` (GPU + CPU) and `hashhard-miner-cpu.exe` |
| `SHA256SUMS` | checksums of both archives; also published on hashhard.cc/help |

`hashhard-miner` needs an OpenCL GPU driver installed (NVIDIA or AMD), even to
mine on the CPU. On a machine without one, use `hashhard-miner-cpu`.

Linux builds need glibc 2.31 or newer (Ubuntu 20.04, Debian 11, and HiveOS
images built on Ubuntu 20.04 or later).

## Support status

- **Linux + NVIDIA**: tested on a GTX 1080. Scrypt mined live on hashhard.cc
  (GPU 10 min, 129 shares, 0 rejected); LuckyHash passes its known-answer
  test and benchmark, with its live run still to come.
- **Windows**: *experimental* until it has been tested on real hardware. The
  build and the CPU known-answer test run in CI.
- **AMD GPUs**: *experimental, untested*. OpenCL is vendor-neutral, but the
  kernels are tuned only for NVIDIA Pascal.

Antivirus tools often flag cryptocurrency miners. Check the SHA-256 of your
download against `SHA256SUMS` here and on hashhard.cc/help before allowing it.

## Quick start

    hashhard-miner --algo scrypt    --pool hashhard.cc:3345 --user LTC_ADDR.rig --pass "doge=D...,soq=sq1..."
    hashhard-miner --algo luckyhash --pool hashhard.cc:3344 --user LKYL_ADDR.TRL_ADDR.rig
    hashhard-miner --list-devices    # GPUs and their --device numbers
    hashhard-miner --algo scrypt --kat   # check every device against a known block
