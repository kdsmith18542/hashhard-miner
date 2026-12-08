# HashHard Miner desktop app (Tauri T2)

A thin Linux desktop shell around the released `hashhard-miner` CLI. It is
**not a wallet**: it has no keys, balances, signing, exchange or telemetry.
The sidecar mines to the address in the selected profile; the shell only
supervises it and displays the `--json` v1 stream.

## Layout

```text
app/core/        headless profile store + sidecar supervisor (tested)
app/src-tauri/   Tauri 2 shell, commands and capability file
app/ui/          local-only HTML/CSS/JS (no remote assets, no bundler)
```

`app/core` is part of the main workspace and runs in ordinary CI.
`app/src-tauri` is deliberately a standalone workspace so the
cross-platform miner CI does not need a WebKit/Tauri toolchain.

## Build and run (Linux)

Prerequisites: Rust, GTK 3, WebKitGTK 4.1 development packages.

```sh
# Build the miner sidecar first (the shell never uses a shell plugin).
cargo build -p hashhard-miner

# Build the app (Tauri 2.11.1+).
cargo build --manifest-path app/src-tauri/Cargo.toml

# Run it. In a debug build the shell resolves target/debug/hashhard-miner
# automatically; override with HASHHARD_MINER_BIN.
cargo run --manifest-path app/src-tauri/Cargo.toml
```

The app stores profiles at
`$XDG_CONFIG_HOME/hashhard-miner/profiles.json` (0600; directory 0700).
Profiles contain public pool/login/device settings only. The pool password
is entered at start time and is **not persisted**.

`HASHHARD_MINER_SHA256` optionally pins the exact sidecar SHA-256. When set,
a mismatch refuses to start the miner. Packages use the bundled sidecar and
`sidecar-manifest.json` instead of the development path.

## Packaging (T3)

```sh
./app/make-release.sh              # deb + AppImage + SHA256SUMS
MINISIGN_SECRET_KEY=/offline/key HASHHARD_UPDATE_BASE_URL=https://updates.example/hashhard \
  ./app/make-release.sh --no-build
```

Packages carry both `hashhard-miner` and `hashhard-miner-cpu` under
`usr/share/hashhard-miner/bin`, plus `sidecar-manifest.json`. The shell
resolves that directory at startup and verifies each sidecar against its
manifest pin before starting it. Profiles that mine on a GPU (or name a
device), and the device list, run `hashhard-miner`, which needs the OpenCL
loader `libOpenCL.so.1` (the `.deb` depends on `ocl-icd-libopencl1`; AppImage
users install it themselves). CPU-only profiles run `hashhard-miner-cpu`,
which needs no OpenCL. The sidecars are deliberately outside the Tauri
resource dir so AppImage tooling cannot rewrite them after the manifest is
hashed. Signed builds also produce
per-artifact minisign signatures and `latest.json` for the Tauri updater;
the UI exposes Check for updates / Install update. See
[`RELEASE.md`](RELEASE.md) and [`WALKTHROUGH-T3.md`](WALKTHROUGH-T3.md).

## Tests

```sh
cargo test -p hashhard-miner-app-core
cargo test --manifest-path app/src-tauri/Cargo.toml
```

The core integration test starts the real `hashhard-miner` binary against
an in-process mock Scrypt pool, observes `job` and accepted `share` events,
then stops the sidecar and verifies the process is gone. It is Linux-only
and needs `cargo test --workspace` (or a prior `cargo build -p
hashhard-miner`) so the sidecar exists.

The Tauri package build script requires the staged sidecars; run
`./app/build-sidecars.sh` once before `cargo test --manifest-path
app/src-tauri/Cargo.toml` in a fresh checkout.

The updater tests use a throwaway minisign key fixture. The core suite covers
the policy; the Tauri suite drives the real updater plugin against a local
fixture server and a temp AppImage target:

```sh
cargo test -p hashhard-miner-app-core --test updater
cargo test --manifest-path app/src-tauri/Cargo.toml --test updater_flow
```

## Security boundary

- No `shell`, `open` or `fs` plugin is installed; only the updater plugin is
  registered, and only `core:default` is permitted.
- The miner path is resolved once; argv is built from a validated profile
  and passed directly to `Command`, never through a shell.
- On Linux the child gets `PR_SET_PDEATHSIG(SIGTERM)` and its own process
  group; stop sends group SIGTERM then SIGKILL after three seconds.
- The shell has no private-key, seed, wallet-file, signing or exchange code.
- The webview loads only local files; the CSP has no remote script/style
  origins.
