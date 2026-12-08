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
a mismatch refuses to start the miner. Packaging (T3) will replace this
development path with the bundled sidecar and a signed updater.

## Packaging (T3 start)

```sh
./app/make-release.sh              # deb + AppImage + SHA256SUMS
MINISIGN_SECRET_KEY=/offline/key ./app/make-release.sh --no-build
```

Packages carry both `hashhard-miner` and `hashhard-miner-cpu` under
`usr/lib/HashHard Miner/bin`, plus `sidecar-manifest.json`. The shell
resolves that resource directory at startup and verifies the GPU sidecar
against the manifest before starting it. See [`RELEASE.md`](RELEASE.md)
and [`WALKTHROUGH-T3.md`](WALKTHROUGH-T3.md) for signing and the remaining
install/updater work.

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

The updater policy tests use a throwaway minisign key fixture:

```sh
cargo test -p hashhard-miner-app-core --test updater
```

## Security boundary

- No `shell`, `open`, `fs` or updater plugin is installed. Only
  `core:default` is permitted.
- The miner path is resolved once; argv is built from a validated profile
  and passed directly to `Command`, never through a shell.
- On Linux the child gets `PR_SET_PDEATHSIG(SIGTERM)` and its own process
  group; stop sends group SIGTERM then SIGKILL after three seconds.
- The shell has no private-key, seed, wallet-file, signing or exchange code.
- The webview loads only local files; the CSP has no remote script/style
  origins.
