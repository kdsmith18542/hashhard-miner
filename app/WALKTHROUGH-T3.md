# T3 packaging walkthrough — 2026-12-08

Local Linux build of the Tauri `.deb` and `.AppImage`, with both miner
sidecars and the sidecar SHA-256 manifest.

```text
hashhard-miner-app_0.1.0_amd64.deb       4.1 MiB
hashhard-miner-app_0.1.0_amd64.AppImage 81 MiB
```

`dpkg-deb -c` / AppImage extraction both contain:

```text
usr/bin/hashhard-miner-app
usr/lib/HashHard Miner/bin/hashhard-miner
usr/lib/HashHard Miner/bin/hashhard-miner-cpu
usr/lib/HashHard Miner/bin/sidecar-manifest.json
```

The extracted `.deb` was launched without `HASHHARD_MINER_BIN`. It resolved
the bundled sidecar at `usr/lib/HashHard Miner/bin/hashhard-miner`, loaded
the manifest pin, connected to the in-process mock pool, and submitted
shares. Closing the window killed the sidecar: the PID briefly appeared as
a zombie while the app reaped it, then disappeared. No live orphan.

`app/make-release.sh --no-build` with a temporary minisign key produced
`SHA256SUMS.minisig`; `minisign -Vm` and `sha256sum -c` both passed. The
test key was outside the repo and is not part of the release.

## Updater policy tests

`app/core/tests/updater.rs` signs a fixture artifact with a throwaway
minisign key. The suite passes for:

- valid newer HTTPS manifest + matching minisign signature,
- same-version and older-version refusal,
- HTTP URL and embedded-credential refusal,
- missing-platform refusal,
- tampered artifact and wrong SHA-256 refusal,
- offline fetch returning an error without changing the current version.

```text
cargo test -p hashhard-miner-app-core --test updater
test result: ok. 5 passed; 0 failed
```

The Tauri updater plugin/installer itself is not wired; this is the policy
and verification core it will call.

## Still to do for T3 acceptance

- A real `dpkg -i` / upgrade / `dpkg -r` test on Ubuntu 22.04 and 24.04.
- Operator minisign/GPG key and published public key.
- Tauri updater public key, signed HTTPS manifest, downgrade refusal and
  offline-update test. The updater is not wired yet.
- Release CI with the operator signing environment.
