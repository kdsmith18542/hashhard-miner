# T3 release and signing (Linux)

`app/make-release.sh` builds the two miner sidecars, the Tauri `.deb` and
`.AppImage`, renames the artifacts without spaces, writes `SHA256SUMS`, and
optionally signs it with the operator's minisign key. Artifacts land in the
gitignored `app/dist/`.

```sh
# Unsigned local build:
./app/make-release.sh

# Sign with the operator key (never commit this file):
MINISIGN_SECRET_KEY=/secure/offline/minisign.key ./app/make-release.sh --no-build

# Verify:
minisign -Vm app/dist/SHA256SUMS -p /secure/published/minisign.pub
sha256sum -c app/dist/SHA256SUMS
```

The script never generates or stores a key. The operator owns the offline
minisign/GPG key and the updater public key.

## What the packages contain

- `usr/bin/hashhard-miner-app` — Tauri shell.
- `usr/lib/HashHard Miner/bin/hashhard-miner` — GPU+CPU sidecar.
- `usr/lib/HashHard Miner/bin/hashhard-miner-cpu` — CPU-only sidecar.
- `usr/lib/HashHard Miner/bin/sidecar-manifest.json` — SHA-256 pins for both
  sidecars; the shell verifies the GPU sidecar before start when the bundled
  manifest is present.
- The AppImage carries the same tree under `usr/lib/HashHard Miner/`.

The `.deb` depends on `libwebkit2gtk-4.1-0` and `libgtk-3-0`.

## Update policy (implemented in app-core)

`app/core/src/updater.rs` implements the signed-update policy without a
network or GUI dependency:

- manifest parsing (Tauri-style `version` + `platforms` map),
- HTTPS-only manifest and artifact URLs (no embedded credentials),
- semver comparison with same-version/downgrade refusal,
- optional artifact SHA-256 check,
- minisign verification of the artifact with the app's pinned public key,
- an explicit offline error that leaves the current version untouched.

`app/core/tests/updater.rs` signs a fixture artifact with a throwaway
minisign test key. Only the public key and one signature are committed; the
secret key is not in the repository. The test proves a valid newer update,
tamper refusal, wrong-hash refusal, HTTP refusal, missing-platform refusal,
same-version/downgrade refusal, and offline behaviour.

The actual Tauri updater plugin/installer is **not** wired yet. A future
signed update channel must use the operator's public key and an HTTPS
manifest endpoint; do not publish one before that ticket is complete.

## CI

`.github/workflows/app.yml` builds both sidecars, runs the app/core and
app tests plus clippy, builds the `.deb` and `.AppImage`, writes the
unsigned `SHA256SUMS`/`release.json`, and uploads `app/dist/`. Signing is
deliberately an offline operator step; the workflow does not receive the
minisign secret key.

## Still operator-gated

- The minisign/GPG secret key and an offline signing environment.
- The Tauri updater public key, HTTPS manifest URL, and installer wiring.
- Install / upgrade / uninstall tests on Ubuntu 22.04 and 24.04.
- A clean-VM launch test with no Rust/Node toolchain and no admin prompt.
