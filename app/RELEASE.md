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

## Still operator-gated

- The minisign/GPG secret key and an offline signing environment.
- The Tauri updater public key, HTTPS manifest URL, downgrade policy and
  signature verification. The updater is **not** wired yet; do not publish
  an update channel before T3's updater ticket is complete.
- Install / upgrade / uninstall tests on Ubuntu 22.04 and 24.04.
- A clean-VM launch test with no Rust/Node toolchain and no admin prompt.
