# T3 release and signing (Linux)

`app/make-release.sh` builds the two miner sidecars, the Tauri `.deb` and
`.AppImage`, renames the artifacts without spaces, writes `SHA256SUMS`, and
optionally signs it with the operator's minisign key. Artifacts land in the
gitignored `app/dist/`.

**Current release: `0.1.1`, signed with key `2296C78386010DF6` and published
at `https://updates.hashhard.cc/hashhard-miner-app/`.**

```sh
# Unsigned local build:
./app/make-release.sh

# Sign artifacts and write the updater manifest (never commit the key):
MINISIGN_SECRET_KEY=/secure/offline/minisign.key \
HASHHARD_UPDATE_BASE_URL=https://updates.example/hashhard \
./app/make-release.sh --no-build

# Verify:
minisign -Vm app/dist/SHA256SUMS -p /secure/published/minisign.pub
sha256sum -c app/dist/SHA256SUMS
```

The script never generates or stores a key. The operator owns the offline
minisign/GPG key and the updater public key.

## Production update channel

- Manifest: `https://updates.hashhard.cc/hashhard-miner-app/latest.json`
- Artifacts: `https://updates.hashhard.cc/hashhard-miner-app/`
- Public key: `app/updater.pub` (key ID `2296C78386010DF6`)
- Hosting: Caddy site `updates.hashhard.cc`, root
  `/var/www/hashhard-updates` on `hashhard-dedi`; the site snippet is kept in
  the HashHard repo at `deploy/Caddyfile.updates.snippet`.

Build unsigned artifacts with the production endpoint and public key baked
in:

```sh
HASHHARD_UPDATE_ENDPOINT=https://updates.hashhard.cc/hashhard-miner-app/latest.json \
HASHHARD_UPDATER_PUBKEY="$(cat app/updater.pub)" \
./app/make-release.sh
```

`app/sign-release.sh` signs artifacts that are already in `app/dist/` and
writes `latest.json`. Run it on the offline signing machine:

```sh
MINISIGN_SECRET_KEY=/secure/offline/hashhard-miner-updates.key \
HASHHARD_UPDATE_BASE_URL=https://updates.hashhard.cc/hashhard-miner-app \
./app/sign-release.sh
```

Then upload the two artifacts, their `.minisig` files, `latest.json`,
`SHA256SUMS`, `SHA256SUMS.minisig`, and `release.json` to the hosting root.
Do not publish unsigned artifacts.

## What the packages contain

- `usr/bin/hashhard-miner-app` — Tauri shell.
- `usr/share/hashhard-miner/bin/hashhard-miner` — GPU+CPU sidecar.
- `usr/share/hashhard-miner/bin/hashhard-miner-cpu` — CPU-only sidecar.
- `usr/share/hashhard-miner/bin/sidecar-manifest.json` — SHA-256 pins for
  both sidecars; the shell verifies the GPU sidecar before start when the
  bundled manifest is present.
- The AppImage carries the same tree under `<AppDir>/usr/share/`. Keeping the
  sidecars out of Tauri's resource dir prevents `linuxdeploy` from rewriting
  their ELF rpaths after `sidecar-manifest.json` is generated.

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

## Tauri updater plugin/installer

`app/src-tauri/src/updater_flow.rs` bridges the real Tauri updater plugin to
the tested app-core policy. The UI exposes **Check for updates** and
**Install update** through the `check_updates` / `install_update` commands.

- The plugin config sets `allowDowngrades = false` and
  `requireSignedVersion = true`. The latter checks the `version:` field in the
  minisign trusted comment against the manifest version, so a tampered
  manifest cannot relabel an older signed artifact as a newer release.
- `HASHHARD_UPDATE_ENDPOINT` must be `https://`; `check_updates` rejects
  anything else before the plugin makes a request.
- Release builds bake in the endpoint and public key:

  ```sh
  HASHHARD_UPDATE_ENDPOINT=https://updates.example/hashhard/latest.json \
  HASHHARD_UPDATER_PUBKEY="$(base64 -w0 /offline/minisign.pub)" \
  MINISIGN_SECRET_KEY=/offline/minisign.key \
  HASHHARD_UPDATE_BASE_URL=https://updates.example/hashhard \
  ./app/make-release.sh
  ```

  The environment variables still override the baked values at runtime,
  which is useful for internal testing. `HASHHARD_UPDATER_PUBKEY` accepts the
  full minisign public-key text or its base64 form.
- With `MINISIGN_SECRET_KEY` set, `make-release.sh` signs each artifact. The
  trusted comment is `timestamp:<unix>\tfile:<name>\tversion:<version>`.
  With `HASHHARD_UPDATE_BASE_URL` also set, it writes `latest.json` with
  `linux-x86_64-appimage`, `linux-x86_64-deb`, and a generic
  `linux-x86_64` (AppImage) entry. Publish the manifest and both artifacts
  under the same HTTPS base.
- In-place self-update is supported for the AppImage. A `.deb` install routes
  through `dpkg -i`, so it needs package-manager privileges; distro-managed
  installs should normally be upgraded through the package manager.

`app/src-tauri/tests/updater_flow.rs` drives the real plugin against a local
fixture server with a throwaway key and a temp AppImage target. It covers
newer-version acceptance, downgrade refusal, signed-version mismatch refusal,
missing-version refusal, download + signature verification + in-place write,
and offline failure without touching the current binary. The local endpoint
is HTTP only in the debug test; production commands enforce HTTPS.

## CI

`.github/workflows/app.yml` builds both sidecars, runs the app/core and
app tests plus clippy, builds the `.deb` and `.AppImage`, writes the
unsigned `SHA256SUMS`/`release.json`, and uploads `app/dist/`. Signing is
deliberately an offline operator step; the workflow does not receive the
minisign secret key.

## Still operator-gated

- Future release signing and version bumps. `0.1.1` is signed and published;
  every subsequent release needs the offline key again.
- A full desktop-VM pass on 22.04/24.04 is optional. Clean LXD containers
  have passed real `apt` install, launch under Xvfb, upgrade and remove,
  plus a 500-submit sidecar run on each image, and the production updater
  drill installed `0.1.1` in place.
- Building on an Ubuntu 22.04 baseline if the cosmetic weak-GLIBC warning in
  the 24.04-built GPU sidecar is not acceptable.
- A clean-VM launch test with no Rust/Node toolchain and no admin prompt.
