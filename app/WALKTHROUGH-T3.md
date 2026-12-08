# T3 packaging walkthrough — 2026-12-08

Local Linux build of the Tauri `.deb` and `.AppImage`, with both miner
sidecars, the sidecar SHA-256 manifest, signed update artifacts and a
throwaway-root install drill.

```text
hashhard-miner-app_0.1.0_amd64.deb       5.7 MiB
hashhard-miner-app_0.1.0_amd64.AppImage  82 MiB
```

`dpkg-deb -c` and AppImage extraction both contain:

```text
usr/bin/hashhard-miner-app
usr/share/hashhard-miner/bin/hashhard-miner
usr/share/hashhard-miner/bin/hashhard-miner-cpu
usr/share/hashhard-miner/bin/sidecar-manifest.json
```

The sidecars live outside Tauri's resource dir (`usr/lib/HashHard Miner`)
on purpose: `linuxdeploy` rewrites the ELF rpath of every binary under
`usr/lib`, which changes its SHA-256 after `sidecar-manifest.json` was
generated. The AppImage copy matched the manifest after the move; the
`.deb` copy matched before and after.

The AppImage was launched with a scratch `XDG_CONFIG_HOME` and
`APPIMAGE_EXTRACT_AND_RUN=1`, without `HASHHARD_MINER_BIN`. The process list
showed the sidecar running from
`…/usr/share/hashhard-miner/bin/hashhard-miner`, so the manifest pin passed
at the new path. Its mock pool received continuous accepted submits. Closing
the window left no app or miner process behind.

The `.deb` installs the same files at `/usr/share/hashhard-miner/bin`; the
package drill below checks their presence and removal. T2's lifecycle
walkthrough already covered the dev-build start/stop/close path.

## Update policy and plugin tests

`app/core/tests/updater.rs` covers the policy: HTTPS-only manifest and
artifact URLs, semver downgrade refusal, minisign verification, SHA-256
checks, missing-platform refusal and an offline error that leaves the
current version intact.

`app/src-tauri/tests/updater_flow.rs` drives the real Tauri updater plugin
through a local fixture server with a throwaway minisign key and a temp
AppImage target. The suite passes for:

- newer signed manifest accepted, older version refused
  (`allowDowngrades = false`),
- a manifest that relabels an artifact signed for `0.2.0` as `0.3.0`
  refused (`requireSignedVersion = true`),
- a signature with no `version:` trusted-comment field refused,
- artifact download, signature verification and in-place AppImage write,
- offline endpoint returning an error without touching the target binary.

```text
cargo test --manifest-path app/src-tauri/Cargo.toml --test updater_flow
test result: ok. 5 passed; 0 failed
```

The test endpoint is HTTP only because it is a debug build. The production
`check_updates` command validates the endpoint with app-core's HTTPS-only
rule before the plugin makes a request.

## Signed update artifacts

`app/make-release.sh` was run with a temporary minisign key and
`HASHHARD_UPDATE_BASE_URL=https://updates.example.invalid/hashhard-miner-app`.
It signed each artifact and wrote:

```text
hashhard-miner-app_0.1.0_amd64.AppImage.minisig
hashhard-miner-app_0.1.0_amd64.deb.minisig
SHA256SUMS.minisig
latest.json
```

Each artifact signature's trusted comment contains
`timestamp:<unix>  file:<name>  version:0.1.0`. `minisign -Vm` passed for
both artifacts and `SHA256SUMS`; `sha256sum -c SHA256SUMS` passed.
`latest.json` has `linux-x86_64-appimage`, `linux-x86_64-deb` and a generic
`linux-x86_64` (AppImage) entry, each with the base64 signature Tauri
expects. The throwaway key is outside the repo and is not part of a release.

## Production 0.1.1 update drill

The production channel is live at
`https://updates.hashhard.cc/hashhard-miner-app/` (Caddy static vhost,
valid certificate, `latest.json` served `no-cache`, artifacts immutable).
`0.1.1` was signed with the production key (`2296C78386010DF6`); both
artifacts, `SHA256SUMS`, and the downloaded HTTPS copies passed
`minisign -Vm` and `sha256sum -c`.

The in-app update path was exercised with the **0.1.0** extracted AppImage
tree:

- launched with the production endpoint/public key (the 0.1.0 build
  predates the baked production values),
- **Check for updates** reported `available: 0.1.1`,
- **Install update** downloaded and verified the signed AppImage,
- the installed file became exactly the hosted artifact:
  `176c9a73c140c102b3938c301f2e43150cff9d3f4e65f657cf816db6b82ed75d`,
- the UI reported `installed 0.1.1; restart to use it`.

A local DNS override was used for this drill because this machine’s resolver
had not yet caught up with the new `updates` record; the server and public
resolver both returned `40.160.34.83`.

## dpkg install / upgrade / remove drill

The host has no sudo password, so the drill used a throwaway dpkg root as
fake root:

```sh
unshare -Ur dpkg --root=/tmp/opencode/dpkg-drill/root \
  --admindir=/tmp/opencode/dpkg-drill/root/var/lib/dpkg \
  --instdir=/tmp/opencode/dpkg-drill/root \
  --log=/tmp/opencode/dpkg-drill/root/var/log/dpkg.log \
  --force-depends -i <package.deb>
```

The package was installed as `0.1.0`, upgraded to a repacked `0.1.0+drill1`
(`dpkg-deb --root-owner-group`), then removed. `dpkg-query` reported the
expected versions before and after the upgrade, and the shell binary plus
both sidecars were gone after removal. `--force-depends` only skips the
WebKitGTK/GTK dependencies, which are not installed inside the empty root.

```text
hash-hard-miner 0.1.0
hash-hard-miner 0.1.0+drill1
PASS: install 0.1.0 -> upgrade 0.1.0+drill1 -> remove
```

## Clean Ubuntu 22.04 / 24.04 install drill

The dedicated server ran disposable LXD containers (`ubuntu:22.04` and
`ubuntu:24.04`, host kernel 7.0). In each clean userspace:

- `apt-get install /tmp/hashhard-miner-app_0.1.0_amd64.deb` resolved
  WebKitGTK/GTK from the Ubuntu archive, installed `hash-hard-miner 0.1.0`,
  and both sidecar hashes matched the bundled manifest.
- The installed `/usr/bin/hashhard-miner-app` opened a 1040x720 window under
  Xvfb and exited when killed.
- `apt-get install ..._0.1.0+drill1_amd64.deb` upgraded the package;
  `dpkg-query` reported `0.1.0+drill1`.
- `apt-get remove hash-hard-miner` removed the package, and both
  `/usr/bin/hashhard-miner-app` and `/usr/share/hashhard-miner` were gone.

The GPU+CPU sidecar was also run in CPU mode against the mock pool on both
images: 500 accepted submits on 22.04 and 515 on 24.04. On 22.04 the GPU
binary prints a weak `GLIBC_2.39` warning for `pidfd_getpid` /
`pidfd_spawnp`; those symbols are optional fallbacks, and mining continued
normally. Building on a 22.04 baseline would remove that cosmetic warning.

## Still to do for T3 acceptance

- A full desktop-VM pass on 22.04/24.04 is optional; the clean-container
  drill above covers package install, launch, upgrade, remove and sidecar
  execution, and the production 0.1.1 updater drill passed.
- Build on an Ubuntu 22.04 baseline to remove the cosmetic weak-GLIBC
  warning (or confirm it is acceptable for the supported range).
- Future release signing/versioning remains an operator step.
- Release CI with the operator signing environment, if CI signing is chosen.
- Windows packaging and Authenticode.
