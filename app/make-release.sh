#!/bin/sh
# Build the T3 Linux artifacts and a SHA256SUMS file. Signing is optional
# and uses the operator's minisign secret key; this script never creates or
# stores a key.
#
#   ./app/make-release.sh              # build sidecars + app, then package
#   ./app/make-release.sh --no-build   # package/sign existing artifacts
#
# Outputs (gitignored): app/dist/
#   hashhard-miner-app_<version>_amd64.deb
#   hashhard-miner-app_<version>_amd64.AppImage
#   SHA256SUMS
#   SHA256SUMS.minisig      (only when MINISIGN_SECRET_KEY is set)
#   release.json
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' app/src-tauri/Cargo.toml | head -1)
[ -n "$version" ] || { echo "cannot read app version" >&2; exit 1; }

if [ "${1:-}" != "--no-build" ]; then
    ./app/build-sidecars.sh
    (
        cd app/src-tauri
        npx --yes @tauri-apps/cli@2.13.0 build --bundles deb,appimage
    )
fi

src_deb="app/src-tauri/target/release/bundle/deb/HashHard Miner_${version}_amd64.deb"
src_img="app/src-tauri/target/release/bundle/appimage/HashHard Miner_${version}_amd64.AppImage"
[ -f "$src_deb" ] || { echo "missing $src_deb" >&2; exit 1; }
[ -f "$src_img" ] || { echo "missing $src_img" >&2; exit 1; }

rm -rf app/dist
mkdir -p app/dist
cp "$src_deb" "app/dist/hashhard-miner-app_${version}_amd64.deb"
cp "$src_img" "app/dist/hashhard-miner-app_${version}_amd64.AppImage"
(
    cd app/dist
    sha256sum "hashhard-miner-app_${version}_amd64.deb" \
        "hashhard-miner-app_${version}_amd64.AppImage" > SHA256SUMS
)

signed=false
if [ -n "${MINISIGN_SECRET_KEY:-}" ]; then
    minisign -Sm app/dist/SHA256SUMS -s "$MINISIGN_SECRET_KEY" \
        -t "hashhard-miner-app $version" >/dev/null
    signed=true
fi

VERSION="$version" SIGNED="$signed" python3 - <<'PY'
import hashlib, json, os, pathlib
base = pathlib.Path("app/dist")
version = os.environ["VERSION"]
files = {}
for name in (f"hashhard-miner-app_{version}_amd64.deb",
             f"hashhard-miner-app_{version}_amd64.AppImage"):
    p = base / name
    files[name] = {"bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
manifest = base / "release.json"
manifest.write_text(json.dumps({
    "product": "hashhard-miner-app",
    "version": version,
    "signed": os.environ["SIGNED"] == "true",
    "files": files,
}, indent=2) + "\n")
print(manifest)
PY

echo "artifacts in app/dist:"
ls -lh app/dist
if [ "$signed" = true ]; then
    echo "verify with: minisign -Vm app/dist/SHA256SUMS -p <operator-pubkey>"
else
    echo "unsigned (set MINISIGN_SECRET_KEY to sign SHA256SUMS)"
fi
