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
#   *.minisig               (per-artifact updater signatures)
#   latest.json             (signed updates + HASHHARD_UPDATE_BASE_URL)
#   release.json
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' app/src-tauri/Cargo.toml | head -1)
[ -n "$version" ] || { echo "cannot read app version" >&2; exit 1; }

if [ "${1:-}" != "--no-build" ]; then
    ./app/build-sidecars.sh
    # A previous aborted bundle can leave the binary patched with a stale
    # bundle type or a half-populated AppDir. Force a clean link and AppDir so
    # both packages get the right marker and neither reuses stale sidecars.
    rm -f app/src-tauri/target/release/hashhard-miner-app
    rm -rf app/src-tauri/target/release/bundle/appimage/*.AppDir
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
    # The updater verifies each artifact itself. Its trusted comment carries
    # the version so a tampered manifest cannot relabel an older signature.
    sign_artifact() {
        file=$1
        comment=$(printf 'timestamp:%s\tfile:%s\tversion:%s' \
            "$(date +%s)" "$(basename "$file")" "$version")
        minisign -Sm "$file" -s "$MINISIGN_SECRET_KEY" -t "$comment" >/dev/null
    }
    sign_artifact "app/dist/hashhard-miner-app_${version}_amd64.deb"
    sign_artifact "app/dist/hashhard-miner-app_${version}_amd64.AppImage"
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

if [ "$signed" = true ] && [ -n "${HASHHARD_UPDATE_BASE_URL:-}" ]; then
    case "$HASHHARD_UPDATE_BASE_URL" in
        https://*) ;;
        *) echo "HASHHARD_UPDATE_BASE_URL must start with https://" >&2; exit 1 ;;
    esac
    BASE_URL="$HASHHARD_UPDATE_BASE_URL" VERSION="$version" \
        PUB_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        NOTES="${HASHHARD_UPDATE_NOTES:-HashHard Miner $version}" \
        python3 - <<'PY'
import base64, json, os, pathlib
dist = pathlib.Path("app/dist")
version = os.environ["VERSION"]
base_url = os.environ["BASE_URL"].rstrip("/")

def entry(name):
    return {
        "signature": base64.b64encode((dist / f"{name}.minisig").read_bytes()).decode(),
        "url": f"{base_url}/{name}",
    }

appimage = f"hashhard-miner-app_{version}_amd64.AppImage"
deb = f"hashhard-miner-app_{version}_amd64.deb"
platforms = {
    # Specific keys first; the plugin tries `-appimage`/`-deb`, then falls
    # back to the generic `linux-x86_64` key.
    "linux-x86_64-appimage": entry(appimage),
    "linux-x86_64": entry(appimage),
    "linux-x86_64-deb": entry(deb),
}
manifest = {
    "version": version,
    "notes": os.environ["NOTES"],
    "pub_date": os.environ["PUB_DATE"],
    "platforms": platforms,
}
path = dist / "latest.json"
path.write_text(json.dumps(manifest, indent=2) + "\n")
print(path)
PY
fi

echo "artifacts in app/dist:"
ls -lh app/dist
if [ "$signed" = true ]; then
    echo "verify with: minisign -Vm app/dist/SHA256SUMS -p <operator-pubkey>"
    if [ -f app/dist/latest.json ]; then
        echo "updater manifest: app/dist/latest.json"
    else
        echo "set HASHHARD_UPDATE_BASE_URL to also write latest.json"
    fi
else
    echo "unsigned (set MINISIGN_SECRET_KEY to sign artifacts and SHA256SUMS)"
fi
