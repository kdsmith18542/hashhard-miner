#!/bin/sh
# Sign already-built artifacts in app/dist and write latest.json.
# Run this on the offline signing machine; it never builds anything.
#
#   MINISIGN_SECRET_KEY=/secure/offline/minisign.key \
#   HASHHARD_UPDATE_BASE_URL=https://updates.hashhard.cc/hashhard-miner-app \
#   ./app/sign-release.sh
#
# The app binary must already have been built with the production
# HASHHARD_UPDATE_ENDPOINT and HASHHARD_UPDATER_PUBKEY.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' app/src-tauri/Cargo.toml | head -1)
[ -n "$version" ] || { echo "cannot read app version" >&2; exit 1; }
[ -n "${MINISIGN_SECRET_KEY:-}" ] || {
    echo "MINISIGN_SECRET_KEY is required" >&2
    exit 1
}
[ -n "${HASHHARD_UPDATE_BASE_URL:-}" ] || {
    echo "HASHHARD_UPDATE_BASE_URL is required" >&2
    exit 1
}
case "$HASHHARD_UPDATE_BASE_URL" in
    https://*) ;;
    *) echo "HASHHARD_UPDATE_BASE_URL must start with https://" >&2; exit 1 ;;
esac

deb="hashhard-miner-app_${version}_amd64.deb"
appimage="hashhard-miner-app_${version}_amd64.AppImage"
for name in "$deb" "$appimage"; do
    [ -f "app/dist/$name" ] || {
        echo "missing app/dist/$name" >&2
        exit 1
    }
done

(
    cd app/dist
    sha256sum "$deb" "$appimage" > SHA256SUMS
)

sign_artifact() {
    file=$1
    comment=$(printf 'timestamp:%s\tfile:%s\tversion:%s' \
        "$(date +%s)" "$(basename "$file")" "$version")
    minisign -Sm "$file" -s "$MINISIGN_SECRET_KEY" -t "$comment" >/dev/null
}
sign_artifact "app/dist/$deb"
sign_artifact "app/dist/$appimage"
minisign -Sm app/dist/SHA256SUMS -s "$MINISIGN_SECRET_KEY" \
    -t "hashhard-miner-app $version" >/dev/null

BASE_URL="$HASHHARD_UPDATE_BASE_URL" VERSION="$version" \
    PUB_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    NOTES="${HASHHARD_UPDATE_NOTES:-HashHard Miner $version}" \
    python3 - <<'PY'
import base64, hashlib, json, os, pathlib
base = pathlib.Path("app/dist")
version = os.environ["VERSION"]
base_url = os.environ["BASE_URL"].rstrip("/")

files = {}
for name in (f"hashhard-miner-app_{version}_amd64.deb",
             f"hashhard-miner-app_{version}_amd64.AppImage"):
    p = base / name
    files[name] = {"bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
(base / "release.json").write_text(json.dumps({
    "product": "hashhard-miner-app",
    "version": version,
    "signed": True,
    "files": files,
}, indent=2) + "\n")

def entry(name):
    return {
        "signature": base64.b64encode((base / f"{name}.minisig").read_bytes()).decode(),
        "url": f"{base_url}/{name}",
    }

appimage = f"hashhard-miner-app_{version}_amd64.AppImage"
deb = f"hashhard-miner-app_{version}_amd64.deb"
manifest = {
    "version": version,
    "notes": os.environ["NOTES"],
    "pub_date": os.environ["PUB_DATE"],
    "platforms": {
        "linux-x86_64-appimage": entry(appimage),
        "linux-x86_64": entry(appimage),
        "linux-x86_64-deb": entry(deb),
    },
}
(base / "latest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(base / "latest.json")
PY

echo "signed artifacts in app/dist:"
ls -lh app/dist/*.minisig app/dist/latest.json
