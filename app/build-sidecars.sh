#!/bin/sh
# Build the two miner sidecars and stage them for the Tauri bundle.
# Run from anywhere; paths are relative to the repository root.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

# The GPU sidecar also mines Pearl through CUDA (nvcc needed to build; the
# CUDA driver is loaded at run time, so the binary still starts without it).
cargo build --release -p hashhard-miner --features cuda
mkdir -p app/src-tauri/bin
cp target/release/hashhard-miner app/src-tauri/bin/hashhard-miner

# Keep the CPU-only build in a separate target dir so it cannot overwrite
# the GPU build we just staged.
CARGO_TARGET_DIR=target-cpu cargo build --release -p hashhard-miner --no-default-features
cp target-cpu/release/hashhard-miner app/src-tauri/bin/hashhard-miner-cpu
chmod 755 app/src-tauri/bin/hashhard-miner app/src-tauri/bin/hashhard-miner-cpu

python3 - <<'PY'
import hashlib, json, pathlib
base = pathlib.Path("app/src-tauri/bin")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
manifest = {
    "version": "0.1.2",
    "gpu": {"path": "bin/hashhard-miner", "sha256": sha(base / "hashhard-miner")},
    "cpu": {"path": "bin/hashhard-miner-cpu", "sha256": sha(base / "hashhard-miner-cpu")},
}
(base / "sidecar-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
PY
