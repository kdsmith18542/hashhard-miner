# T2 acceptance walkthrough — 2026-12-08

Manual Linux GUI walkthrough of the Tauri shell against an in-process mock
Scrypt pool. No live pool, no real mining, no wallet.

Environment: Tauri 2.13 / WebKitGTK 4.1, Linux x86_64, dev build
(`app/src-tauri/target/debug/hashhard-miner-app`), sidecar
`target/debug/hashhard-miner` 0.1.2, XDG config redirected to a scratch
directory.

## A2 — device selection

`List devices` produced:

```text
device 0 (0:0) NVIDIA GeForce GTX 1080
device cpu (12 threads)
```

The CPU was selected for the test (`--cpu --threads 1`), so the GPU row did
not change the mining path.

## A3 — profile validation

A profile with `pools: ["badpool"]` was submitted. The UI showed:

```text
error: pool 'badpool' must be HOST:PORT
```

`profiles.json` was unchanged. A valid profile wrote a `0600` file under a
`0700` directory and contained no password/key field:

```json
{"schema":1,"profiles":[{"schema":1,"id":"p-mxdzoumu-a5w0",
 "name":"Walkthrough rig","algo":"scrypt","pools":["127.0.0.1:34567"],
 "user":"LTCaddr.rig","cpu":true,"gpu":false,"threads":1,...}]}
```

## A4 — lifecycle

- **Start** launched the sidecar with the expected argv and the mock pool
  received `mining.authorize` plus continuous accepted submits.
- **Stop** ended the sidecar; `pgrep` found no miner.
- **Restart** ended the old PID and started a new one.
- **Close window** exited the app and left **no orphan miner**.
- **Export log** wrote a `0600` JSONL file with 646 lines: one `job` event
  and 642 accepted `share` events.

## A5 — sidecar integrity

The app was relaunched with `HASHHARD_MINER_SHA256` set to the exact
SHA-256 of the dev sidecar. Start succeeded only through the pinned path;
the unit test covers a mismatched pin being refused. Export and lifecycle
were repeated on this pinned run.

## Not covered by this walkthrough

- Real GPU mining (device enumeration only; CPU was used).
- Installed `.deb`/AppImage and uninstall behaviour (T3).
- Signed updater / downgrade refusal (T3).
- Windows/macOS surfaces (out of scope for T2).
