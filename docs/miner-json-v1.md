# `hashhard-miner --json` contract, v1

The desktop app (and any wrapper) consumes the miner through **one JSON
object per line on stdout**. Human-readable output stays available without
`--json`; diagnostics and usage errors go to stderr. The app never scrapes
console text and never reads stderr to drive a session.

This document is the frozen v1 contract. Unknown fields and unknown event
names must be ignored, so the miner may add fields without a version bump.
A breaking change (removing/renaming a field, changing its type, or
changing an event's meaning) requires `"v": 2`.

## Stream rules

- Every stdout line is one complete JSON object, prefixed `"v": 1` and
  carrying an `"event"` string.
- Lines are newline-delimited. A reader must tolerate a line split across
  reads and several lines in one read. It must also tolerate thousands of
  `share` lines in a burst without blocking the UI thread.
- Unknown events and unknown fields are ignored. A malformed line is a
  consumer error; the miner does not emit one intentionally.
- `stderr` carries only human diagnostics/usage errors. It is never part of
  the event stream.
- A sidecar exit is a hard failure: show the exit code and the last
  `error` event. Exit `0` means the command completed; `2` is a usage or
  device/command failure. Do not assume a retry is safe.
- `--help`, `--version` and `--list-devices` remain informational; with
  `--json`, `--list-devices` emits `device` events, while `--help` and
  `--version` still print their plain text.

## Commands

| Command | `--json` events |
|---|---|
| `--algo ... --pool ...` (mine) | `info`, `error`, `job`, `share`, `status`, `warning` |
| `--bench` | `bench` per selected device (then exit 0) |
| `--kat` | `kat` per selected device; any failed KAT exits 2 |
| `--list-devices` | `device` per GPU plus one CPU fallback row |
| `--autotune` | `autotune` on success |
| `--help` / `--version` | plain text (no stream contract) |

## Events

### `job`

Emitted on every `mining.notify`, including vardiff re-sends. `clean` is
true when the pool said clean or the job retires old work (merged V1 treats
every new id as clean).

```json
{"v":1,"event":"job","job_id":"a1b2c3","clean":true,"height":831,"difficulty":null}
{"v":1,"event":"job","job_id":"d4e5f6","clean":false,"height":null,"difficulty":4096.0}
```

| Field | Type | Notes |
|---|---|---|
| `job_id` | string | Opaque; show it, do not parse it |
| `clean` | boolean | Old work is retired |
| `height` | number or null | LuckyHash/merged lane and Pearl |
| `difficulty` | number or null | Scrypt share difficulty; Pearl share work (2^256 / target) |

### `share`

One submitted share's verdict.

```json
{"v":1,"event":"share","accepted":true,"detail":""}
{"v":1,"event":"share","accepted":false,"detail":"low difficulty share"}
```

Pearl (`--algo pearlhash`) shares add `proof_bytes`, the size of the
submitted PlainProof before compression (absent for other algorithms):

```json
{"v":1,"event":"share","accepted":true,"detail":"","proof_bytes":1600081}
```

### `status`

Periodic per-device counters (about every 30 s).
For Pearl, `hashrate` is pool work per second (tiles checked × tile size × k,
the unit OneZeroMiner reports as TH/s).

```json
{"v":1,"event":"status","device":"gpu0 GTX 1080","hashrate":485200.0,"accepted":12,"rejected":0,"temp_c":71}
```

`temp_c` may be null when no sensor is available.

### `device`

`--list-devices --json` emits one per detected GPU, then one CPU fallback.
The CPU row is always present so a UI can offer the fallback without parsing
prose.

```json
{"v":1,"event":"device","kind":"gpu","index":0,"platform":0,"device":0,"name":"NVIDIA GeForce GTX 1080"}
{"v":1,"event":"device","kind":"cpu","name":"cpu","threads":8}
```

The CUDA build also lists each CUDA device (Pearl's devices; `index` is
the CUDA ordinal used with `--device` for `--algo pearlhash`). These rows
carry `"api":"cuda"` and no `platform`/`device`:

```json
{"v":1,"event":"device","kind":"gpu","api":"cuda","index":0,"name":"NVIDIA GeForce GTX 1080","sm":"6.1","mem_bytes":8492023808}
```

### `kat`

One per selected device. A false `passed` is also reflected by exit code 2
after all devices have run.

```json
{"v":1,"event":"kat","device":"cpu x2","passed":true,"detail":"known-answer test passed"}
```

### `bench`

One per selected device; `hashrate` is hashes per second over the measured
window.

```json
{"v":1,"event":"bench","device":"cpu x2","hashrate":1234.5}
```

### `autotune`

```json
{"v":1,"event":"autotune","gpu_threads":7680,"lookup_gap":8}
```

### `info`, `warning`, `error`

```json
{"v":1,"event":"info","msg":"connected to hashhard.cc:3345"}
{"v":1,"event":"warning","msg":"Ctrl-C handler: ..."}
{"v":1,"event":"error","msg":"hashhard.cc:3345: connect: refused"}
```

`error` events are recoverable (the miner reconnects/backs off); a process
exit is the hard failure.

## Consumer expectations

The app must be able to drive a session with only stdout:

1. Read `device` rows, then start `mine`.
2. Track `job` for the current job/height, `share` for accepted/rejected
   counts, `status` for hashrate/temperature, and `error` for the visible
   incident line.
3. Ignore any future event it does not know.
4. Show a non-zero exit code and stop the session; never treat an exit as a
   successful stop unless it is `0`.

## Version history

- **v1** — 2026-12-08, miner 0.1.2: `job`, `device`, `kat`, `bench` and
  `autotune` added. `status`, `share`, `info`, `error` unchanged.
