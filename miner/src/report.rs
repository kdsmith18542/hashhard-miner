//! Console output: log lines, share results and counters. `--json` turns
//! every line into a `{"v":1,...}` object for wrappers.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Set once a `--json` reporter exists, so code without a `Reporter` (device
/// workers, the thermal guard) prints JSON too.
static JSON_MODE: AtomicBool = AtomicBool::new(false);

/// Shared by the pool client and the status ticker.
pub struct Reporter {
    json: bool,
    accepted: AtomicU64,
    rejected: AtomicU64,
}

impl Reporter {
    #[must_use]
    pub fn new(json: bool) -> Self {
        if json {
            JSON_MODE.store(true, Ordering::Relaxed);
        }
        Self {
            json,
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn rejected(&self) -> u64 {
        self.rejected.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn json(&self) -> bool {
        self.json
    }

    /// A pool verdict on one submitted share.
    pub fn share(&self, accepted: bool, detail: &str) {
        self.share_sized(accepted, detail, None);
    }

    /// [`Self::share`] with the size of a Pearl share's proof.
    pub fn share_sized(&self, accepted: bool, detail: &str, proof_bytes: Option<usize>) {
        let n = if accepted {
            &self.accepted
        } else {
            &self.rejected
        };
        n.fetch_add(1, Ordering::Relaxed);
        if self.json {
            println!("{}", share_json(accepted, detail, proof_bytes));
        } else if accepted {
            println!("share accepted ({}/{})", self.accepted(), self.rejected());
        } else {
            println!(
                "share REJECTED: {detail} ({}/{})",
                self.accepted(),
                self.rejected()
            );
        }
    }

    /// A new job (or a clean transition). `height` is the merged-lane
    /// height; `difficulty` is the Scrypt share difficulty. Both are
    /// optional because each wire dialect supplies only one.
    pub fn job(&self, job_id: &str, clean: bool, height: Option<u64>, difficulty: Option<f64>) {
        if self.json {
            println!("{}", job_json(job_id, clean, height, difficulty));
        } else if let Some(h) = height {
            println!("new job {job_id} at height {h}");
        } else if let Some(d) = difficulty {
            println!("new job {job_id} (difficulty {d})");
        } else {
            println!("new job {job_id}");
        }
    }

    /// Informational line (connection, new job, ...).
    pub fn info(&self, msg: &str) {
        if self.json {
            println!(
                "{}",
                serde_json::json!({"v": 1, "event": "info", "msg": msg})
            );
        } else {
            println!("{msg}");
        }
    }

    /// A recoverable problem (pool unreachable, device error, ...).
    pub fn error(&self, msg: &str) {
        if self.json {
            println!(
                "{}",
                serde_json::json!({"v": 1, "event": "error", "msg": msg})
            );
        } else {
            eprintln!("error: {msg}");
        }
    }
}

/// The `job` event: job id, clean flag, and the lane-specific optional
/// fields. Unknown fields are ignored by the app (schema v1).
#[must_use]
pub fn job_json(job_id: &str, clean: bool, height: Option<u64>, difficulty: Option<f64>) -> String {
    serde_json::json!({
        "v": 1, "event": "job", "job_id": job_id, "clean": clean,
        "height": height, "difficulty": difficulty
    })
    .to_string()
}

/// One detected GPU row for `--list-devices --json`.
#[must_use]
pub fn device_gpu_json(index: usize, platform: usize, device: usize, name: &str) -> String {
    serde_json::json!({
        "v": 1, "event": "device", "kind": "gpu", "index": index,
        "platform": platform, "device": device, "name": name
    })
    .to_string()
}

/// One CUDA device row for `--list-devices --json` (Pearl's devices).
#[must_use]
pub fn device_cuda_json(ordinal: usize, name: &str, sm: (u32, u32), mem_bytes: u64) -> String {
    serde_json::json!({
        "v": 1, "event": "device", "kind": "gpu", "api": "cuda", "index": ordinal,
        "name": name, "sm": format!("{}.{}", sm.0, sm.1), "mem_bytes": mem_bytes
    })
    .to_string()
}

/// The always-available CPU fallback row.
#[must_use]
pub fn device_cpu_json(threads: usize) -> String {
    serde_json::json!({
        "v": 1, "event": "device", "kind": "cpu", "name": "cpu", "threads": threads
    })
    .to_string()
}

/// One known-answer result per selected device.
#[must_use]
pub fn kat_json(device: &str, passed: bool, detail: &str) -> String {
    serde_json::json!({
        "v": 1, "event": "kat", "device": device, "passed": passed, "detail": detail
    })
    .to_string()
}

/// One benchmark result per selected device.
#[must_use]
pub fn bench_json(device: &str, hashrate: f64) -> String {
    serde_json::json!({
        "v": 1, "event": "bench", "device": device, "hashrate": hashrate
    })
    .to_string()
}

/// One log line: `{"v":1,"event":level,"msg":msg}` in JSON mode, else
/// `level: msg` (plain `msg` for `info`).
#[must_use]
pub fn log_line(json: bool, level: &str, msg: &str) -> String {
    if json {
        serde_json::json!({"v": 1, "event": level, "msg": msg}).to_string()
    } else if level == "info" {
        msg.to_string()
    } else {
        format!("{level}: {msg}")
    }
}

/// Log from code that has no `Reporter`: JSON lines go to stdout with every
/// other `--json` line; plain text goes to stderr.
pub fn log(level: &str, msg: &str) {
    let json = JSON_MODE.load(Ordering::Relaxed);
    let line = log_line(json, level, msg);
    if json {
        println!("{line}");
    } else {
        eprintln!("{line}");
    }
}

fn rate_text(hps: f64) -> String {
    match hps {
        r if r >= 1e9 => format!("{:.2} GH/s", r / 1e9),
        r if r >= 1e6 => format!("{:.2} MH/s", r / 1e6),
        r if r >= 1e3 => format!("{:.1} kH/s", r / 1e3),
        r => format!("{r:.1} H/s"),
    }
}

/// `[device] 485.2 kH/s  A:12 R:0  71°C`
#[must_use]
pub fn status_line(
    device: &str,
    hps: f64,
    accepted: u64,
    rejected: u64,
    temp_c: Option<i32>,
) -> String {
    let mut s = format!("[{device}] {}  A:{accepted} R:{rejected}", rate_text(hps));
    if let Some(t) = temp_c {
        s.push_str(&format!("  {t}°C"));
    }
    s
}

/// A `share` event; `proof_bytes` only for Pearl shares.
#[must_use]
pub fn share_json(accepted: bool, detail: &str, proof_bytes: Option<usize>) -> String {
    let mut v =
        serde_json::json!({"v": 1, "event": "share", "accepted": accepted, "detail": detail});
    if let Some(n) = proof_bytes {
        v["proof_bytes"] = n.into();
    }
    v.to_string()
}

/// The status as a `--json` line.
#[must_use]
pub fn status_json(
    device: &str,
    hps: f64,
    accepted: u64,
    rejected: u64,
    temp_c: Option<i32>,
) -> String {
    serde_json::json!({"v": 1, "event": "status", "device": device, "hashrate": hps,
        "accepted": accepted, "rejected": rejected, "temp_c": temp_c})
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_cuda_json_row() {
        let v: serde_json::Value = serde_json::from_str(&device_cuda_json(
            0,
            "NVIDIA GeForce GTX 1080",
            (6, 1),
            8 << 30,
        ))
        .unwrap();
        assert_eq!(v["event"], "device");
        assert_eq!(v["kind"], "gpu");
        assert_eq!(v["api"], "cuda");
        assert_eq!(v["index"], 0);
        assert_eq!(v["sm"], "6.1");
        assert_eq!(v["mem_bytes"], 8u64 << 30);
    }

    #[test]
    fn share_json_carries_proof_bytes_only_for_pearl() {
        let v: serde_json::Value =
            serde_json::from_str(&share_json(true, "", Some(1_600_081))).unwrap();
        assert_eq!(v["event"], "share");
        assert_eq!(v["accepted"], true);
        assert_eq!(v["proof_bytes"], 1_600_081);
        let v: serde_json::Value = serde_json::from_str(&share_json(false, "low", None)).unwrap();
        assert!(v.get("proof_bytes").is_none());
        assert_eq!(v["detail"], "low");
    }

    #[test]
    fn status_line_format() {
        assert_eq!(
            status_line("gpu0 GTX 1080", 485_200.0, 12, 0, Some(71)),
            "[gpu0 GTX 1080] 485.2 kH/s  A:12 R:0  71°C"
        );
        assert_eq!(
            status_line("cpu x8", 950.0, 0, 1, None),
            "[cpu x8] 950.0 H/s  A:0 R:1"
        );
        assert_eq!(
            status_line("big", 2.5e9, 1, 0, None),
            "[big] 2.50 GH/s  A:1 R:0"
        );
    }

    #[test]
    fn log_lines_follow_the_json_switch() {
        let v: serde_json::Value = serde_json::from_str(&log_line(true, "warning", "hot")).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"v": 1, "event": "warning", "msg": "hot"})
        );
        assert_eq!(log_line(false, "warning", "hot"), "warning: hot");
        assert_eq!(log_line(false, "info", "resuming"), "resuming");
    }

    #[test]
    fn job_events_carry_the_transition_and_lane_field() {
        let s: serde_json::Value =
            serde_json::from_str(&job_json("j7", true, Some(831), None)).unwrap();
        assert_eq!(
            s,
            serde_json::json!({"v": 1, "event": "job", "job_id": "j7", "clean": true,
                "height": 831, "difficulty": null})
        );
        let d: serde_json::Value =
            serde_json::from_str(&job_json("j8", false, None, Some(4096.0))).unwrap();
        assert_eq!(d["job_id"], "j8");
        assert_eq!(d["clean"], false);
        assert_eq!(d["height"], serde_json::Value::Null);
        assert_eq!(d["difficulty"], 4096.0);
    }

    #[test]
    fn device_kat_and_bench_events_are_versioned_json() {
        let gpu: serde_json::Value =
            serde_json::from_str(&device_gpu_json(0, 1, 2, "GTX 1080")).unwrap();
        assert_eq!(gpu["v"], 1);
        assert_eq!(gpu["event"], "device");
        assert_eq!(gpu["kind"], "gpu");
        assert_eq!(
            (gpu["platform"].as_u64(), gpu["device"].as_u64()),
            (Some(1), Some(2))
        );
        let cpu: serde_json::Value = serde_json::from_str(&device_cpu_json(8)).unwrap();
        assert_eq!(
            (cpu["kind"].as_str(), cpu["threads"].as_u64()),
            (Some("cpu"), Some(8))
        );
        let kat: serde_json::Value =
            serde_json::from_str(&kat_json("cpu x2", true, "known-answer test passed")).unwrap();
        assert_eq!(kat["event"], "kat");
        assert_eq!(kat["passed"], true);
        let bench: serde_json::Value = serde_json::from_str(&bench_json("cpu x2", 1234.5)).unwrap();
        assert_eq!(bench["event"], "bench");
        assert_eq!(bench["hashrate"], 1234.5);
    }

    #[test]
    fn json_status_has_version() {
        let j = status_json("gpu0", 485_200.0, 12, 0, Some(71));
        let v: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert_eq!(v["v"], 1);
        assert_eq!(v["event"], "status");
        assert_eq!(v["device"], "gpu0");
        assert_eq!(v["hashrate"], 485_200.0);
        assert_eq!(v["temp_c"], 71);
    }
}
