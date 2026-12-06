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
        let n = if accepted {
            &self.accepted
        } else {
            &self.rejected
        };
        n.fetch_add(1, Ordering::Relaxed);
        if self.json {
            println!(
                "{}",
                serde_json::json!({"v": 1, "event": "share", "accepted": accepted, "detail": detail})
            );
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
