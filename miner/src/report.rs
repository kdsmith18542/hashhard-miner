//! Console output: log lines, share results and counters. `--json` turns
//! every line into a `{"v":1,...}` object for wrappers.

use std::sync::atomic::{AtomicU64, Ordering};

/// Shared by the pool client and the status ticker.
pub struct Reporter {
    json: bool,
    accepted: AtomicU64,
    rejected: AtomicU64,
}

impl Reporter {
    #[must_use]
    pub fn new(json: bool) -> Self {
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
