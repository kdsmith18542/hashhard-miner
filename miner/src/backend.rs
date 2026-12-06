//! Mining backends (one per device) and the work they scan.

use std::sync::atomic::AtomicBool;

/// What to hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Work {
    /// An 80-byte Scrypt header; its nonce field (76..80) is ignored.
    Scrypt { header: [u8; 80] },
    /// A LuckyHash preimage (fields108 || CompactSize || solution) at a height.
    Lucky { preimage: Vec<u8>, height: u64 },
}

/// One slice of a job for one backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkUnit {
    pub job_id: String,
    pub data: Work,
    /// Share target, big-endian.
    pub target: [u8; 32],
    pub start: u64,
    pub count: u64,
    pub generation: u64,
    /// Extranonce2 for Scrypt (the submit needs it); 0 for LuckyHash.
    pub extra: u64,
}

/// A CPU-confirmed share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub job_id: String,
    pub generation: u64,
    pub extra: u64,
    pub nonce: u64,
    pub hash: [u8; 32],
}

/// A device that scans nonce ranges.
pub trait Backend: Send {
    fn name(&self) -> String;
    /// Scan `[start, start + count)` and return CPU-confirmed hits. Returns
    /// within about a second of `stop` being set.
    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String>;
    /// Hashes per second over the last scan.
    fn hashrate(&self) -> f64;
}
