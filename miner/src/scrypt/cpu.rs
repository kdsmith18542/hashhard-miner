//! Threaded CPU Scrypt backend.

use crate::backend::{Backend, Candidate, Work, WorkUnit};
use crate::scrypt::{meets, pow_hash_with_nonce};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Scrypt on `threads` CPU threads (interleaved nonce lanes).
pub struct ScryptCpu {
    threads: usize,
    rate: f64,
}

impl ScryptCpu {
    #[must_use]
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
            rate: 0.0,
        }
    }
}

impl Backend for ScryptCpu {
    fn name(&self) -> String {
        format!("cpu x{}", self.threads)
    }

    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Scrypt { header } = &w.data else {
            return Err("scrypt backend got non-scrypt work".into());
        };
        // Scrypt nonces are 32-bit: clamp the range to the u32 space.
        let end = w.start.saturating_add(w.count).min(1 << 32);
        let step = self.threads as u64;
        let hits = Mutex::new(Vec::new());
        let done = AtomicU64::new(0);
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for lane in 0..step {
                let (hits, done) = (&hits, &done);
                s.spawn(move || {
                    let mut n = w.start + lane;
                    let mut since = 0u32;
                    while n < end {
                        // Checked before the first hash and every 256 after.
                        if since.is_multiple_of(256) {
                            done.fetch_add(u64::from(since), Ordering::Relaxed);
                            since = 0;
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                        }
                        let hash = pow_hash_with_nonce(header, n as u32);
                        if meets(&hash, &w.target) {
                            hits.lock().expect("hits lock").push(Candidate {
                                job_id: w.job_id.clone(),
                                generation: w.generation,
                                extra: w.extra,
                                nonce: n,
                                hash,
                                payload: None,
                            });
                        }
                        since += 1;
                        n += step;
                    }
                    done.fetch_add(u64::from(since), Ordering::Relaxed);
                });
            }
        });
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 {
            self.rate = done.load(Ordering::Relaxed) as f64 / secs;
        }
        let mut hits = hits.into_inner().expect("hits lock");
        hits.sort_by_key(|c| c.nonce);
        Ok(hits)
    }

    fn hashrate(&self) -> f64 {
        self.rate
    }

    fn chunk(&self) -> u64 {
        // ~1 s at the measured rate; 1024 per thread until measured.
        if self.rate > 0.0 {
            (self.rate as u64).max(256 * self.threads as u64)
        } else {
            1024 * self.threads as u64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Work, WorkUnit};
    use crate::scrypt::{pow_hash, tests::genesis};
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    const GENESIS_NONCE: u64 = 2_084_524_493;

    fn unit(start: u64, count: u64) -> WorkUnit {
        let h = genesis();
        WorkUnit {
            job_id: "j".into(),
            data: Work::Scrypt { header: h },
            target: pow_hash(&h),
            start,
            count,
            generation: 1,
            extra: 7,
        }
    }

    #[test]
    fn scrypt_cpu_finds_genesis_nonce() {
        let mut b = ScryptCpu::new(2);
        let hits = b
            .scan(&unit(GENESIS_NONCE - 500, 1000), &AtomicBool::new(false))
            .unwrap();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].nonce, GENESIS_NONCE);
        assert_eq!(hits[0].extra, 7);
        assert_eq!(hits[0].generation, 1);
        assert!(b.hashrate() > 0.0);
    }

    #[test]
    fn scrypt_cpu_honours_stop() {
        let mut b = ScryptCpu::new(2);
        let t = Instant::now();
        let hits = b.scan(&unit(0, 1 << 32), &AtomicBool::new(true)).unwrap();
        assert!(hits.is_empty());
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn scrypt_cpu_chunk_is_about_a_second_of_work() {
        let mut b = ScryptCpu::new(2);
        assert!(b.chunk() <= 1 << 14, "cold chunk too big: {}", b.chunk());
        b.scan(&unit(0, 4096), &AtomicBool::new(false)).unwrap();
        let c = b.chunk() as f64;
        let r = b.hashrate();
        assert!(
            c >= r * 0.5 && c <= r * 2.0 + 512.0,
            "chunk {c} vs rate {r}"
        );
    }

    #[test]
    fn scrypt_cpu_refuses_lucky_work() {
        let mut b = ScryptCpu::new(1);
        let mut u = unit(0, 10);
        u.data = Work::Lucky {
            preimage: vec![],
            height: 0,
        };
        assert!(b.scan(&u, &AtomicBool::new(false)).is_err());
    }
}
