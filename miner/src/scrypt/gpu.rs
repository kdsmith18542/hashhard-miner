//! OpenCL Scrypt backend: GPU candidates, every one rechecked on the CPU.

use crate::backend::{Backend, Candidate, Work, WorkUnit};
use crate::hex::hex;
use crate::scrypt::opencl::ScryptGpu;
pub use crate::scrypt::opencl::{list_devices, Tune};
use crate::scrypt::{meets, pow_hash_with_nonce, target_hi};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// One GPU running the Scrypt kernel.
pub struct ScryptGpuBackend {
    gpu: ScryptGpu,
    index: usize,
    rate: f64,
}

impl ScryptGpuBackend {
    /// Open GPU `device` with `threads` work-items per launch.
    pub fn open(device: usize, threads: usize, tune: Tune) -> Result<Self, String> {
        Ok(Self {
            gpu: ScryptGpu::open(device, threads, tune)?,
            index: device,
            rate: 0.0,
        })
    }

    /// Known-answer check: every GPU digest of a launch equals the CPU reference.
    pub fn kat(&self) -> Result<(), String> {
        let mut header = [0u8; 80];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let base = 0x1234_5600u32;
        let digests = self.gpu.digests(&header, base)?;
        let bad: Vec<usize> = digests
            .iter()
            .enumerate()
            .filter(|(i, d)| **d != pow_hash_with_nonce(&header, base.wrapping_add(*i as u32)))
            .map(|(i, _)| i)
            .collect();
        match bad.first() {
            None => Ok(()),
            Some(&i) => Err(format!(
                "{} of {} GPU digests differ from the CPU (first at nonce {:#x}: gpu {})",
                bad.len(),
                digests.len(),
                base.wrapping_add(i as u32),
                hex(&digests[i])
            )),
        }
    }

    /// Sweep lookup gap × threads; every configuration is spot-checked
    /// against the CPU before it is timed. Returns the fastest `(threads, tune)`.
    pub fn autotune(device: usize) -> Result<(usize, Tune), String> {
        let mut best: Option<(f64, usize, Tune)> = None;
        for gap in [1usize, 2, 4, 8] {
            for k in [1usize, 2, 3, 4, 5, 6, 8] {
                let threads = 1280 * k;
                let tune = Tune {
                    work_group: 64,
                    lookup_gap: gap,
                };
                let Ok(b) = Self::open(device, threads, tune) else {
                    continue;
                };
                b.kat()
                    .map_err(|e| format!("gap {gap} threads {threads}: {e}"))?;
                let rate = b.measure(Duration::from_secs(4))?;
                println!(
                    "autotune: gap {gap} threads {threads}: {:.1} kH/s",
                    rate / 1000.0
                );
                if best.is_none_or(|(r, _, _)| rate > r) {
                    best = Some((rate, threads, tune));
                }
            }
        }
        best.map(|(_, t, tune)| (t, tune))
            .ok_or_else(|| "no configuration ran".into())
    }

    /// Hash rate (H/s) over `d` of back-to-back launches.
    pub fn measure(&self, d: Duration) -> Result<f64, String> {
        let header = [7u8; 80];
        self.gpu.search(&header, 0, 0)?; // warm-up
        let t0 = Instant::now();
        let (mut nonce, mut launches) = (0u32, 0u64);
        while t0.elapsed() < d {
            self.gpu.search(&header, nonce, 0)?;
            nonce = nonce.wrapping_add(self.gpu.threads() as u32);
            launches += 1;
        }
        Ok(launches as f64 * self.gpu.threads() as f64 / t0.elapsed().as_secs_f64())
    }
}

impl Backend for ScryptGpuBackend {
    fn name(&self) -> String {
        format!("gpu{} {}", self.index, self.gpu.device_name)
    }

    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Scrypt { header } = &w.data else {
            return Err("scrypt backend got non-scrypt work".into());
        };
        let end = w.start.saturating_add(w.count).min(1 << 32);
        let step = self.gpu.threads() as u64;
        let bound = target_hi(&w.target);
        let mut hits = Vec::new();
        let (t0, mut done) = (Instant::now(), 0u64);
        let mut base = w.start;
        while base < end && !stop.load(Ordering::Relaxed) {
            for n in self.gpu.search(header, base as u32, bound)? {
                let n = u64::from(n);
                // A launch covers whole batches: drop nonces outside this unit.
                if n < w.start || n >= end {
                    continue;
                }
                let hash = pow_hash_with_nonce(header, n as u32);
                if meets(&hash, &w.target) {
                    hits.push(Candidate {
                        job_id: w.job_id.clone(),
                        generation: w.generation,
                        extra: w.extra,
                        nonce: n,
                        hash,
                        payload: None,
                    });
                }
            }
            done += step;
            base += step;
        }
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 && done > 0 {
            self.rate = done as f64 / secs;
        }
        hits.sort_by_key(|c| c.nonce);
        Ok(hits)
    }

    fn hashrate(&self) -> f64 {
        self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Work, WorkUnit};
    use crate::scrypt::{meets, pow_hash_with_nonce};
    use std::sync::atomic::AtomicBool;

    fn header(seed: u8) -> [u8; 80] {
        let mut h = [0u8; 80];
        for (i, b) in h.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(seed);
        }
        h
    }

    #[test]
    #[ignore = "needs an OpenCL GPU"]
    fn scrypt_gpu_matches_cpu() {
        let b = ScryptGpuBackend::open(0, 1024, Tune::default()).expect("GPU 0");
        b.kat().expect("GPU digests equal the CPU reference");
    }

    #[test]
    #[ignore = "needs an OpenCL GPU"]
    fn scrypt_gpu_scan_confirms_on_cpu() {
        let mut b = ScryptGpuBackend::open(0, 1024, Tune::default()).expect("GPU 0");
        let h = header(0x5a);
        let mut target = [0u8; 32];
        target[..4].copy_from_slice(&0x03ff_ffffu32.to_be_bytes()); // ~16 per 1024
        let w = WorkUnit {
            job_id: "j".into(),
            data: Work::Scrypt { header: h },
            target,
            start: 4096,
            count: 2048,
            generation: 3,
            extra: 9,
        };
        let hits = b.scan(&w, &AtomicBool::new(false)).unwrap();
        let want: Vec<u64> = (4096..6144u64)
            .filter(|n| meets(&pow_hash_with_nonce(&h, *n as u32), &target))
            .collect();
        assert!(!want.is_empty());
        assert_eq!(hits.iter().map(|c| c.nonce).collect::<Vec<_>>(), want);
        assert!(hits.iter().all(|c| c.extra == 9 && c.generation == 3));
        assert!(b.hashrate() > 0.0);
    }

    #[test]
    #[ignore = "needs an OpenCL GPU"]
    fn scrypt_gpu_lists_devices() {
        assert!(!list_devices().is_empty());
    }
}
