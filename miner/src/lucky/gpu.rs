//! OpenCL LuckyHash backend over `lm_miner::gpu::GpuSearcher`.

use crate::backend::{Backend, Candidate, Work, WorkUnit};
use crate::lucky::cpu::all_hits_counted;
use crate::lucky::reference;
use crate::scrypt::meets;
use lm_miner::gpu::GpuSearcher;
use lm_miner::thermal::MiningPolicy;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// `(platform, device, name)` of every OpenCL GPU.
#[must_use]
pub fn list_devices() -> Vec<(usize, usize, String)> {
    lm_miner::opencl::GpuDevice::list_devices()
}

/// One GPU running the LuckyHash Argon2 kernels.
pub struct LuckyGpu {
    gpu: GpuSearcher,
    label: String,
    rate: f64,
    /// Nonces in the last measured scan; caps how fast `chunk` may grow.
    measured: u64,
}

// The searcher's OpenCL handles are only used from the owning worker thread.
unsafe impl Send for LuckyGpu {}

impl LuckyGpu {
    /// Open `platform:device` with `batch` Argon2 instances per launch.
    pub fn open(platform: usize, device: usize, batch: usize) -> Result<Self, String> {
        let gpu = GpuSearcher::open(platform, device, batch)?;
        let label = format!("gpu{platform}:{device} {}", gpu.name());
        Ok(Self {
            gpu,
            label,
            rate: 0.0,
            measured: 0,
        })
    }
}

impl Backend for LuckyGpu {
    fn name(&self) -> String {
        self.label.clone()
    }

    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Lucky { preimage, height } = &w.data else {
            return Err("luckyhash backend got non-luckyhash work".into());
        };
        let end = w.start.saturating_add(w.count);
        let policy = MiningPolicy::unguarded();
        let t0 = Instant::now();
        let gpu = &self.gpu;
        let (nonces, covered) = all_hits_counted(
            |a, n| {
                Ok(gpu
                    .search(preimage, *height, &w.target, a, n, &policy)?
                    .map(|s| s.nonce))
            },
            w.start,
            end,
            stop,
        )?;
        // Only nonces certainly searched count: a scan cut short by a new
        // job (stop) must not inflate the rate, which sizes the next chunk.
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 && covered > 0 {
            self.rate = covered as f64 / secs;
            self.measured = covered;
        }
        Ok(nonces
            .into_iter()
            .filter_map(|n| {
                let hash = reference(preimage, *height, n);
                meets(&hash, &w.target).then(|| Candidate {
                    job_id: w.job_id.clone(),
                    generation: w.generation,
                    extra: w.extra,
                    nonce: n,
                    hash,
                    payload: None,
                })
            })
            .collect())
    }

    fn hashrate(&self) -> f64 {
        self.rate
    }

    fn chunk(&self) -> u64 {
        let batch = self.gpu.batch() as u64;
        if self.rate > 0.0 {
            // About one second of work, growing at most 4x per measured scan.
            let want = (self.rate as u64).min(self.measured.saturating_mul(4).max(4 * batch));
            (want / batch).max(1) * batch
        } else {
            4 * batch
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Work, WorkUnit};
    use crate::lucky::tests::{kat1_target, KAT1_FIELDS, KAT1_HEIGHT, KAT1_NONCE};
    use crate::lucky::{preimage, reference};
    use std::sync::atomic::AtomicBool;

    #[test]
    #[ignore = "needs an OpenCL GPU"]
    fn lucky_gpu_matches_reference() {
        let mut b = LuckyGpu::open(0, 0, 512).expect("GPU 0:0");
        let p = preimage(KAT1_FIELDS).unwrap();
        let w = WorkUnit {
            job_id: "m".into(),
            data: Work::Lucky {
                preimage: p.clone(),
                height: KAT1_HEIGHT,
            },
            target: kat1_target(),
            start: KAT1_NONCE - 600,
            count: 1200,
            generation: 2,
            extra: 0,
        };
        let hits = b.scan(&w, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            hits.iter().map(|c| c.nonce).collect::<Vec<_>>(),
            vec![KAT1_NONCE]
        );
        assert_eq!(hits[0].hash, reference(&p, KAT1_HEIGHT, KAT1_NONCE));
        assert!(b.hashrate() > 0.0);
    }

    #[test]
    #[ignore = "needs an OpenCL GPU"]
    fn lucky_gpu_lists_devices() {
        assert!(!list_devices().is_empty());
    }
}
