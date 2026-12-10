//! `PearlGpu`: the Pearl mining backend on one CUDA device.

use super::cuda::{attempt::Attempt, Device};
use super::proof::{self_verify, to_bytes};
use super::reference::job_key;
use super::{memory::plan_memory, mining_config, self_check_bits, share_bound, CertVersion, Dims};
use crate::backend::{Backend, Candidate, Work, WorkUnit};
use primitive_types::U256;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Shares proved per attempt at most: more means the target is far too easy
/// (the pool's vardiff raises it); the rest of that attempt's hits are dropped.
pub const MAX_PROOFS_PER_ATTEMPT: usize = 4;

pub struct PearlGpu {
    at: Attempt,
    name: String,
    rate: f64,
    selfcheck_failed: u64,
}

impl PearlGpu {
    /// Opens CUDA device `ordinal` after checking its free memory fits `dims`.
    pub fn open(ordinal: usize, dims: Dims) -> Result<Self, String> {
        super::cuda::gemm::check_dims(&dims)?;
        let dev = Device::open(ordinal)?;
        plan_memory(&dims, dev.free_bytes()?)?;
        let gpu = dev.ctx.name().unwrap_or_else(|_| "CUDA device".into());
        let name = format!("cuda{ordinal} {gpu} pearl {}x{}x{}", dims.m, dims.n, dims.k);
        Ok(Self {
            at: Attempt::new(dev, dims, rand::random())?,
            name,
            rate: 0.0,
            selfcheck_failed: 0,
        })
    }

    /// Proofs dropped because they failed the self-check.
    #[must_use]
    pub fn selfcheck_failed(&self) -> u64 {
        self.selfcheck_failed
    }

    /// Times Bᵀ was (re)generated: once per job (header).
    #[must_use]
    pub fn b_loads(&self) -> u64 {
        self.at.b_loads()
    }
}

impl Backend for PearlGpu {
    fn name(&self) -> String {
        self.name.clone()
    }

    /// Attempts for about a second (at least one). A new header reloads Bᵀ;
    /// a new target on the same header only changes the bound.
    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Pearl { job } = &w.data else {
            return Err("pearl-gpu: not a Pearl work unit".into());
        };
        let d = self.at.dims();
        let cfg = mining_config(&d);
        let key = job_key(&job.header, &cfg);
        if self.at.job_key() != Some(key) {
            self.at.load_job(key)?;
        }
        let bound = share_bound(&job.target, &cfg).unwrap_or(U256::MAX);
        let bits = self_check_bits(&job.target);
        let tile = (cfg.rows_pattern.size() * cfg.cols_pattern.size()) as usize;
        let attempt_work = (d.m * d.n / tile) as f64 * tile as f64 * d.k as f64;
        let (t0, mut work, mut out) = (Instant::now(), 0f64, Vec::new());
        loop {
            let found = self.at.run(bound)?;
            work += attempt_work;
            for &t in found.hits.iter().take(MAX_PROOFS_PER_ATTEMPT) {
                let checked = self
                    .at
                    .proof(t)
                    .and_then(|p| self_verify(&job.header, &p, bits, CertVersion::V3).map(|()| p));
                match checked {
                    Ok(p) => out.push(Candidate {
                        job_id: w.job_id.clone(),
                        generation: w.generation,
                        extra: 0,
                        nonce: w.start,
                        hash: [0; 32],
                        payload: Some(Arc::from(to_bytes(&p))),
                    }),
                    Err(e) => {
                        self.selfcheck_failed += 1;
                        crate::report::log(
                            "error",
                            &format!("pearl: GPU proof failed self-check (dropped): {e}"),
                        );
                    }
                }
            }
            if stop.load(Ordering::Relaxed) || t0.elapsed() >= Duration::from_secs(1) {
                break;
            }
        }
        self.rate = work / t0.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Pool work per second (tiles checked × tile size × k).
    fn hashrate(&self) -> f64 {
        self.rate
    }
}

/// `--kat --algo pearlhash` on CUDA device `ordinal`: one attempt at
/// TEST_DIMS with a fixed seed checked against the CPU oracle.
pub fn kat(ordinal: usize) -> Result<String, String> {
    let mut at = Attempt::new(Device::open(ordinal)?, super::TEST_DIMS, 0x005e_ed0f_9ea1)?;
    super::cuda::attempt::oracle_check(&mut at, &super::reference::kat_header())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Work;
    use crate::pearl::reference::tests::test_header;
    use crate::pearl::{PearlJob, TEST_DIMS};
    use std::sync::Arc;

    /// Target of compact bits 0x207fffff (every tile wins).
    fn easy_target() -> [u8; 32] {
        let mut t = [0u8; 32];
        t[..3].copy_from_slice(&[0x7f, 0xff, 0xff]);
        t
    }

    fn unit(job: PearlJob) -> WorkUnit {
        WorkUnit {
            job_id: job.job_id.clone(),
            data: Work::Pearl { job: Arc::new(job) },
            target: [0; 32],
            start: 0,
            count: 1,
            generation: 1,
            extra: 0,
        }
    }

    fn job(id: &str, nbits: u32, target: [u8; 32]) -> PearlJob {
        let mut header = test_header();
        header.nbits = nbits;
        PearlJob {
            job_id: id.into(),
            header,
            height: 1,
            target,
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_shares_self_verify_at_an_easy_target() {
        let mut g = PearlGpu::open(0, TEST_DIMS).unwrap();
        let c = g
            .scan(
                &unit(job("j1", 0x207f_ffff, easy_target())),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(!c.is_empty() && c.iter().all(|c| c.payload.is_some()));
        assert_eq!(g.selfcheck_failed(), 0);
        assert!(g.hashrate() > 0.0);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_selfcheck_drops_corrupted_proof() {
        let mut g = PearlGpu::open(0, TEST_DIMS).unwrap();
        g.at.corrupt_proofs = true;
        let c = g
            .scan(
                &unit(job("j1", 0x207f_ffff, easy_target())),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert!(c.is_empty(), "a corrupted proof was submitted");
        assert!(g.selfcheck_failed() >= 1);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_clean_job_reloads_b() {
        let mut g = PearlGpu::open(0, TEST_DIMS).unwrap();
        let never = AtomicBool::new(false);
        g.scan(&unit(job("j1", 0x1d04_0000, [0; 32])), &never)
            .unwrap();
        assert_eq!(g.b_loads(), 1);
        // Same header, new target (vardiff re-notify): B stays.
        g.scan(&unit(job("j1", 0x1d04_0000, easy_target())), &never)
            .unwrap();
        assert_eq!(g.b_loads(), 1);
        // New header: B is regenerated.
        g.scan(&unit(job("j2", 0x1d03_0000, [0; 32])), &never)
            .unwrap();
        assert_eq!(g.b_loads(), 2);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn pearl_kat_function_passes() {
        let what = kat(0).unwrap();
        assert!(what.contains("proof"), "{what}");
    }
}
