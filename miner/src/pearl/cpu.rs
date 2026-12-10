//! Pearl on the CPU via the oracle: tests and `--kat` only (Pearl mines on
//! NVIDIA GPUs; the CPU is far too slow for real dimensions).

use super::proof::{oracle_proof, self_verify, to_bytes};
use super::reference::{commit, commit_b, job_key, random_matrices, search};
use super::{mining_config, self_check_bits, share_bound, CertVersion, Dims};
use crate::backend::{Backend, Candidate, Work, WorkUnit};
use primitive_types::U256;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct PearlCpu {
    dims: Dims,
    pool: rayon::ThreadPool,
    threads: usize,
    rate: f64,
}

impl PearlCpu {
    /// `threads` is capped at 4 (the CPU path is a test tool; heat).
    #[must_use]
    pub fn new(dims: Dims, threads: usize) -> Self {
        let threads = threads.clamp(1, 4);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("pearl-cpu-{i}"))
            .build()
            .expect("pearl cpu threads");
        Self {
            dims,
            pool,
            threads,
            rate: 0.0,
        }
    }
}

impl Backend for PearlCpu {
    fn name(&self) -> String {
        format!(
            "pearl-cpu x{} {}x{}x{}",
            self.threads, self.dims.m, self.dims.n, self.dims.k
        )
    }

    /// Attempts for about a second (at least one), each a fresh A and B.
    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Pearl { job } = &w.data else {
            return Err("pearl-cpu: not a Pearl work unit".into());
        };
        let d = self.dims;
        let cfg = mining_config(&d);
        let bound = share_bound(&job.target, &cfg).unwrap_or(U256::MAX);
        let key = job_key(&job.header, &cfg);
        let bits = self_check_bits(&job.target);
        let tile_work = (cfg.rows_pattern.size() * cfg.cols_pattern.size()) as f64 * d.k as f64;
        let (t0, mut work, mut hits) = (Instant::now(), 0f64, Vec::new());
        let mut rng = rand::rng();
        loop {
            let m = random_matrices(&mut rng, &d);
            let found = self.pool.install(|| {
                let c = commit(&key, &m, commit_b(&key, &m.bt), CertVersion::V3);
                search(&m, &c, bound)
            });
            // `search` stops at the first hit; count the tiles it checked.
            let tiles = found.as_ref().map_or(
                d.m * d.n / (cfg.rows_pattern.size() * cfg.cols_pattern.size()) as usize,
                |h| h.tile + 1,
            );
            work += tiles as f64 * tile_work;
            if let Some(hit) = found {
                let p = oracle_proof(&m, &key, &hit)?;
                match self_verify(&job.header, &p, bits, CertVersion::V3) {
                    Ok(()) => hits.push(Candidate {
                        job_id: w.job_id.clone(),
                        generation: w.generation,
                        extra: 0,
                        nonce: w.start,
                        hash: [0; 32],
                        payload: Some(Arc::from(to_bytes(&p))),
                    }),
                    Err(e) => crate::report::log(
                        "error",
                        &format!("pearl: proof failed self-check (dropped): {e}"),
                    ),
                }
            }
            if stop.load(Ordering::Relaxed) || t0.elapsed() >= Duration::from_secs(1) {
                break;
            }
        }
        self.rate = work / t0.elapsed().as_secs_f64();
        Ok(hits)
    }

    /// Pool work per second (tiles checked × tile size × k).
    fn hashrate(&self) -> f64 {
        self.rate
    }
}
