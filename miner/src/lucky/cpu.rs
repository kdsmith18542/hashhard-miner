//! CPU LuckyHash backend over `lm_miner::search_with_policy`.

use crate::backend::{Backend, Candidate, Work, WorkUnit};
use crate::lucky::reference;
use crate::scrypt::meets;
use lm_miner::thermal::MiningPolicy;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// LuckyHash on `threads` CPU threads.
pub struct LuckyCpu {
    threads: usize,
    rate: f64,
}

impl LuckyCpu {
    #[must_use]
    pub fn new(threads: usize) -> Self {
        Self {
            threads: threads.max(1),
            rate: 0.0,
        }
    }
}

/// Every hit in `[start, end)`: `search` returns whichever thread's hit lands
/// first, so both sides of each hit are searched again.
pub(crate) fn all_hits(
    mut find: impl FnMut(u64, u64) -> Result<Option<u64>, String>,
    start: u64,
    end: u64,
    stop: &AtomicBool,
) -> Result<Vec<u64>, String> {
    let (mut todo, mut hits) = (vec![(start, end)], Vec::new());
    while let Some((a, b)) = todo.pop() {
        if a >= b || stop.load(Ordering::Relaxed) {
            continue;
        }
        if let Some(n) = find(a, b - a)? {
            hits.push(n);
            todo.push((a, n));
            todo.push((n + 1, b));
        }
    }
    hits.sort_unstable();
    Ok(hits)
}

impl Backend for LuckyCpu {
    fn name(&self) -> String {
        format!("cpu x{}", self.threads)
    }

    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        let Work::Lucky { preimage, height } = &w.data else {
            return Err("luckyhash backend got non-luckyhash work".into());
        };
        let end = w.start.saturating_add(w.count);
        let policy = MiningPolicy::unguarded();
        let t0 = Instant::now();
        let nonces = all_hits(
            |a, n| {
                Ok(lm_miner::search_with_policy(
                    preimage,
                    *height,
                    &w.target,
                    a,
                    n,
                    self.threads,
                    &policy,
                )
                .map(|s| s.nonce))
            },
            w.start,
            end,
            stop,
        )?;
        let secs = t0.elapsed().as_secs_f64();
        if secs > 0.0 {
            self.rate = (end - w.start) as f64 / secs;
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
                })
            })
            .collect())
    }

    fn hashrate(&self) -> f64 {
        self.rate
    }

    fn chunk(&self) -> u64 {
        if self.rate > 0.0 {
            (self.rate as u64).max(4 * self.threads as u64)
        } else {
            16 * self.threads as u64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Work, WorkUnit};
    use crate::lucky::preimage;
    use crate::lucky::tests::{kat1_target, KAT1_FIELDS, KAT1_HEIGHT, KAT1_NONCE};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn lucky_cpu_finds_kat1_nonce() {
        let mut b = LuckyCpu::new(2);
        let w = WorkUnit {
            job_id: "m".into(),
            data: Work::Lucky {
                preimage: preimage(KAT1_FIELDS).unwrap(),
                height: KAT1_HEIGHT,
            },
            target: kat1_target(),
            start: KAT1_NONCE - 20,
            count: 40,
            generation: 4,
            extra: 0,
        };
        let hits = b.scan(&w, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            hits.iter().map(|c| c.nonce).collect::<Vec<_>>(),
            vec![KAT1_NONCE]
        );
        assert_eq!(hits[0].generation, 4);
        assert!(b.hashrate() > 0.0);
        assert!(b.chunk() >= 1);
    }

    #[test]
    fn all_hits_finds_every_hit_whatever_order_search_reports() {
        // A fake search over hits {3, 7, 9} that reports the LAST one first.
        let hits = [3u64, 7, 9];
        let find = |a: u64, n: u64| Ok(hits.iter().rev().copied().find(|h| *h >= a && *h < a + n));
        assert_eq!(
            all_hits(find, 0, 20, &AtomicBool::new(false)).unwrap(),
            vec![3, 7, 9]
        );
        assert!(all_hits(find, 0, 20, &AtomicBool::new(true))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn lucky_cpu_refuses_scrypt_work() {
        let mut b = LuckyCpu::new(1);
        let w = WorkUnit {
            job_id: "m".into(),
            data: Work::Scrypt { header: [0; 80] },
            target: [0xff; 32],
            start: 0,
            count: 1,
            generation: 1,
            extra: 0,
        };
        assert!(b.scan(&w, &AtomicBool::new(false)).is_err());
    }
}
