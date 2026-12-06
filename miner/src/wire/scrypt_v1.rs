//! Scrypt Stratum V1 client, as the HashHard Scrypt pool serves it:
//! subscribe → `[subs, en1, en2_size]`; authorize `[user, pass]`;
//! `set_difficulty [d]`; notify `[job, prevhash, coinb1, coinb2, branch,
//! version, nbits, ntime, clean]`; submit `[user, job, en2, ntime, nonce]`.

use super::conn::{error_text, Conn};
use super::SessionCtx;
use crate::backend::{HeaderFn, TemplateKind, WorkTemplate};
use crate::hex::{hex, unhex};
use crate::scrypt::{meets, share_target, Job};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

/// Extranonce2 bytes: the value big-endian, `size` bytes wide.
fn en2_bytes(en2: u64, size: usize) -> Vec<u8> {
    let b = en2.to_be_bytes();
    if size >= 8 {
        let mut v = vec![0u8; size - 8];
        v.extend_from_slice(&b);
        v
    } else {
        b[8 - size..].to_vec()
    }
}

/// Extranonce2 width from the subscribe result: 1..=16 bytes (real pools
/// use 4; the cap keeps a hostile value from sizing every header's buffer).
fn en2_size(v: u64) -> Result<usize, String> {
    match v {
        1..=16 => Ok(v as usize),
        _ => Err(format!(
            "pool gave an extranonce2 size of {v} bytes (expected 1-16)"
        )),
    }
}

/// Scrypt jobs kept for submits: a pool that never sends `clean` would
/// otherwise grow the table forever.
pub(crate) const MAX_JOBS: usize = 32;

/// Job table for submits, oldest evicted past [`MAX_JOBS`].
#[derive(Default)]
pub(crate) struct JobBook {
    map: HashMap<String, Job>,
    order: VecDeque<String>,
}

impl JobBook {
    pub(crate) fn insert(&mut self, job: Job) {
        if self.map.insert(job.id.clone(), job.clone()).is_none() {
            self.order.push_back(job.id);
            while self.order.len() > MAX_JOBS {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
        }
    }

    pub(crate) fn get(&self, id: &str) -> Option<&Job> {
        self.map.get(id)
    }

    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }
}

/// Runs one connection. `Ok(true)` once a job arrived (the pool works).
pub(crate) fn session(stream: TcpStream, ctx: &mut SessionCtx<'_>) -> Result<bool, String> {
    // Hits still queued from an earlier connection belong to dead jobs.
    while ctx.rx.try_recv().is_ok() {}
    let floor = *ctx.generation + 1;
    let mut c = Conn::new(stream)?;
    let sub = c.call(
        "mining.subscribe",
        json!([format!("hashhard-miner/{}", env!("CARGO_PKG_VERSION"))]),
    )?;
    let auth = c.call("mining.authorize", json!([ctx.cfg.user, ctx.cfg.pass]))?;
    let (mut en1, mut en2_size): (Option<Vec<u8>>, usize) = (None, 4);
    let mut diff = 1.0f64;
    let mut jobs = JobBook::default();
    let mut pending: HashSet<u64> = HashSet::new();
    let mut got_job = false;
    loop {
        if ctx.stop.load(Ordering::SeqCst) {
            return Ok(got_job);
        }
        while let Ok(h) = ctx.rx.try_recv() {
            if h.generation < floor {
                continue;
            }
            let Some(job) = jobs.get(&h.job_id) else {
                continue;
            };
            // The pool judges every submit by its latest set_difficulty,
            // which can arrive without a new job: a hit found at the old
            // (easier) target would come back "low difficulty".
            if !meets(&h.hash, &share_target(diff)) {
                continue;
            }
            let id = c.call(
                "mining.submit",
                json!([
                    ctx.cfg.user,
                    h.job_id,
                    hex(&en2_bytes(h.extra, en2_size)),
                    format!("{:08x}", job.ntime),
                    format!("{:08x}", h.nonce as u32)
                ]),
            )?;
            if pending.len() >= super::MAX_PENDING {
                pending.clear(); // the pool is not answering submits
            }
            pending.insert(id);
        }
        // Login gets LOGIN_TIMEOUT; after the first job, the configured silence.
        let limit = if got_job {
            ctx.cfg.silence
        } else {
            ctx.cfg.silence.min(super::LOGIN_TIMEOUT)
        };
        let Some(m) = c.recv(Duration::from_millis(20), limit)? else {
            continue;
        };
        let id = m["id"].as_u64();
        match (m["method"].as_str(), id) {
            (Some("mining.set_difficulty"), _) => {
                diff = m["params"][0].as_f64().ok_or("bad set_difficulty")?;
                ctx.report.info(&format!("difficulty {diff}"));
            }
            (Some("mining.notify"), _) => {
                let e1 = en1.clone().ok_or("notify before subscribe result")?;
                let job = Job::from_notify(&m["params"])?;
                *ctx.generation += 1;
                let clean = job.clean || !got_job;
                if clean {
                    jobs.clear();
                }
                jobs.insert(job.clone());
                let size = en2_size;
                let id = job.id.clone();
                let header_for: HeaderFn =
                    Arc::new(move |en2| job.header(&e1, &en2_bytes(en2, size), 0));
                let en2_max = if size >= 4 {
                    1u64 << 32
                } else {
                    1u64 << (8 * size)
                };
                ctx.rig.set_work(WorkTemplate {
                    job_id: id.clone(),
                    target: share_target(diff),
                    generation: *ctx.generation,
                    clean,
                    kind: TemplateKind::Scrypt {
                        header_for,
                        en2_max,
                    },
                });
                got_job = true;
                ctx.report
                    .info(&format!("new job {id} (difficulty {diff})"));
            }
            (Some(other), _) => ctx.report.info(&format!("ignoring {other}")),
            (None, Some(i)) if i == sub => {
                let r = &m["result"];
                en1 = Some(unhex(r[1].as_str().ok_or("subscribe: no extranonce1")?)?);
                en2_size = self::en2_size(r[2].as_u64().ok_or("subscribe: no extranonce2 size")?)?;
            }
            (None, Some(i)) if i == auth => {
                if m["result"] != Value::Bool(true) {
                    return Err(format!("login refused: {}", error_text(&m)));
                }
            }
            (None, Some(i)) if pending.remove(&i) => {
                let ok = m["result"] == Value::Bool(true);
                ctx.report
                    .share(ok, &if ok { String::new() } else { error_text(&m) });
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{en2_bytes, en2_size, JobBook, MAX_JOBS};
    use crate::scrypt::Job;
    use serde_json::json;

    #[test]
    fn en2_size_must_be_between_1_and_16() {
        assert!(en2_size(0).is_err());
        assert_eq!(en2_size(4), Ok(4));
        assert_eq!(en2_size(16), Ok(16));
        assert!(en2_size(17).is_err());
        assert!(en2_size(u64::MAX).is_err());
    }

    #[test]
    fn job_book_keeps_only_the_newest_jobs() {
        let job = |id: &str| {
            Job::from_notify(&json!([
                id,
                "00".repeat(32),
                "01",
                "02",
                [],
                "20000000",
                "1e0ffff0",
                "6560a1b2",
                false
            ]))
            .unwrap()
        };
        let mut b = JobBook::default();
        for i in 0..MAX_JOBS + 5 {
            b.insert(job(&format!("j{i}")));
        }
        assert_eq!(b.len(), MAX_JOBS);
        assert!(b.get("j0").is_none(), "oldest evicted");
        assert!(b.get(&format!("j{}", MAX_JOBS + 4)).is_some());
        b.clear();
        assert_eq!(b.len(), 0);
    }

    #[test]
    fn en2_is_big_endian_at_the_pool_width() {
        assert_eq!(en2_bytes(0x0102_0304, 4), vec![1, 2, 3, 4]);
        assert_eq!(en2_bytes(5, 2), vec![0, 5]);
        assert_eq!(en2_bytes(1, 9), vec![0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
}
