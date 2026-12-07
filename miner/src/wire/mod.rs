//! Pool clients: one session per connection, with reconnect and failover.

mod conn;
pub mod merged_v1;
pub mod scrypt_v1;

use crate::backend::{Candidate, Rig};
use crate::report::Reporter;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

/// Hash algorithm; it also fixes the wire dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algo {
    /// Scrypt over Stratum V1 (LTC + AuxPoW children).
    Scrypt,
    /// LuckyHash over the merged V1 dialect (Lucky Lode + Trellis).
    Luckyhash,
}

#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// `host:port`, tried in order.
    pub pools: Vec<String>,
    pub user: String,
    pub pass: String,
    pub algo: Algo,
    /// Leave a pool that has sent nothing for this long while mining (a hung
    /// pool or a half-open connection never errors on its own). Login gets
    /// at most [`LOGIN_TIMEOUT`].
    pub silence: Duration,
    /// While mining on a pool other than the first, leave it after this
    /// long to try the first one again (it is the operator's choice; a
    /// failover is meant to be temporary).
    pub failback: Duration,
}

/// Default [`PoolConfig::failback`].
pub const DEFAULT_FAILBACK: Duration = Duration::from_secs(600);

/// Default [`PoolConfig::silence`]: longer than nearly every gap between
/// Litecoin blocks, after which a pool sends a new job.
pub const DEFAULT_SILENCE: Duration = Duration::from_secs(600);

/// Submits awaiting a reply; past this the pool is not answering them and
/// the set is reset rather than grown.
pub(crate) const MAX_PENDING: usize = 4096;

/// Longest wait for the pool's answers to subscribe and authorize.
pub const LOGIN_TIMEOUT: Duration = Duration::from_secs(30);

/// Shared by every dialect's session.
pub(crate) struct SessionCtx<'a> {
    pub cfg: &'a PoolConfig,
    pub rig: &'a Rig,
    pub rx: &'a Receiver<Candidate>,
    pub report: &'a Reporter,
    pub stop: &'a AtomicBool,
    /// Job generation, increasing across sessions so stale hits never match.
    pub generation: &'a mut u64,
    /// End the session at this time (failback to the first pool).
    pub leave_at: Option<Instant>,
}

impl SessionCtx<'_> {
    /// Stop requested, or time to fail back.
    pub(crate) fn should_leave(&self) -> bool {
        self.stop.load(Ordering::SeqCst) || self.leave_at.is_some_and(|t| Instant::now() >= t)
    }
}

const MAX_BACKOFF: Duration = Duration::from_secs(60);

/// Mine until `stop`: connect to each pool in turn, reconnecting with
/// backoff (1, 2, 4 … 60 s) whenever every pool has failed without a job.
pub fn run_pools(
    cfg: &PoolConfig,
    rig: &Rig,
    rx: &Receiver<Candidate>,
    report: &Reporter,
    stop: &AtomicBool,
) {
    let mut generation = 0u64;
    let mut backoff = Duration::from_secs(1);
    let mut idx = 0usize;
    let mut round_productive = false;
    let mut leave_at: Option<Instant> = None;
    while !stop.load(Ordering::SeqCst) && !cfg.pools.is_empty() {
        let pool = &cfg.pools[idx];
        match connect(pool) {
            Ok(stream) => {
                report.info(&format!("connected to {pool}"));
                leave_at = (idx != 0).then(|| Instant::now() + cfg.failback);
                let mut ctx = SessionCtx {
                    cfg,
                    rig,
                    rx,
                    report,
                    stop,
                    generation: &mut generation,
                    leave_at,
                };
                let r = match cfg.algo {
                    Algo::Scrypt => scrypt_v1::session(stream, &mut ctx),
                    Algo::Luckyhash => merged_v1::session(stream, &mut ctx),
                };
                match r {
                    Ok(true) => round_productive = true,
                    Ok(false) => {}
                    Err(e) => report.error(&format!("{pool}: {e}")),
                }
            }
            Err(e) => report.error(&format!("{pool}: {e}")),
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if leave_at.take().is_some_and(|t| Instant::now() >= t) {
            report.info(&format!("trying the first pool {} again", cfg.pools[0]));
            idx = 0;
            backoff = Duration::from_secs(1);
            continue;
        }
        idx = (idx + 1) % cfg.pools.len();
        if idx == 0 {
            // A full pass over the list: wait before the next one.
            if round_productive {
                backoff = Duration::from_secs(1);
            }
            report.info(&format!("reconnecting in {}s", backoff.as_secs()));
            sleep_unless(stop, backoff);
            if !round_productive {
                backoff = (backoff * 2).min(MAX_BACKOFF);
            }
            round_productive = false;
        }
    }
}

fn connect(pool: &str) -> Result<TcpStream, String> {
    let addrs = pool
        .to_socket_addrs()
        .map_err(|e| format!("resolve: {e}"))?;
    let mut last = "no address".to_string();
    for a in addrs {
        match TcpStream::connect_timeout(&a, Duration::from_secs(10)) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                return Ok(s);
            }
            Err(e) => last = format!("connect: {e}"),
        }
    }
    Err(last)
}

pub(crate) fn sleep_unless(stop: &AtomicBool, d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d && !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }
}
