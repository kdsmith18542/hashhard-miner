//! Pool clients: one session per connection, with reconnect and failover.

mod conn;
pub mod merged_v1;
pub mod pearl_plain;
pub mod scrypt_v1;

use crate::backend::{Candidate, Rig};
use crate::report::Reporter;
use conn::PoolStream;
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
    /// Pearl (PRL) over the plain-proof dialect (HashHard :3350).
    Pearlhash,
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
                    Algo::Pearlhash => pearl_plain::session(stream, &mut ctx),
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

fn connect(pool: &str) -> Result<PoolStream, String> {
    let addr = parse_pool(pool)?;
    let addrs = (addr.host.as_str(), addr.port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}: {e}", addr.host))?;
    let mut last = "no address".to_string();
    for a in addrs {
        match TcpStream::connect_timeout(&a, Duration::from_secs(10)) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                return if addr.tls {
                    PoolStream::tls(s, &addr.host)
                } else {
                    Ok(PoolStream::plain(s))
                };
            }
            Err(e) => last = format!("connect: {e}"),
        }
    }
    Err(last)
}

/// A `--pool` value: `HOST:PORT`, optionally prefixed with
/// `stratum+tcp://` or `stratum+ssl://` (TLS). `stratum+tls://` and
/// `stratum://` are accepted too; a bare `HOST:PORT` is plaintext.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PoolAddr {
    host: String,
    port: u16,
    tls: bool,
}

fn parse_pool(raw: &str) -> Result<PoolAddr, String> {
    let (rest, tls) = if let Some(r) = raw.strip_prefix("stratum+ssl://") {
        (r, true)
    } else if let Some(r) = raw.strip_prefix("stratum+tls://") {
        (r, true)
    } else if let Some(r) = raw.strip_prefix("tls://") {
        (r, true)
    } else if let Some(r) = raw.strip_prefix("stratum+tcp://") {
        (r, false)
    } else if let Some(r) = raw.strip_prefix("stratum://") {
        (r, false)
    } else if raw.contains("://") {
        return Err("unsupported scheme (use stratum+tcp:// or stratum+ssl://)".to_string());
    } else {
        (raw, false)
    };
    let (host, port) = rest
        .rsplit_once(':')
        .ok_or_else(|| "expected HOST:PORT".to_string())?;
    let port: u16 = port.parse().map_err(|_| format!("bad port {port}"))?;
    if port == 0 {
        return Err("port must be 1-65535".to_string());
    }
    if host.is_empty()
        || host.chars().any(|c| c.is_whitespace() || c.is_control())
        || host.contains(['/', '?', '#', '@'])
    {
        return Err("invalid host".to_string());
    }
    let bracketed = host.starts_with('[') && host.ends_with(']');
    if host.starts_with('[') != host.ends_with(']') {
        return Err("mismatched IPv6 brackets".to_string());
    }
    if host.contains(':') && !bracketed {
        return Err("wrap an IPv6 host in [brackets]".to_string());
    }
    let host = if bracketed {
        &host[1..host.len() - 1]
    } else {
        host
    };
    if host.is_empty() {
        return Err("invalid host".to_string());
    }
    Ok(PoolAddr {
        host: host.to_string(),
        port,
        tls,
    })
}

pub(crate) fn sleep_unless(stop: &AtomicBool, d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d && !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_pool, PoolAddr};

    #[test]
    fn pool_urls_parse_into_host_port_and_transport() {
        let want = |host: &str, port: u16, tls: bool| PoolAddr {
            host: host.into(),
            port,
            tls,
        };
        assert_eq!(
            parse_pool("hashhard.cc:3345").unwrap(),
            want("hashhard.cc", 3345, false)
        );
        assert_eq!(
            parse_pool("stratum+tcp://hashhard.cc:3345").unwrap(),
            want("hashhard.cc", 3345, false)
        );
        assert_eq!(
            parse_pool("stratum+ssl://hashhard.cc:3355").unwrap(),
            want("hashhard.cc", 3355, true)
        );
        assert_eq!(
            parse_pool("stratum+tls://hashhard.cc:3355").unwrap(),
            want("hashhard.cc", 3355, true)
        );
        assert_eq!(parse_pool("[::1]:3355").unwrap(), want("::1", 3355, false));
        assert_eq!(
            parse_pool("stratum+ssl://[::1]:3355").unwrap(),
            want("::1", 3355, true)
        );
        assert!(parse_pool("https://hashhard.cc:3355").is_err());
        assert!(parse_pool("hashhard.cc").is_err());
        assert!(parse_pool("hashhard.cc:0").is_err());
        assert!(parse_pool("bad host:3345").is_err());
    }
}
