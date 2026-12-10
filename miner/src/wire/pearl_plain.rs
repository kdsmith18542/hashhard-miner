//! Pearl plain-proof dialect, as HashHard's Pearl pool serves it
//! (hh-stratum `pearl_server.rs`; the dialect OneZeroMiner and SRBMiner
//! speak): no subscribe; `mining.authorize {wallet, worker, encoding}` →
//! ack (may choose `encoding`), then `mining.notify {header, height, job_id,
//! target}`; `mining.submit {job_id, plain_proof}` with the PlainProof
//! base64-encoded, zstd-compressed first when the pool chose zstd. Vardiff
//! re-sends the same job id with a new target; there is no
//! `set_difficulty`.

use super::conn::{error_text, Conn, PoolStream};
use super::SessionCtx;
use crate::backend::{TemplateKind, WorkTemplate};
use crate::pearl::{parse_notify, proof::encode_raw, target_work};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// `ADDR.worker` (or `ADDR/worker`) → (wallet, worker).
fn split_user(user: &str) -> (&str, &str) {
    match user.find(['.', '/']) {
        Some(i) => (&user[..i], &user[i + 1..]),
        None => (user, ""),
    }
}

/// Runs one connection. `Ok(true)` once a job arrived.
pub(crate) fn session(stream: PoolStream, ctx: &mut SessionCtx<'_>) -> Result<bool, String> {
    while ctx.rx.try_recv().is_ok() {}
    let floor = *ctx.generation + 1;
    let mut c = Conn::new(stream)?;
    let (wallet, worker) = split_user(&ctx.cfg.user);
    let auth = c.call(
        "mining.authorize",
        json!({
            "wallet": wallet,
            "worker": worker,
            "agent": concat!("hashhard-miner/", env!("CARGO_PKG_VERSION")),
            "encoding": ["zstd", "plain"],
        }),
    )?;
    let mut zstd = false;
    // Job id -> the 76-byte header it was sent with (a vardiff re-send keeps
    // both and changes only the target).
    let mut jobs: HashMap<String, [u8; 76]> = HashMap::new();
    let mut prev_block: Option<[u8; 32]> = None;
    // Submit id -> proof size, for the share event.
    let mut pending: HashMap<u64, usize> = HashMap::new();
    let mut got_job = false;
    loop {
        if ctx.should_leave() {
            return Ok(got_job);
        }
        while let Ok(h) = ctx.rx.try_recv() {
            let Some(raw) = h.payload.as_deref() else {
                continue;
            };
            if h.generation < floor || !jobs.contains_key(&h.job_id) {
                continue;
            }
            let id = c.call(
                "mining.submit",
                json!({
                    "wallet": wallet,
                    "worker": worker,
                    "job_id": h.job_id,
                    "plain_proof": encode_raw(raw, zstd),
                }),
            )?;
            if pending.len() >= super::MAX_PENDING {
                pending.clear(); // the pool is not answering submits
            }
            pending.insert(id, raw.len());
        }
        let limit = if got_job {
            ctx.cfg.silence
        } else {
            ctx.cfg.silence.min(super::LOGIN_TIMEOUT)
        };
        let Some(m) = c.recv(Duration::from_millis(20), limit)? else {
            continue;
        };
        match (m["method"].as_str(), m["id"].as_u64()) {
            (Some("mining.notify"), _) => {
                let job = parse_notify(&m["params"])?;
                let header = job.header.to_bytes();
                // A new previous block retires every older job; a new id on
                // the same block (or a vardiff re-send) does not.
                let clean = !got_job || prev_block != Some(job.header.prev_block);
                prev_block = Some(job.header.prev_block);
                *ctx.generation += 1;
                if clean {
                    jobs.clear();
                }
                jobs.insert(job.job_id.clone(), header);
                ctx.report.job(
                    &job.job_id,
                    clean,
                    Some(job.height),
                    Some(target_work(&job.target)),
                );
                ctx.rig.set_work(WorkTemplate {
                    job_id: job.job_id.clone(),
                    target: job.target,
                    generation: *ctx.generation,
                    clean,
                    kind: TemplateKind::Pearl { job: Arc::new(job) },
                });
                got_job = true;
            }
            (Some(other), _) => ctx.report.info(&format!("ignoring {other}")),
            (None, Some(i)) if i == auth => {
                if m["result"] != Value::Bool(true) {
                    return Err(format!("login refused: {}", error_text(&m)));
                }
                zstd = m["encoding"].as_str() == Some("zstd");
            }
            (None, Some(i)) if pending.contains_key(&i) => {
                let bytes = pending.remove(&i);
                let ok = m["result"] == Value::Bool(true);
                ctx.report
                    .share_sized(ok, &if ok { String::new() } else { error_text(&m) }, bytes);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_user;

    #[test]
    fn user_splits_into_wallet_and_worker() {
        assert_eq!(split_user("prl1pabc.rig"), ("prl1pabc", "rig"));
        assert_eq!(split_user("prl1pabc/rig.2"), ("prl1pabc", "rig.2"));
        assert_eq!(split_user("prl1pabc"), ("prl1pabc", ""));
    }
}
