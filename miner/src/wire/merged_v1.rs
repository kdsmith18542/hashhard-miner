//! Merged V1 client (LuckyHash), as HashHard's merged pool serves it
//! (hh-stratum `merged_server.rs`, docs/12): subscribe → `[subs, "", 0]`;
//! authorize `[PARENT.CHILD[.rig], invite]`; notify `[job_id, header_hex,
//! height, pool_target, parent_target, child_target, clean]`; submit
//! `[worker, job_id, nonce_hex16]`. The share target rides in every notify
//! (vardiff re-sends the job); there is no `set_difficulty`. Only the newest
//! job id is ever accepted, so every new id is treated as clean.

use super::conn::{error_text, Conn};
use super::SessionCtx;
use crate::backend::{TemplateKind, WorkTemplate};
use crate::hex::unhex;
use crate::lucky::preimage;
use crate::scrypt::meets;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::net::TcpStream;
use std::sync::atomic::Ordering;
use std::time::Duration;

fn target(v: &Value, what: &str) -> Result<[u8; 32], String> {
    let b = unhex(v.as_str().ok_or(format!("notify: {what} missing"))?)?;
    b.try_into()
        .map_err(|_| format!("notify: {what} is not 32 bytes"))
}

/// Runs one connection. `Ok(true)` once a job arrived.
pub(crate) fn session(stream: TcpStream, ctx: &mut SessionCtx<'_>) -> Result<bool, String> {
    while ctx.rx.try_recv().is_ok() {}
    let floor = *ctx.generation + 1;
    let mut c = Conn::new(stream)?;
    c.call("mining.subscribe", json!([]))?;
    let auth = c.call("mining.authorize", json!([ctx.cfg.user, ctx.cfg.pass]))?;
    // Job id -> the share target last sent with it (a vardiff re-send keeps
    // the id and changes the target; the pool applies it at once).
    let mut jobs: HashMap<String, [u8; 32]> = HashMap::new();
    let mut pending: HashSet<u64> = HashSet::new();
    let mut got_job = false;
    loop {
        if ctx.stop.load(Ordering::SeqCst) {
            return Ok(got_job);
        }
        while let Ok(h) = ctx.rx.try_recv() {
            if h.generation < floor || !jobs.get(&h.job_id).is_some_and(|t| meets(&h.hash, t)) {
                continue;
            }
            let id = c.call(
                "mining.submit",
                json!([ctx.cfg.user, h.job_id, format!("{:016x}", h.nonce)]),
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
        match (m["method"].as_str(), m["id"].as_u64()) {
            (Some("mining.notify"), _) => {
                let p = &m["params"];
                let job_id = p[0].as_str().ok_or("notify: job id missing")?.to_string();
                let pre = preimage(p[1].as_str().ok_or("notify: header missing")?)?;
                let height = p[2].as_u64().ok_or("notify: height missing")?;
                let pool_target = target(&p[3], "pool target")?;
                // The merged pool accepts only its newest job id, whatever
                // `clean` says (it sends `false` when a child block rotates
                // the job at the same parent height), so a new id always
                // retires the old work. A re-sent id (vardiff) keeps its flag.
                let clean =
                    p[6].as_bool().unwrap_or(false) || !got_job || !jobs.contains_key(&job_id);
                *ctx.generation += 1;
                if clean {
                    jobs.clear();
                }
                jobs.insert(job_id.clone(), pool_target);
                ctx.rig.set_work(WorkTemplate {
                    job_id: job_id.clone(),
                    target: pool_target,
                    generation: *ctx.generation,
                    clean,
                    kind: TemplateKind::Lucky {
                        preimage: pre,
                        height,
                    },
                });
                got_job = true;
                ctx.report
                    .info(&format!("new job {job_id} at height {height}"));
            }
            (Some(other), _) => ctx.report.info(&format!("ignoring {other}")),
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
