//! In-process mock pools for both dialects, and end-to-end tests of the
//! real client + rig + CPU backends against them (no network).

use hashhard_miner::backend::{Backend, Rig};
use hashhard_miner::report::Reporter;
use hashhard_miner::scrypt::cpu::ScryptCpu;
use hashhard_miner::scrypt::{pow_hash, share_target, Job};
use hashhard_miner::wire::{run_pools, Algo, PoolConfig};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One submit the mock saw: (connection number, job id, accepted).
type Submits = Arc<Mutex<Vec<(usize, String, bool)>>>;

const EN1: &str = "01020304";

fn scrypt_notify(job_id: &str) -> Value {
    json!([
        job_id,
        "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
        "01000000010000",
        "ffffffff0100",
        [],
        "20000000",
        "1e0ffff0",
        "6560a1b2",
        true
    ])
}

/// How the Scrypt mock behaves after the first accepted share.
#[derive(Clone, Copy, PartialEq)]
enum ScryptAfter {
    Nothing,
    /// Close the socket (reconnect tests).
    Drop,
    /// Raise the difficulty a millionfold with `set_difficulty` and no new
    /// job, as hh-stratum's vardiff does; the new target applies at once.
    Raise,
}

/// Scrypt V1 mock: subscribe/authorize/set_difficulty/notify, checks every
/// submit with the CPU reference against the current difficulty. `late`
/// counts submits arriving more than 200 ms after a difficulty raise.
fn spawn_scrypt_pool(diff: f64, after: ScryptAfter) -> (SocketAddr, Submits, Arc<Mutex<usize>>) {
    spawn_scrypt_pool_on("127.0.0.1:0", diff, after)
}

fn spawn_scrypt_pool_on(
    bind: &str,
    diff: f64,
    after: ScryptAfter,
) -> (SocketAddr, Submits, Arc<Mutex<usize>>) {
    let l = TcpListener::bind(bind).unwrap();
    let addr = l.local_addr().unwrap();
    let submits: Submits = Arc::default();
    let late: Arc<Mutex<usize>> = Arc::default();
    let (seen, late2) = (submits.clone(), late.clone());
    std::thread::spawn(move || {
        for (conn, s) in l.incoming().enumerate() {
            let Ok(s) = s else { continue };
            let (seen, late) = (seen.clone(), late2.clone());
            std::thread::spawn(move || serve_scrypt(s, conn, diff, after, &seen, &late));
        }
    });
    (addr, submits, late)
}

fn send(w: &mut TcpStream, v: &Value) {
    let _ = w.write_all(format!("{v}\n").as_bytes());
}

fn serve_scrypt(
    s: TcpStream,
    conn: usize,
    diff: f64,
    after: ScryptAfter,
    seen: &Submits,
    late: &Mutex<usize>,
) {
    let mut w = s.try_clone().unwrap();
    let job_id = format!("c{conn}");
    let job = Job::from_notify(&scrypt_notify(&job_id)).unwrap();
    let mut target = share_target(diff);
    let mut raised_at: Option<Instant> = None;
    for line in BufReader::new(s).lines() {
        let Ok(line) = line else { return };
        let m: Value = serde_json::from_str(&line).unwrap();
        let id = m["id"].clone();
        match m["method"].as_str().unwrap_or("") {
            "mining.subscribe" => send(
                &mut w,
                &json!({"id": id, "result": [[["mining.notify", "s"]], EN1, 4], "error": null}),
            ),
            "mining.authorize" => {
                send(&mut w, &json!({"id": id, "result": true, "error": null}));
                send(
                    &mut w,
                    &json!({"id": null, "method": "mining.set_difficulty", "params": [diff]}),
                );
                send(
                    &mut w,
                    &json!({"id": null, "method": "mining.notify", "params": scrypt_notify(&job_id)}),
                );
            }
            "mining.submit" => {
                let p = &m["params"];
                if raised_at.is_some_and(|t| t.elapsed() > Duration::from_millis(200)) {
                    *late.lock().unwrap() += 1;
                }
                let ok = p[1] == job_id.as_str() && {
                    let en2 = hashhard_miner::hex::unhex(p[2].as_str().unwrap()).unwrap();
                    let ntime = u32::from_str_radix(p[3].as_str().unwrap(), 16).unwrap();
                    let nonce = u32::from_str_radix(p[4].as_str().unwrap(), 16).unwrap();
                    let mut j = job.clone();
                    j.ntime = ntime;
                    let h = j.header(&hashhard_miner::hex::unhex(EN1).unwrap(), &en2, nonce);
                    en2.len() == 4 && pow_hash(&h) <= target
                };
                seen.lock()
                    .unwrap()
                    .push((conn, p[1].as_str().unwrap_or("").to_string(), ok));
                send(
                    &mut w,
                    &json!({"id": id, "result": ok, "error": if ok { Value::Null } else { json!([23, "bad share", null]) }}),
                );
                if ok && after == ScryptAfter::Drop {
                    return;
                }
                if ok && after == ScryptAfter::Raise && raised_at.is_none() {
                    target = share_target(diff * 1e6);
                    raised_at = Some(Instant::now());
                    send(
                        &mut w,
                        &json!({"id": null, "method": "mining.set_difficulty", "params": [diff * 1e6]}),
                    );
                }
            }
            _ => send(
                &mut w,
                &json!({"id": id, "result": null, "error": [20, "unknown", null]}),
            ),
        }
    }
}

/// Run the real client with CPU Scrypt until `done` holds or 60 s pass.
fn mine_scrypt(
    pools: Vec<String>,
    submits: &Submits,
    done: impl Fn(&[(usize, String, bool)]) -> bool,
) -> Arc<Reporter> {
    let (tx, rx) = channel();
    let rig = Rig::start(vec![Box::new(ScryptCpu::new(2)) as Box<dyn Backend>], tx);
    let report = Arc::new(Reporter::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let cfg = PoolConfig {
        pools,
        user: "LTCaddr.rig".into(),
        pass: "d=0.001".into(),
        algo: Algo::Scrypt,
        // Short, so the silent-pool test fails over within seconds.
        silence: Duration::from_secs(5),
        // Short, so the failback test returns within seconds.
        failback: Duration::from_secs(2),
    };
    let (r2, s2) = (report.clone(), stop.clone());
    let client = std::thread::spawn(move || {
        run_pools(&cfg, &rig, &rx, &r2, &s2);
        rig.stop();
    });
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(60) && !done(&submits.lock().unwrap()) {
        std::thread::sleep(Duration::from_millis(50));
    }
    stop.store(true, Ordering::SeqCst);
    client.join().unwrap();
    report
}

#[test]
fn scrypt_mines_mock_pool() {
    let (addr, submits, _) = spawn_scrypt_pool(0.001, ScryptAfter::Nothing);
    let report = mine_scrypt(vec![addr.to_string()], &submits, |s| s.iter().any(|x| x.2));
    let s = submits.lock().unwrap();
    assert!(s.iter().any(|x| x.2), "no accepted share: {s:?}");
    assert!(s.iter().all(|x| x.2), "rejected share: {s:?}");
    assert!(report.accepted() >= 1);
    assert_eq!(report.rejected(), 0);
}

#[test]
fn scrypt_reconnects_after_pool_drop() {
    let (addr, submits, _) = spawn_scrypt_pool(0.001, ScryptAfter::Drop);
    mine_scrypt(vec![addr.to_string()], &submits, |s| {
        s.iter().any(|x| x.0 >= 1 && x.2)
    });
    let s = submits.lock().unwrap();
    assert!(
        s.iter().any(|x| x.0 >= 1 && x.2),
        "no accepted share after reconnect: {s:?}"
    );
    // After a reconnect only the new connection's job is submitted.
    assert!(
        s.iter().all(|(conn, job, _)| *job == format!("c{conn}")),
        "stale job submitted: {s:?}"
    );
}

#[test]
fn scrypt_fails_over_to_second_pool() {
    let dead = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap(); // closed on drop
    let (addr, submits, _) = spawn_scrypt_pool(0.001, ScryptAfter::Nothing);
    mine_scrypt(vec![dead.to_string(), addr.to_string()], &submits, |s| {
        s.iter().any(|x| x.2)
    });
    assert!(submits.lock().unwrap().iter().any(|x| x.2));
}

/// The first pool is the operator's choice: after failing over, the miner
/// tries it again and returns once it is back.
#[test]
fn scrypt_fails_back_to_the_first_pool_when_it_returns() {
    let primary = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap(); // closed on drop
    let (backup, backup_submits, _) = spawn_scrypt_pool(0.001, ScryptAfter::Nothing);
    let primary_submits: Submits = Arc::default();
    let p2 = primary_submits.clone();
    let b2 = backup_submits.clone();
    // Bring the primary up once the miner is earning on the backup.
    std::thread::spawn(move || {
        let t = Instant::now();
        while !b2.lock().unwrap().iter().any(|x| x.2) && t.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let (_, s, _) = spawn_scrypt_pool_on(&primary.to_string(), 0.001, ScryptAfter::Nothing);
        loop {
            let got: Vec<_> = s.lock().unwrap().clone();
            if !got.is_empty() {
                p2.lock().unwrap().extend(got);
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    let ps = primary_submits.clone();
    mine_scrypt(
        vec![primary.to_string(), backup.to_string()],
        &backup_submits,
        move |_| ps.lock().unwrap().iter().any(|x| x.2),
    );
    assert!(
        backup_submits.lock().unwrap().iter().any(|x| x.2),
        "never mined on the backup"
    );
    assert!(
        primary_submits.lock().unwrap().iter().any(|x| x.2),
        "never returned to the first pool"
    );
}

/// A pool that accepts the connection and then says nothing (hung process,
/// half-open TCP) must not hold the miner: it fails over to the next pool.
#[test]
fn scrypt_fails_over_from_a_silent_pool() {
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let silent_addr = silent.local_addr().unwrap();
    std::thread::spawn(move || {
        let held: Vec<TcpStream> = silent.incoming().map_while(Result::ok).collect();
        drop(held);
    });
    let (addr, submits, _) = spawn_scrypt_pool(0.001, ScryptAfter::Nothing);
    mine_scrypt(
        vec![silent_addr.to_string(), addr.to_string()],
        &submits,
        |s| s.iter().any(|x| x.2),
    );
    assert!(
        submits.lock().unwrap().iter().any(|x| x.2),
        "never left the silent pool"
    );
}

/// hh-stratum's Scrypt vardiff raises the difficulty with `set_difficulty`
/// alone and judges the next submit by it, so hits found at the old target
/// must not be sent once the raise has arrived.
#[test]
fn scrypt_drops_hits_below_a_raised_difficulty() {
    let (addr, submits, late) = spawn_scrypt_pool(0.001, ScryptAfter::Raise);
    let first: Mutex<Option<Instant>> = Mutex::new(None);
    mine_scrypt(vec![addr.to_string()], &submits, |s| {
        let mut f = first.lock().unwrap();
        if f.is_none() && s.iter().any(|x| x.2) {
            *f = Some(Instant::now());
        }
        f.is_some_and(|t| t.elapsed() > Duration::from_secs(3))
    });
    assert!(
        submits.lock().unwrap().iter().any(|x| x.2),
        "no first share"
    );
    assert_eq!(
        *late.lock().unwrap(),
        0,
        "shares below the raised difficulty were sent"
    );
}

// ---- merged V1 (LuckyHash) --------------------------------------------------

use hashhard_miner::lucky::cpu::LuckyCpu;
use hashhard_miner::lucky::{preimage, reference};

const KAT1_FIELDS: &str = "040001004be05ab8615f0ed0cfc6b627f49b4ca17fdca6ff38bfad1c24a8e36b30301f94f9d75f34cf2c618fed558dfab13770b157e5f4d6d238ec7a7675dc9c7de7dd2afbc2f4300c01f0b7820d00e3347c8da4ee614674376cbc45359daa54f9b5493e9e40de6a497e091e";

/// ~1 in 256 LuckyHash digests meet this.
fn easy_target() -> [u8; 32] {
    let mut t = [0xff; 32];
    t[0] = 0;
    t
}

/// How the merged mock behaves after an accepted share.
#[derive(Clone, Copy, PartialEq)]
enum After {
    Nothing,
    /// Close the socket (reconnect tests).
    Drop,
    /// Issue a new job id with `clean=false`, as hh-stratum's merged server
    /// does when a child block lands at the same parent height, and accept
    /// only the newest id from then on.
    Rotate,
    /// Re-send the same job id with a far harder share target
    /// (`clean=false`), as hh-stratum's merged vardiff does; the new target
    /// applies at once.
    Retarget,
}

/// ~1 in 2^40 digests meet this: never, in a test.
fn hard_target() -> [u8; 32] {
    let mut t = [0xff; 32];
    t[..5].fill(0);
    t
}

/// Merged V1 mock, as hh-stratum's merged_server speaks it: 7-param notify,
/// 3-param submit with a 16-hex u64 nonce, checked with the reference hash.
/// `late` counts submits for a superseded job that arrive more than 200 ms
/// after the job that replaced it was sent.
fn spawn_merged_pool(after: After) -> (SocketAddr, Submits, Arc<Mutex<usize>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let submits: Submits = Arc::default();
    let late: Arc<Mutex<usize>> = Arc::default();
    let (seen, late2) = (submits.clone(), late.clone());
    std::thread::spawn(move || {
        for (conn, s) in l.incoming().enumerate() {
            let Ok(s) = s else { continue };
            let (seen, late) = (seen.clone(), late2.clone());
            std::thread::spawn(move || serve_merged(s, conn, after, &seen, &late));
        }
    });
    (addr, submits, late)
}

fn serve_merged(s: TcpStream, conn: usize, after: After, seen: &Submits, late: &Mutex<usize>) {
    let mut w = s.try_clone().unwrap();
    let mut job_id = format!("m{conn}");
    let mut rotated_at: Option<Instant> = None;
    let mut rotations = 0;
    let mut target = easy_target();
    let hex = |b: &[u8]| hashhard_miner::hex::hex(b);
    let pre = preimage(KAT1_FIELDS).unwrap();
    for line in BufReader::new(s).lines() {
        let Ok(line) = line else { return };
        let m: Value = serde_json::from_str(&line).unwrap();
        let id = m["id"].clone();
        match m["method"].as_str().unwrap_or("") {
            "mining.subscribe" => send(
                &mut w,
                &json!({"id": id, "result": [["mining.notify", "sid"], "", 0], "error": null}),
            ),
            "mining.authorize" => {
                send(&mut w, &json!({"id": id, "result": true, "error": null}));
                send(
                    &mut w,
                    &json!({"id": null, "method": "mining.notify", "params": [
                    job_id, KAT1_FIELDS, 827, hex(&easy_target()), hex(&[0u8; 32]), hex(&[0u8; 32]), true]}),
                );
            }
            "mining.submit" => {
                let p = &m["params"];
                let nonce_hex = p[2].as_str().unwrap_or("");
                if (p[1] != job_id.as_str() || after == After::Retarget)
                    && rotated_at.is_some_and(|t| t.elapsed() > Duration::from_millis(200))
                {
                    *late.lock().unwrap() += 1;
                }
                let ok = p[1] == job_id.as_str()
                    && nonce_hex.len() == 16
                    && u64::from_str_radix(nonce_hex, 16)
                        .is_ok_and(|n| reference(&pre, 827, n) <= target);
                seen.lock()
                    .unwrap()
                    .push((conn, p[1].as_str().unwrap_or("").to_string(), ok));
                let resp = if ok {
                    json!({"id": id, "result": true, "error": null})
                } else if p[1] != job_id.as_str() {
                    json!({"id": id, "result": null, "error": [20, "stale share", null]})
                } else {
                    json!({"id": id, "result": null, "error": [23, "low difficulty share", null]})
                };
                send(&mut w, &resp);
                if ok && after == After::Drop {
                    return;
                }
                if ok && after == After::Retarget && rotated_at.is_none() {
                    target = hard_target();
                    rotated_at = Some(Instant::now());
                    send(
                        &mut w,
                        &json!({"id": null, "method": "mining.notify", "params": [
                        job_id, KAT1_FIELDS, 827, hex(&target), hex(&[0u8; 32]), hex(&[0u8; 32]), false]}),
                    );
                }
                if ok && after == After::Rotate {
                    rotations += 1;
                    job_id = format!("m{conn}r{rotations}");
                    rotated_at = Some(Instant::now());
                    send(
                        &mut w,
                        &json!({"id": null, "method": "mining.notify", "params": [
                        job_id, KAT1_FIELDS, 827, hex(&easy_target()), hex(&[0u8; 32]), hex(&[0u8; 32]), false]}),
                    );
                }
            }
            _ => send(
                &mut w,
                &json!({"id": id, "result": null, "error": [-32601, "unknown", null]}),
            ),
        }
    }
}

fn mine_lucky(
    pools: Vec<String>,
    submits: &Submits,
    done: impl Fn(&[(usize, String, bool)]) -> bool,
) -> Arc<Reporter> {
    let (tx, rx) = channel();
    let rig = Rig::start(vec![Box::new(LuckyCpu::new(2)) as Box<dyn Backend>], tx);
    let report = Arc::new(Reporter::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let cfg = PoolConfig {
        pools,
        user: "LKYLaddr.TRLaddr.rig".into(),
        pass: String::new(),
        algo: Algo::Luckyhash,
        // CPU LuckyHash shares can be seconds apart under test load.
        silence: Duration::from_secs(30),
        failback: hashhard_miner::wire::DEFAULT_FAILBACK,
    };
    let (r2, s2) = (report.clone(), stop.clone());
    let client = std::thread::spawn(move || {
        run_pools(&cfg, &rig, &rx, &r2, &s2);
        rig.stop();
    });
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(60) && !done(&submits.lock().unwrap()) {
        std::thread::sleep(Duration::from_millis(50));
    }
    stop.store(true, Ordering::SeqCst);
    client.join().unwrap();
    report
}

#[test]
fn luckyhash_mines_mock_pool() {
    let (addr, submits, _) = spawn_merged_pool(After::Nothing);
    let report = mine_lucky(vec![addr.to_string()], &submits, |s| {
        s.iter().filter(|x| x.2).count() >= 2
    });
    let s = submits.lock().unwrap();
    assert!(s.iter().filter(|x| x.2).count() >= 2, "{s:?}");
    assert!(s.iter().all(|x| x.2), "rejected share: {s:?}");
    assert!(report.accepted() >= 2);
}

#[test]
fn luckyhash_reconnects_after_pool_drop() {
    let (addr, submits, _) = spawn_merged_pool(After::Drop);
    mine_lucky(vec![addr.to_string()], &submits, |s| {
        s.iter().any(|x| x.0 >= 1 && x.2)
    });
    let s = submits.lock().unwrap();
    assert!(
        s.iter().any(|x| x.0 >= 1 && x.2),
        "no accepted share after reconnect: {s:?}"
    );
    assert!(
        s.iter().all(|(conn, job, _)| *job == format!("m{conn}")),
        "stale job submitted: {s:?}"
    );
}

/// hh-stratum's merged pool accepts only the newest job id, even when the
/// notify says `clean=false` (a child block at the same parent height), so
/// the miner must stop working on, and stop submitting, a superseded job.
#[test]
fn luckyhash_drops_superseded_jobs_even_when_not_clean() {
    let (addr, submits, late) = spawn_merged_pool(After::Rotate);
    mine_lucky(vec![addr.to_string()], &submits, |s| {
        s.iter().filter(|x| x.2).count() >= 4
    });
    let s = submits.lock().unwrap();
    assert!(s.iter().filter(|x| x.2).count() >= 4, "{s:?}");
    let late = *late.lock().unwrap();
    assert_eq!(
        late, 0,
        "submits for superseded jobs long after the rotation"
    );
}

/// hh-stratum's merged vardiff re-sends the same job id with the new share
/// target; hits found at the old target must not be sent after that.
#[test]
fn luckyhash_drops_hits_below_a_retargeted_job() {
    let (addr, submits, late) = spawn_merged_pool(After::Retarget);
    let first: Mutex<Option<Instant>> = Mutex::new(None);
    mine_lucky(vec![addr.to_string()], &submits, |s| {
        let mut f = first.lock().unwrap();
        if f.is_none() && s.iter().any(|x| x.2) {
            *f = Some(Instant::now());
        }
        f.is_some_and(|t| t.elapsed() > Duration::from_secs(3))
    });
    assert!(
        submits.lock().unwrap().iter().any(|x| x.2),
        "no first share"
    );
    assert_eq!(
        *late.lock().unwrap(),
        0,
        "shares below the new target were sent"
    );
}

// ---------------------------------------------------------------------------
// Pearl plain-proof dialect (HashHard :3350, hh-stratum pearl_server.rs)
// ---------------------------------------------------------------------------

use hashhard_miner::pearl::cpu::PearlCpu;
use hashhard_miner::pearl::TEST_DIMS;
use zk_pow::v2::api::proof::IncompleteBlockHeader;
use zk_pow::v2::api::seed::SeedDerivation;
use zk_pow::v2::ffi::plain_proof::PlainProof;

const PEARL_HEADER: &str = include_str!("data/header-regtest-h1-76.hex");
/// Saturated share bound: every attempt's first tile is a share.
const PEARL_EASY_BITS: u32 = 0x207f_ffff;
/// About one share per 16 tiles at TEST_DIMS (vardiff re-notify test).
const PEARL_HARD_BITS: u32 = 0x1e04_0000;

#[derive(Clone, Copy, PartialEq)]
enum PearlAfter {
    Nothing,
    /// Ack without `encoding`: the miner must send raw base64.
    NoZstd,
    /// Answer the first two submits with stale (21) then low (23).
    RejectTwo,
    /// After the first accepted share, re-send job j1 at PEARL_HARD_BITS.
    Renotify,
    /// Refuse the wallet at authorize (code 25).
    BadWallet,
    /// Close the socket after the first accepted share.
    Drop,
}

/// One Pearl submit: connection, job id, accepted, zstd-encoded, meets PEARL_HARD_BITS.
#[derive(Debug, Clone)]
struct PearlSubmit {
    conn: usize,
    job: String,
    accepted: bool,
    zstd: bool,
    meets_hard: bool,
}

type PearlSubmits = Arc<Mutex<Vec<PearlSubmit>>>;

fn compact_target_hex(bits: u32) -> String {
    let exp = (bits >> 24) as usize;
    let mut t = [0u8; 32];
    let m = (bits & 0x00ff_ffff).to_be_bytes();
    for (i, &b) in m[1..].iter().enumerate() {
        t[32 - exp + i] = b;
    }
    t.iter().map(|b| format!("{b:02x}")).collect()
}

fn pearl_header() -> IncompleteBlockHeader {
    let hex = PEARL_HEADER.trim();
    let b: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    IncompleteBlockHeader::from_bytes(&b).unwrap()
}

fn pearl_notify(job: &str, bits: u32) -> Value {
    json!({"id": null, "method": "mining.notify", "params": {
        "header": PEARL_HEADER.trim(), "height": 1, "job_id": job, "target": compact_target_hex(bits)}})
}

/// (decoded proof, was zstd)
fn pearl_decode(b64: &str) -> (PlainProof, bool) {
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .unwrap();
    let (raw, z) = match bytes.as_slice() {
        [0x28, 0xb5, 0x2f, 0xfd, ..] => (zstd::decode_all(bytes.as_slice()).unwrap(), true),
        _ => (bytes, false),
    };
    (PlainProof::deserialize_compat(&raw).unwrap(), z)
}

fn pearl_verifies(p: &PlainProof, bits: u32) -> bool {
    zk_pow::v2::api::verify::verify_plain_proof(
        &pearl_header(),
        p,
        Some(bits),
        SeedDerivation::Salted,
    )
    .is_ok()
}

/// (addr, submits, connect times)
fn spawn_pearl_pool(after: PearlAfter) -> (SocketAddr, PearlSubmits, Arc<Mutex<Vec<Instant>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let seen: PearlSubmits = Arc::default();
    let connects: Arc<Mutex<Vec<Instant>>> = Arc::default();
    let (s2, c2) = (seen.clone(), connects.clone());
    std::thread::spawn(move || {
        for (conn, s) in l.incoming().enumerate() {
            let Ok(s) = s else { continue };
            c2.lock().unwrap().push(Instant::now());
            let seen = s2.clone();
            std::thread::spawn(move || serve_pearl(s, conn, after, &seen));
        }
    });
    (addr, seen, connects)
}

fn serve_pearl(s: TcpStream, conn: usize, after: PearlAfter, seen: &PearlSubmits) {
    let mut w = s.try_clone().unwrap();
    let mut r = BufReader::new(s);
    let job = if after == PearlAfter::Drop {
        format!("c{conn}")
    } else {
        "j1".to_string()
    };
    let mut bits = vec![PEARL_EASY_BITS];
    let mut submits = 0;
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let Ok(m) = serde_json::from_str::<Value>(&line) else {
            return;
        };
        let id = m["id"].clone();
        let p = &m["params"];
        match m["method"].as_str().unwrap_or("") {
            "mining.authorize" => {
                assert!(p.is_object(), "plain dialect uses object params: {m}");
                if after == PearlAfter::BadWallet {
                    send(
                        &mut w,
                        &json!({"id": id, "result": null, "error": {"code": 25, "msg": "invalid wallet: needs a prl taproot address"}}),
                    );
                    continue;
                }
                assert_eq!(p["wallet"], "prl1ptest", "{m}");
                assert_eq!(p["worker"], "rig", "{m}");
                let offers_zstd = p["encoding"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|e| e == "zstd"));
                let mut ack = json!({"id": id, "result": true, "error": null});
                if offers_zstd && after != PearlAfter::NoZstd {
                    ack["encoding"] = json!("zstd");
                }
                send(&mut w, &ack);
                send(&mut w, &pearl_notify(&job, PEARL_EASY_BITS));
            }
            "mining.submit" => {
                submits += 1;
                let (proof, zstd) = pearl_decode(p["plain_proof"].as_str().unwrap());
                let job_id = p["job_id"].as_str().unwrap_or("").to_string();
                let meets_hard = pearl_verifies(&proof, PEARL_HARD_BITS);
                // Grace: any target sent on this connection is still honoured.
                let valid = job_id == job && bits.iter().any(|&b| pearl_verifies(&proof, b));
                let reject = match (after, submits) {
                    (PearlAfter::RejectTwo, 1) => Some((21, "stale job")),
                    (PearlAfter::RejectTwo, 2) => Some((23, "low difficulty")),
                    _ if !valid => Some((26, "invalid proof")),
                    _ => None,
                };
                let accepted = reject.is_none();
                seen.lock().unwrap().push(PearlSubmit {
                    conn,
                    job: job_id,
                    accepted,
                    zstd,
                    meets_hard,
                });
                match reject {
                    Some((code, msg)) => send(
                        &mut w,
                        &json!({"id": id, "result": null, "error": {"code": code, "msg": msg}}),
                    ),
                    None => send(&mut w, &json!({"id": id, "result": true, "error": null})),
                }
                if accepted && after == PearlAfter::Renotify && bits.len() == 1 {
                    bits.push(PEARL_HARD_BITS);
                    send(&mut w, &pearl_notify(&job, PEARL_HARD_BITS));
                }
                if accepted && after == PearlAfter::Drop {
                    return;
                }
            }
            other => panic!("plain dialect: unexpected {other}"),
        }
    }
}

fn mine_pearl(pools: Vec<String>, done: impl Fn() -> bool) -> Arc<Reporter> {
    mine_pearl_on(Box::new(PearlCpu::new(TEST_DIMS, 2)), pools, done)
}

fn mine_pearl_on(
    backend: Box<dyn Backend>,
    pools: Vec<String>,
    done: impl Fn() -> bool,
) -> Arc<Reporter> {
    let (tx, rx) = channel();
    let rig = Rig::start(vec![backend], tx);
    let report = Arc::new(Reporter::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let cfg = PoolConfig {
        pools,
        user: "prl1ptest.rig".into(),
        pass: String::new(),
        algo: Algo::Pearlhash,
        silence: Duration::from_secs(60),
        failback: Duration::from_secs(600),
    };
    let (r2, s2) = (report.clone(), stop.clone());
    let client = std::thread::spawn(move || {
        run_pools(&cfg, &rig, &rx, &r2, &s2);
        rig.stop();
    });
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(120) && !done() {
        std::thread::sleep(Duration::from_millis(50));
    }
    // Let in-flight acks reach the reporter (a GPU batch can be ~100 shares
    // at the mock's every-tile-wins target).
    std::thread::sleep(Duration::from_millis(500));
    stop.store(true, Ordering::SeqCst);
    client.join().unwrap();
    report
}

fn accepted(s: &PearlSubmits) -> usize {
    s.lock().unwrap().iter().filter(|x| x.accepted).count()
}

#[test]
fn pearl_shares_are_accepted_by_the_plain_mock() {
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::Nothing);
    let report = mine_pearl(vec![addr.to_string()], || accepted(&seen) >= 2);
    let s = seen.lock().unwrap();
    assert!(s.iter().filter(|x| x.accepted).count() >= 2, "{s:?}");
    assert!(
        s.iter().all(|x| x.accepted && x.zstd && x.job == "j1"),
        "{s:?}"
    );
    assert!(report.accepted() >= 2);
    assert_eq!(report.rejected(), 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn pearl_gpu_shares_accepted_by_plain_mock() {
    let gpu = hashhard_miner::pearl::gpu::PearlGpu::open(0, TEST_DIMS).unwrap();
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::Nothing);
    let report = mine_pearl_on(Box::new(gpu), vec![addr.to_string()], || {
        accepted(&seen) >= 2
    });
    let s = seen.lock().unwrap();
    assert!(s.iter().filter(|x| x.accepted).count() >= 2, "{s:?}");
    assert!(s.iter().all(|x| x.accepted), "{s:?}");
    assert!(
        report.accepted() >= 2,
        "pool saw {} accepted, report {}",
        s.len(),
        report.accepted()
    );
    assert_eq!(report.rejected(), 0);
}

#[test]
fn pearl_plain_encoding_when_pool_does_not_offer_zstd() {
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::NoZstd);
    mine_pearl(vec![addr.to_string()], || accepted(&seen) >= 1);
    let s = seen.lock().unwrap();
    assert!(s.iter().any(|x| x.accepted), "{s:?}");
    assert!(
        s.iter().all(|x| !x.zstd),
        "zstd sent without the pool choosing it: {s:?}"
    );
}

#[test]
fn pearl_stale_and_low_rejects_are_counted() {
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::RejectTwo);
    let report = mine_pearl(vec![addr.to_string()], || accepted(&seen) >= 1);
    assert_eq!(report.rejected(), 2);
    assert!(report.accepted() >= 1, "session continued after rejects");
}

/// Review Focus 1: a vardiff re-notify (same job id and header, harder
/// target) keeps mining the same job; later shares meet the new target.
#[test]
fn pearl_vardiff_renotify_keeps_mining_same_job() {
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::Renotify);
    mine_pearl(vec![addr.to_string()], || {
        seen.lock()
            .unwrap()
            .iter()
            .filter(|x| x.accepted && x.meets_hard)
            .count()
            >= 2
    });
    let s = seen.lock().unwrap();
    assert!(s.iter().all(|x| x.job == "j1" && x.accepted), "{s:?}");
    assert!(s.iter().filter(|x| x.meets_hard).count() >= 2, "{s:?}");
}

/// Review Focus 4: a refused wallet ends the session with an error and the
/// normal backoff, not a hot reconnect loop.
#[test]
fn pearl_bad_wallet_authorize_error_ends_session_without_hot_loop() {
    let (addr, _, connects) = spawn_pearl_pool(PearlAfter::BadWallet);
    let report = mine_pearl(vec![addr.to_string()], || {
        connects.lock().unwrap().len() >= 2
    });
    let c = connects.lock().unwrap();
    assert!(c.len() >= 2, "no reconnect at all");
    assert!(
        c[1] - c[0] >= Duration::from_millis(900),
        "reconnected after {:?}",
        c[1] - c[0]
    );
    assert_eq!(report.accepted(), 0);
}

#[test]
fn pearl_reconnects_after_pool_drop() {
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::Drop);
    mine_pearl(vec![addr.to_string()], || {
        seen.lock()
            .unwrap()
            .iter()
            .any(|x| x.conn >= 1 && x.accepted)
    });
    let s = seen.lock().unwrap();
    assert!(s.iter().any(|x| x.conn >= 1 && x.accepted), "{s:?}");
    assert!(
        s.iter().all(|x| x.job == format!("c{}", x.conn)),
        "stale job submitted: {s:?}"
    );
}

#[test]
fn pearl_fails_over_to_second_pool() {
    let dead = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let (addr, seen, _) = spawn_pearl_pool(PearlAfter::Nothing);
    mine_pearl(vec![dead.to_string(), addr.to_string()], || {
        accepted(&seen) >= 1
    });
    assert!(accepted(&seen) >= 1);
}
