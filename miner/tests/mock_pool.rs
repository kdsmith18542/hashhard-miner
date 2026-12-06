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

/// Scrypt V1 mock: subscribe/authorize/set_difficulty/notify, checks every
/// submit with the CPU reference. `drop_after_first` closes the socket after
/// the first accepted share of each connection.
fn spawn_scrypt_pool(diff: f64, drop_after_first: bool) -> (SocketAddr, Submits) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let submits: Submits = Arc::default();
    let seen = submits.clone();
    std::thread::spawn(move || {
        for (conn, s) in l.incoming().enumerate() {
            let Ok(s) = s else { continue };
            let seen = seen.clone();
            std::thread::spawn(move || serve_scrypt(s, conn, diff, drop_after_first, &seen));
        }
    });
    (addr, submits)
}

fn send(w: &mut TcpStream, v: &Value) {
    let _ = w.write_all(format!("{v}\n").as_bytes());
}

fn serve_scrypt(s: TcpStream, conn: usize, diff: f64, drop_after_first: bool, seen: &Submits) {
    let mut w = s.try_clone().unwrap();
    let job_id = format!("c{conn}");
    let job = Job::from_notify(&scrypt_notify(&job_id)).unwrap();
    let target = share_target(diff);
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
                if ok && drop_after_first {
                    return;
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
    let (addr, submits) = spawn_scrypt_pool(0.001, false);
    let report = mine_scrypt(vec![addr.to_string()], &submits, |s| s.iter().any(|x| x.2));
    let s = submits.lock().unwrap();
    assert!(s.iter().any(|x| x.2), "no accepted share: {s:?}");
    assert!(s.iter().all(|x| x.2), "rejected share: {s:?}");
    assert!(report.accepted() >= 1);
    assert_eq!(report.rejected(), 0);
}

#[test]
fn scrypt_reconnects_after_pool_drop() {
    let (addr, submits) = spawn_scrypt_pool(0.001, true);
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
    let (addr, submits) = spawn_scrypt_pool(0.001, false);
    mine_scrypt(vec![dead.to_string(), addr.to_string()], &submits, |s| {
        s.iter().any(|x| x.2)
    });
    assert!(submits.lock().unwrap().iter().any(|x| x.2));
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

/// Merged V1 mock, as hh-stratum's merged_server speaks it: 7-param notify,
/// 3-param submit with a 16-hex u64 nonce, checked with the reference hash.
fn spawn_merged_pool(drop_after_first: bool) -> (SocketAddr, Submits) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let submits: Submits = Arc::default();
    let seen = submits.clone();
    std::thread::spawn(move || {
        for (conn, s) in l.incoming().enumerate() {
            let Ok(s) = s else { continue };
            let seen = seen.clone();
            std::thread::spawn(move || serve_merged(s, conn, drop_after_first, &seen));
        }
    });
    (addr, submits)
}

fn serve_merged(s: TcpStream, conn: usize, drop_after_first: bool, seen: &Submits) {
    let mut w = s.try_clone().unwrap();
    let job_id = format!("m{conn}");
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
                let ok = p[1] == job_id.as_str()
                    && nonce_hex.len() == 16
                    && u64::from_str_radix(nonce_hex, 16)
                        .is_ok_and(|n| reference(&pre, 827, n) <= easy_target());
                seen.lock()
                    .unwrap()
                    .push((conn, p[1].as_str().unwrap_or("").to_string(), ok));
                let resp = if ok {
                    json!({"id": id, "result": true, "error": null})
                } else {
                    json!({"id": id, "result": null, "error": [23, "low difficulty share", null]})
                };
                send(&mut w, &resp);
                if ok && drop_after_first {
                    return;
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
    let (addr, submits) = spawn_merged_pool(false);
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
    let (addr, submits) = spawn_merged_pool(true);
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
