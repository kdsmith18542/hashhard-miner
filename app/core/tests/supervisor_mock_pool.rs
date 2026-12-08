//! T2 integration drill: the app supervisor starts the real miner sidecar
//! against an in-process mock pool, receives `job` and accepted `share`
//! events, and stops it without leaving a process behind.
//!
//! T2 is Linux-only. Run this from the workspace so Cargo also builds the
//! `hashhard-miner` binary; `cargo test --workspace` does that.
#![cfg(target_os = "linux")]

use hashhard_miner_app_core::{Profile, SidecarEvent, Supervisor};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const EN1: &str = "01020304";

fn miner_binary() -> PathBuf {
    if let Some(p) = std::env::var_os("HASHHARD_MINER_BIN") {
        return PathBuf::from(p);
    }
    // The test lives under target/<profile>/build/...; the workspace
    // binary is in the nearest ancestor directory that has it.
    let exe = std::env::current_exe().expect("current test binary");
    for dir in exe.ancestors() {
        for name in ["hashhard-miner", "hashhard-miner.exe"] {
            let p = dir.join(name);
            if p.is_file() {
                return p;
            }
        }
    }
    panic!(
        "miner sidecar not built under {}; run `cargo test --workspace`",
        exe.display()
    );
}

fn notify(job: &str) -> Value {
    json!([
        job,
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

/// One Scrypt V1 connection: easy job, every submit accepted.
fn mock_pool() -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let h = std::thread::spawn(move || {
        let (sock, _) = listener.accept().expect("miner connects");
        let mut w = sock.try_clone().unwrap();
        for line in BufReader::new(sock).lines() {
            let Ok(line) = line else { break };
            let Ok(m) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let id = m["id"].clone();
            match m["method"].as_str().unwrap_or("") {
                "mining.subscribe" => {
                    writeln!(
                        w,
                        "{}",
                        json!({"id": id,
                            "result": [[["mining.notify", "s"]], EN1, 4],
                            "error": null})
                    )
                    .unwrap();
                }
                "mining.authorize" => {
                    writeln!(w, "{}", json!({"id": id, "result": true, "error": null})).unwrap();
                    writeln!(
                        w,
                        "{}",
                        json!({"id": null, "method": "mining.set_difficulty",
                            "params": [0.000001]})
                    )
                    .unwrap();
                    writeln!(
                        w,
                        "{}",
                        json!({"id": null, "method": "mining.notify",
                            "params": notify("app-job")})
                    )
                    .unwrap();
                }
                "mining.submit" => {
                    writeln!(w, "{}", json!({"id": id, "result": true, "error": null})).unwrap();
                }
                _ => {
                    writeln!(
                        w,
                        "{}",
                        json!({"id": id, "result": null,
                            "error": [20, "unknown", null]})
                    )
                    .unwrap();
                }
            }
        }
    });
    (addr, h)
}

#[test]
fn supervisor_drives_the_real_miner_against_a_mock_pool_and_stops_it() {
    let (pool, server) = mock_pool();
    let profile = Profile::new("mock", "Mock pool", "scrypt", vec![pool], "LTCaddr.rig1");
    let (tx, rx) = mpsc::channel();
    let mut sup = Supervisor::spawn(&miner_binary(), &profile, "x", None, tx).unwrap();
    let pid = sup.pid();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut saw_job = false;
    let mut saw_share = false;
    while Instant::now() < deadline && !(saw_job && saw_share) {
        if let Ok(SidecarEvent::Json(v)) = rx.recv_timeout(Duration::from_millis(100)) {
            match v["event"].as_str() {
                Some("job") => {
                    assert_eq!(v["job_id"], "app-job");
                    assert_eq!(v["clean"], true);
                    saw_job = true;
                }
                Some("share") if v["accepted"] == true => saw_share = true,
                _ => {}
            }
        }
    }
    assert!(saw_job, "no job event from the real sidecar");
    assert!(saw_share, "no accepted share from the real sidecar");
    sup.stop().unwrap();
    assert!(!sup.is_running().unwrap());
    // The direct child is reaped; a group kill is used on Linux.
    unsafe {
        assert_eq!(
            libc::kill(pid as i32, 0),
            -1,
            "sidecar pid {pid} still exists after stop"
        );
    }
    server.join().ok();
}
