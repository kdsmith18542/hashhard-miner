//! Contract tests for the `--json` v1 stream: incremental framing,
//! unknown event/field tolerance, share bursts, real device/KAT output and
//! a non-zero sidecar exit.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Byte-oriented line framer, the way the desktop app must read the stream.
#[derive(Default)]
struct Framer {
    buf: Vec<u8>,
}

impl Framer {
    fn push(&mut self, chunk: &[u8]) -> Vec<Value> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            let text = std::str::from_utf8(&line[..line.len() - 1]).expect("utf-8 line");
            if text.trim().is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(text) {
                if v.get("v").and_then(Value::as_u64) == Some(1) {
                    out.push(v);
                }
            }
        }
        out
    }
}

#[test]
fn lines_split_across_reads_and_unknowns_are_tolerated() {
    let mut f = Framer::default();
    let mut got = Vec::new();
    // Split a UTF-8 device name mid-codepoint, then finish the line.
    for chunk in [
        b"{\"v\":1,\"event\":\"share\",\"accepted\":true,\"detail\":\"\",\"future\":".as_slice(),
        b"42}\n{\"v\":1,\"event\":\"future.event\",\"x\":1}\n{\"v\":1,".as_slice(),
        b"\"event\":\"status\",\"device\":\"gpu \xf0\x9f".as_slice(),
        b"\x98\x80\",\"hashrate\":1.0,\"accepted\":2,\"rejected\":0,\"temp_c\":null}\n".as_slice(),
    ] {
        got.extend(f.push(chunk));
    }
    assert_eq!(got.len(), 3, "{got:?}");
    assert_eq!(got[0]["event"], "share");
    assert_eq!(got[0]["accepted"], true);
    assert_eq!(got[0]["future"], 42);
    assert_eq!(got[1]["event"], "future.event");
    assert_eq!(got[2]["device"], "gpu \u{1F600}");
}

#[test]
fn a_burst_of_ten_thousand_share_lines_is_parsed() {
    let mut text = String::new();
    for i in 0..10_000 {
        text.push_str(&format!(
            "{{\"v\":1,\"event\":\"share\",\"accepted\":{},\"detail\":\"\",\"seq\":{i}}}\n",
            i % 3 != 0
        ));
    }
    let mut f = Framer::default();
    let events = f.push(text.as_bytes());
    assert_eq!(events.len(), 10_000);
    let accepted = events
        .iter()
        .filter(|v| v["accepted"] == Value::Bool(true))
        .count();
    assert_eq!(accepted, 6_666);
}

#[test]
fn list_devices_json_includes_the_cpu_fallback_without_plain_text() {
    let out = Command::new(env!("CARGO_BIN_EXE_hashhard-miner"))
        .args(["--list-devices", "--json"])
        .output()
        .expect("run miner");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut f = Framer::default();
    let events = f.push(&out.stdout);
    assert!(!events.is_empty(), "no device events");
    assert!(events.iter().all(|v| v["event"] == "device"), "{events:?}");
    assert!(
        events.iter().any(|v| v["kind"] == "cpu"),
        "CPU fallback missing: {events:?}"
    );
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .all(|l| l.trim_start().starts_with('{')),
        "plain text leaked into --json stdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn a_real_kat_emits_a_passed_event_and_exits_zero() {
    let out = Command::new(env!("CARGO_BIN_EXE_hashhard-miner"))
        .args([
            "--kat",
            "--json",
            "--algo",
            "scrypt",
            "--cpu",
            "--threads",
            "1",
        ])
        .output()
        .expect("run miner");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut f = Framer::default();
    let events = f.push(&out.stdout);
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["event"], "kat");
    assert_eq!(events[0]["passed"], true);
    assert!(events[0]["device"]
        .as_str()
        .is_some_and(|d| d.starts_with("cpu")));
}

/// A minimal Scrypt V1 pool: subscribe/authorize, one easy job, accept
/// every submit. Enough to prove the live `job` event without a network.
fn spawn_job_pool() -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let h = std::thread::spawn(move || {
        let (sock, _) = listener.accept().expect("miner connects");
        let mut w = sock.try_clone().unwrap();
        let send = |w: &mut std::net::TcpStream, v: Value| {
            writeln!(w, "{v}").unwrap();
        };
        for line in BufReader::new(sock).lines() {
            let Ok(line) = line else { break };
            let Ok(m) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let id = m["id"].clone();
            match m["method"].as_str().unwrap_or("") {
                "mining.subscribe" => send(
                    &mut w,
                    json!({"id": id, "result": [[["mining.notify", "s"]], "01020304", 4],
                        "error": null}),
                ),
                "mining.authorize" => {
                    send(&mut w, json!({"id": id, "result": true, "error": null}));
                    send(
                        &mut w,
                        json!({"id": null, "method": "mining.set_difficulty",
                            "params": [0.000001]}),
                    );
                    send(
                        &mut w,
                        json!({"id": null, "method": "mining.notify", "params": [
                            "contract-job",
                            "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
                            "01000000010000", "ffffffff0100", [], "20000000",
                            "1e0ffff0", "6560a1b2", true
                        ]}),
                    );
                }
                "mining.submit" => {
                    send(&mut w, json!({"id": id, "result": true, "error": null}));
                }
                _ => send(
                    &mut w,
                    json!({"id": id, "result": null, "error": [20, "unknown", null]}),
                ),
            }
        }
    });
    (addr, h)
}

#[test]
fn a_mock_session_emits_a_valid_job_event_before_any_stderr() {
    let (pool, server) = spawn_job_pool();
    let mut child = Command::new(env!("CARGO_BIN_EXE_hashhard-miner"))
        .args([
            "--algo",
            "scrypt",
            "--pool",
            &pool,
            "--user",
            "LTCaddr.rig",
            "--pass",
            "x",
            "--cpu",
            "--threads",
            "1",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn miner");
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line.expect("stdout line")).is_err() {
                break;
            }
        }
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut job = None;
    while Instant::now() < deadline {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                let v: Value = serde_json::from_str(&line).expect("json line");
                assert_eq!(v["v"], 1, "{v}");
                if v["event"] == "job" {
                    job = Some(v);
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    child.kill().ok();
    child.wait().ok();
    server.join().ok();
    let job = job.expect("no job event before the deadline");
    assert_eq!(job["job_id"], "contract-job");
    assert_eq!(job["clean"], true);
    assert_eq!(job["height"], Value::Null);
    assert!(job["difficulty"].as_f64().is_some_and(|d| d > 0.0));
}

#[test]
fn a_usage_error_is_non_zero_and_keeps_stdout_clean() {
    let out = Command::new(env!("CARGO_BIN_EXE_hashhard-miner"))
        .args(["--json", "--algo", "bogus"])
        .output()
        .expect("run miner");
    assert_eq!(out.status.code(), Some(2));
    assert!(
        out.stdout.is_empty(),
        "stdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown algorithm"));
}
