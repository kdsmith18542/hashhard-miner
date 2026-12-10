//! One-shot Pearl plain-dialect pool for capturing a real miner's proof
//! (plan Task 0). Listens on 127.0.0.1:3399, sends one easy job on the
//! regtest h1 header, writes the first submitted `plain_proof` to
//! `miner/tests/data/pearl-ozm-proof.b64`, and exits.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

const HEADER: &str = include_str!("../tests/data/header-regtest-h1-76.hex");

fn main() {
    // Compact 0x207fffff: mantissa 7fffff at exponent 0x20 (big-endian).
    let target = format!("7fffff{}", "00".repeat(29));
    let out = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/pearl-ozm-proof.b64"
    );
    let listener = TcpListener::bind("127.0.0.1:3399").expect("bind 3399");
    eprintln!("listening on 127.0.0.1:3399");
    let (stream, peer) = listener.accept().expect("accept");
    eprintln!("miner connected from {peer}");
    let mut w = stream.try_clone().expect("clone");
    let mut r = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line).expect("read") == 0 {
            eprintln!("miner disconnected");
            return;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("bad line ({e}): {}", &line[..line.len().min(200)]);
                continue;
            }
        };
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        eprintln!("<- {method} {}", line[..line.len().min(300)].trim_end());
        match method {
            "mining.subscribe" => {
                writeln!(w, "{}", json!({"id": id, "result": [[["mining.notify", "00000000"]], "00000000", 4], "error": null})).unwrap();
            }
            "mining.authorize" => {
                writeln!(w, "{}", json!({"id": id, "result": true, "error": null})).unwrap();
                writeln!(
                    w,
                    "{}",
                    json!({"id": null, "method": "mining.notify", "params": {
                    "header": HEADER.trim(), "height": 1, "job_id": "cap", "target": target}})
                )
                .unwrap();
            }
            "mining.submit" => {
                let proof = msg["params"]["plain_proof"].as_str().unwrap_or("");
                std::fs::write(out, proof).expect("write proof");
                eprintln!("captured {} base64 chars to {out}", proof.len());
                writeln!(w, "{}", json!({"id": id, "result": true, "error": null})).unwrap();
                return;
            }
            _ => {
                writeln!(w, "{}", json!({"id": id, "result": true, "error": null})).unwrap();
            }
        }
    }
}
