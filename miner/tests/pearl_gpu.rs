//! Pearl on a real NVIDIA GPU through the CLI (`cuda` build only).
#![cfg(feature = "cuda")]

use std::process::Command;

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn pearl_kat_passes_on_gpu() {
    let out = Command::new(env!("CARGO_BIN_EXE_hashhard-miner"))
        .args(["--kat", "--algo", "pearlhash", "--json"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_str(stdout.lines().next().unwrap()).unwrap();
    assert_eq!(v["event"], "kat");
    assert_eq!(v["passed"], true, "{stdout}");
}
