//! T3 wiring drill: the real Tauri updater plugin, a local fixture server,
//! a throwaway minisign key, and an install target in the temp directory.
//!
//! The local endpoint is HTTP only because the test build is debug; the
//! production command in `src/lib.rs` refuses a non-HTTPS endpoint, and the
//! app-core tests cover HTTPS-only policy.
#![cfg(target_os = "linux")]

use base64::Engine as _;
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PUBKEY: &str = "RWTdtjdrf3jfRY4WdbtKQCzVmHSWAphADGTNJnHnKxVWMnC97la5ymG7";
// The plugin refuses anything that is not an ELF when installing an AppImage.
const ARTIFACT: &[u8] =
    b"\x7fELF\x02\x01\x01\x00HashHard Miner 0.2.0 updater test artifact, padded past 52 bytes.\n";
const SIGNATURE: &str = "untrusted comment: signature from minisign secret key
RUTdtjdrf3jfRfMZ1G7g6Yg7vntJzJQwrROZkYiNj1p3vbPFnE7eUvmujMI+mi6LEYqeL33UCujVxj0XhW9oFTG75WhGG5tLdAw=
trusted comment: timestamp:1765152000	file:hashhard-miner-app_0.2.0_amd64.AppImage	version:0.2.0
DstuqXvM3hyFqkWlrZ0W+capce+RDDwA1bi4OvGpZIyiOzbOQZRXCTtypk+HTbdWDqevactZoQffNvFHwpyiCw==";
// Signature without a `version:` trusted-comment field (pre-Tauri 2.14).
const SIGNATURE_NO_VERSION: &str = "untrusted comment: signature from minisign secret key
RUTdtjdrf3jfRfMZ1G7g6Yg7vntJzJQwrROZkYiNj1p3vbPFnE7eUvmujMI+mi6LEYqeL33UCujVxj0XhW9oFTG75WhGG5tLdAw=
trusted comment: hashhard-miner-app test update 0.2.0 elf
exHh4vSLNlqKrSYWT5LHXGT7mvNpfGcQiUbumGzWRrHcjHLFjNuBQQQ2J2BIZ5a3n2JUTwrXvcPg0ednJEauBg==";

fn pubkey_b64() -> String {
    base64::engine::general_purpose::STANDARD
        .encode(format!("untrusted comment: test public key\n{PUBKEY}\n"))
}

fn signature_b64() -> String {
    base64::engine::general_purpose::STANDARD.encode(SIGNATURE)
}

fn manifest_with(version: &str, url: &str, signature: &str) -> String {
    json!({
        "version": version,
        "notes": "fixture",
        "pub_date": "2026-12-08T00:00:00Z",
        "platforms": {
            "linux-x86_64": {
                "signature": signature,
                "url": url,
            }
        }
    })
    .to_string()
}

fn manifest(version: &str, url: &str) -> String {
    manifest_with(version, url, &signature_b64())
}

fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "hh-updater-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

/// Serve `requests` requests: `/latest.json` returns `manifest`; any other
/// path returns `artifact`.
fn serve<F>(
    requests: usize,
    make_manifest: F,
    artifact: Vec<u8>,
) -> (String, std::thread::JoinHandle<()>)
where
    F: FnOnce(&str) -> String + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let manifest = make_manifest(&base);
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let h = std::thread::spawn(move || {
        let mut served = 0;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while served < requests && !stop2.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut sock, _)) => {
                    let mut reader = BufReader::new(sock.try_clone().unwrap());
                    let mut request = String::new();
                    let _ = reader.read_line(&mut request);
                    let path = request.split_whitespace().nth(1).unwrap_or("/");
                    loop {
                        let mut header = String::new();
                        match reader.read_line(&mut header) {
                            Ok(0) | Ok(1) | Ok(2) => break,
                            Ok(_) => {}
                            Err(_) => break,
                        }
                    }
                    let (ctype, body) = if path.starts_with("/latest.json") {
                        ("application/json", manifest.as_bytes())
                    } else {
                        ("application/octet-stream", artifact.as_slice())
                    };
                    write!(
                        sock,
                        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    sock.write_all(body).unwrap();
                    served += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() > deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    (format!("{base}/latest.json"), h)
}

fn mock_app() -> tauri::App<tauri::test::MockRuntime> {
    let mut ctx = tauri::test::mock_context(tauri::test::noop_assets());
    ctx.config_mut().plugins.0.insert(
        "updater".to_string(),
        json!({
            "pubkey": "",
            "endpoints": [],
            "allowDowngrades": false,
            "requireSignedVersion": true
        }),
    );
    tauri::test::mock_builder()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .build(ctx)
        .expect("mock tauri app")
}

#[test]
fn plugin_accepts_a_newer_signed_manifest_and_refuses_a_downgrade() {
    let app = mock_app();
    let pubkey = pubkey_b64();

    let (url, server) = serve(
        1,
        |_| manifest("0.2.0", "http://127.0.0.1:1/not-used"),
        ARTIFACT.to_vec(),
    );
    // The manifest's artifact URL is irrelevant for a check.
    let got = tauri::async_runtime::block_on(hashhard_miner_app_lib::updater_flow::check_with(
        app.handle(),
        &url,
        &pubkey,
    ))
    .expect("newer update");
    server.join().unwrap();
    let info = got.expect("available update");
    assert_eq!(info.current_version, "0.1.0");
    assert_eq!(info.version, "0.2.0");

    let (old_url, server) = serve(
        1,
        |_| manifest("0.0.9", "http://127.0.0.1:1/not-used"),
        ARTIFACT.to_vec(),
    );
    let got = tauri::async_runtime::block_on(hashhard_miner_app_lib::updater_flow::check_with(
        app.handle(),
        &old_url,
        &pubkey,
    ))
    .expect("downgrade check");
    server.join().unwrap();
    assert!(got.is_none(), "plugin must refuse a downgrade");
}

#[test]
fn plugin_downloads_verifies_and_installs_the_artifact() {
    let app = mock_app();
    let pubkey = pubkey_b64();
    let (url, server) = serve(
        2, // check, then download the artifact
        |base| manifest("0.2.0", &format!("{base}/artifact")),
        ARTIFACT.to_vec(),
    );

    let target = temp_path("appimage");
    std::fs::write(&target, b"old AppImage").unwrap();
    let installed = tauri::async_runtime::block_on(
        hashhard_miner_app_lib::updater_flow::install_with(app.handle(), &url, &pubkey, &target),
    )
    .expect("install");
    server.join().unwrap();
    assert_eq!(installed, "0.2.0");
    assert_eq!(std::fs::read(&target).unwrap(), ARTIFACT);
    std::fs::remove_file(&target).ok();
}

#[test]
fn plugin_refuses_a_manifest_that_relabels_the_signed_artifact() {
    let app = mock_app();
    let pubkey = pubkey_b64();
    let (url, server) = serve(
        2, // manifest, then the artifact whose signature says 0.2.0
        |base| manifest("0.3.0", &format!("{base}/artifact")),
        ARTIFACT.to_vec(),
    );
    let target = temp_path("relabel");
    std::fs::write(&target, b"old AppImage").unwrap();
    let err = tauri::async_runtime::block_on(hashhard_miner_app_lib::updater_flow::install_with(
        app.handle(),
        &url,
        &pubkey,
        &target,
    ))
    .expect_err("relabelled update");
    server.join().unwrap();
    assert!(
        err.contains("signed for version 0.2.0") && err.contains("announced version 0.3.0"),
        "unexpected error: {err}"
    );
    assert_eq!(std::fs::read(&target).unwrap(), b"old AppImage");
    std::fs::remove_file(&target).ok();
}

#[test]
fn plugin_requires_a_version_in_the_artifact_signature() {
    let app = mock_app();
    let pubkey = pubkey_b64();
    let signature = base64::engine::general_purpose::STANDARD.encode(SIGNATURE_NO_VERSION);
    let (url, server) = serve(
        2,
        move |base| manifest_with("0.2.0", &format!("{base}/artifact"), &signature),
        ARTIFACT.to_vec(),
    );
    let target = temp_path("no-version");
    std::fs::write(&target, b"old AppImage").unwrap();
    let err = tauri::async_runtime::block_on(hashhard_miner_app_lib::updater_flow::install_with(
        app.handle(),
        &url,
        &pubkey,
        &target,
    ))
    .expect_err("unsigned version");
    server.join().unwrap();
    assert!(
        err.contains("does not specify the version"),
        "unexpected error: {err}"
    );
    assert_eq!(std::fs::read(&target).unwrap(), b"old AppImage");
    std::fs::remove_file(&target).ok();
}

#[test]
fn plugin_reports_offline_without_installing_anything() {
    let app = mock_app();
    let pubkey = pubkey_b64();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let err = tauri::async_runtime::block_on(hashhard_miner_app_lib::updater_flow::check_with(
        app.handle(),
        &format!("http://127.0.0.1:{port}/latest.json"),
        &pubkey,
    ))
    .expect_err("offline endpoint");
    assert!(!err.is_empty());
}
