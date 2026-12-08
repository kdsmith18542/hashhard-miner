//! T3 updater policy tests with a throwaway minisign test key. The secret
//! key is not in the repository; only its public key and one signature are
//! fixtures.

use hashhard_miner_app_core::updater::{
    check_update, parse_manifest, validate_https, verify_artifact, ManifestFetcher, UpdateError,
    LINUX_X86_64,
};
use serde_json::json;

const PUBKEY: &str = "RWTdtjdrf3jfRY4WdbtKQCzVmHSWAphADGTNJnHnKxVWMnC97la5ymG7";
const ARTIFACT: &[u8] = b"fake HashHard Miner update artifact 0.2.0\n";
const SHA256: &str = "916ba0d5c76bf7038280d19baabef1be7b22d927fe81638368e7846547ce5f49";
const SIGNATURE: &str = "untrusted comment: signature from minisign secret key
RUTdtjdrf3jfRZEVVRLYuFfhP7/TLazbjh16jI3x4minTqezV1t5MHOE//9QPbkCyVdIvuxCQdXio7STgB9cGtNQ+S5RwLj5AgM=
trusted comment: hashhard-miner-app test update 0.2.0
KboKx/sE++U2YYfKlWY3L9gxzn0bx9sGGLBPqGHsiub3N+kuHvjjyuWsHNIU5mW+lPxpe0q8TQV9PHmYYzqqDg==";

fn manifest(version: &str, url: &str, signature: &str, sha: Option<&str>) -> String {
    let platform = json!({
        "signature": signature,
        "url": url,
        "sha256": sha,
    });
    json!({
        "version": version,
        "notes": "test update",
        "pub_date": "2026-12-08T00:00:00Z",
        "platforms": { LINUX_X86_64: platform }
    })
    .to_string()
}

#[test]
fn a_newer_https_manifest_is_accepted_and_the_test_signature_verifies() {
    let text = manifest(
        "0.2.0",
        "https://updates.hashhard.cc/hashhard-miner-app_0.2.0_amd64.AppImage",
        SIGNATURE,
        Some(SHA256),
    );
    let c = parse_manifest(&text, "0.1.0", LINUX_X86_64).expect("manifest");
    assert_eq!(c.current.to_string(), "0.1.0");
    assert_eq!(c.version.to_string(), "0.2.0");
    assert_eq!(c.sha256.as_deref(), Some(SHA256));
    verify_artifact(ARTIFACT, &c.signature, c.sha256.as_deref(), PUBKEY).expect("signature");
}

#[test]
fn tauri_style_base64_signed_fields_are_accepted() {
    use base64::Engine as _;
    let pubkey_text = format!("untrusted comment: test public key\n{PUBKEY}\n");
    let key_b64 = base64::engine::general_purpose::STANDARD.encode(pubkey_text);
    let sig_b64 = base64::engine::general_purpose::STANDARD.encode(SIGNATURE);
    verify_artifact(ARTIFACT, &sig_b64, Some(SHA256), &key_b64).expect("tauri-format signature");
}

#[test]
fn same_version_and_a_downgrade_are_refused() {
    for (current, offered) in [("0.1.0", "0.1.0"), ("0.2.0", "0.1.9")] {
        let text = manifest(
            offered,
            "https://updates.hashhard.cc/update",
            SIGNATURE,
            None,
        );
        match parse_manifest(&text, current, LINUX_X86_64) {
            Err(UpdateError::Downgrade {
                current: c,
                offered: o,
            }) => {
                assert_eq!((c.as_str(), o.as_str()), (current, offered));
            }
            other => panic!("expected downgrade refusal, got {other:?}"),
        }
    }
}

#[test]
fn insecure_urls_and_missing_platforms_are_refused() {
    let http = manifest(
        "0.2.0",
        "http://updates.hashhard.cc/update",
        SIGNATURE,
        None,
    );
    assert!(matches!(
        parse_manifest(&http, "0.1.0", LINUX_X86_64),
        Err(UpdateError::InsecureUrl(_))
    ));
    let credentials = manifest(
        "0.2.0",
        "https://user:pass@updates.hashhard.cc/update",
        SIGNATURE,
        None,
    );
    assert!(matches!(
        parse_manifest(&credentials, "0.1.0", LINUX_X86_64),
        Err(UpdateError::InsecureUrl(_))
    ));
    let missing = manifest(
        "0.2.0",
        "https://updates.hashhard.cc/update",
        SIGNATURE,
        None,
    );
    assert!(matches!(
        parse_manifest(&missing, "0.1.0", "windows-x86_64"),
        Err(UpdateError::MissingPlatform(_))
    ));
    assert!(validate_https("https://updates.hashhard.cc/x").is_ok());
    assert!(validate_https("http://updates.hashhard.cc/x").is_err());
    assert!(validate_https("https://").is_err());
}

#[test]
fn tampered_artifacts_and_wrong_hashes_are_refused() {
    let mut tampered = ARTIFACT.to_vec();
    tampered[0] ^= 1;
    assert!(matches!(
        verify_artifact(&tampered, SIGNATURE, Some(SHA256), PUBKEY),
        Err(UpdateError::CorruptArtifact(_))
    ));
    assert!(matches!(
        verify_artifact(ARTIFACT, SIGNATURE, Some(&"0".repeat(64)), PUBKEY),
        Err(UpdateError::CorruptArtifact(_))
    ));
    let wrong = SIGNATURE.replacen("KboK", "AAAA", 1);
    assert!(matches!(
        verify_artifact(ARTIFACT, &wrong, None, PUBKEY),
        Err(UpdateError::Signature(_))
    ));
}

struct Offline;
impl ManifestFetcher for Offline {
    fn fetch(&self, _url: &str) -> Result<String, String> {
        Err("network is down".to_string())
    }
}

struct Fixture(String);
impl ManifestFetcher for Fixture {
    fn fetch(&self, _url: &str) -> Result<String, String> {
        Ok(self.0.clone())
    }
}

#[test]
fn offline_keeps_the_current_version_and_a_fixture_fetches_normally() {
    let err = check_update(
        &Offline,
        "https://updates.hashhard.cc/latest.json",
        "0.1.0",
        LINUX_X86_64,
    )
    .unwrap_err();
    match err {
        UpdateError::Offline(e) => assert!(e.contains("network"), "{e}"),
        other => panic!("expected offline error, got {other:?}"),
    }
    let good = manifest(
        "0.2.0",
        "https://updates.hashhard.cc/hashhard-miner-app_0.2.0_amd64.AppImage",
        SIGNATURE,
        Some(SHA256),
    );
    let c = check_update(
        &Fixture(good),
        "https://updates.hashhard.cc/latest.json",
        "0.1.0",
        LINUX_X86_64,
    )
    .expect("fixture update");
    assert_eq!(c.version.to_string(), "0.2.0");
}
