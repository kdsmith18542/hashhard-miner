//! Update policy and signature verification (T3).
//!
//! The app fetches a signed update manifest over HTTPS, refuses a downgrade
//! or a non-HTTPS artifact, and verifies the artifact with the pinned
//! minisign public key before handing it to an installer. This module is
//! deliberately headless so the policy is testable without a network or a
//! GUI. The Tauri shell uses these rules alongside the updater plugin for
//! installation; this module itself never writes to disk or the network.

use base64::Engine as _;
use minisign_verify::{PublicKey, Signature};
use semver::Version;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Platform key used by the Linux package.
pub const LINUX_X86_64: &str = "linux-x86_64";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateManifest {
    pub version: String,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub pub_date: Option<String>,
    pub platforms: BTreeMap<String, PlatformUpdate>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlatformUpdate {
    /// Full minisign signature text (the `.minisig` file contents).
    pub signature: String,
    /// HTTPS URL of the artifact.
    pub url: String,
    /// Optional SHA-256 of the artifact, lowercase hex.
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateCandidate {
    pub current: Version,
    pub version: Version,
    pub url: String,
    pub signature: String,
    pub sha256: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateError {
    /// The manifest could not be fetched. The current version stays usable.
    Offline(String),
    InvalidManifest(String),
    InsecureUrl(String),
    /// Same version or older: never downgrade automatically.
    Downgrade {
        current: String,
        offered: String,
    },
    MissingPlatform(String),
    Signature(String),
    CorruptArtifact(String),
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Offline(e) => write!(f, "update check offline: {e}"),
            Self::InvalidManifest(e) => write!(f, "invalid update manifest: {e}"),
            Self::InsecureUrl(u) => write!(f, "update URL is not HTTPS: {u}"),
            Self::Downgrade { current, offered } => {
                write!(f, "refusing downgrade from {current} to {offered}")
            }
            Self::MissingPlatform(p) => write!(f, "update manifest has no {p} platform"),
            Self::Signature(e) => write!(f, "update signature refused: {e}"),
            Self::CorruptArtifact(e) => write!(f, "update artifact refused: {e}"),
        }
    }
}

impl std::error::Error for UpdateError {}

/// A manifest fetcher. The shell provides an HTTPS implementation; tests
/// provide offline/fixture implementations without touching the network.
pub trait ManifestFetcher {
    fn fetch(&self, url: &str) -> Result<String, String>;
}

/// Validate an updated URL before any network request. Only absolute
/// `https://` URLs with a non-empty host and no embedded credentials are
/// accepted.
pub fn validate_https(url: &str) -> Result<(), UpdateError> {
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| UpdateError::InsecureUrl(url.to_string()))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(UpdateError::InsecureUrl(url.to_string()));
    }
    Ok(())
}

/// Parse a manifest and decide whether it is a valid newer version for
/// `platform`. No artifact is downloaded or installed here.
pub fn parse_manifest(
    json: &str,
    current: &str,
    platform: &str,
) -> Result<UpdateCandidate, UpdateError> {
    let current = Version::parse(current)
        .map_err(|e| UpdateError::InvalidManifest(format!("current version: {e}")))?;
    let manifest: UpdateManifest =
        serde_json::from_str(json).map_err(|e| UpdateError::InvalidManifest(e.to_string()))?;
    let offered = Version::parse(&manifest.version)
        .map_err(|e| UpdateError::InvalidManifest(format!("offered version: {e}")))?;
    if offered <= current {
        return Err(UpdateError::Downgrade {
            current: current.to_string(),
            offered: offered.to_string(),
        });
    }
    let update = manifest
        .platforms
        .get(platform)
        .ok_or_else(|| UpdateError::MissingPlatform(platform.to_string()))?;
    validate_https(&update.url)?;
    if update.signature.trim().is_empty() {
        return Err(UpdateError::Signature("empty signature".to_string()));
    }
    if let Some(sha) = &update.sha256 {
        if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(UpdateError::InvalidManifest(
                "sha256 is not 64 hex characters".to_string(),
            ));
        }
    }
    Ok(UpdateCandidate {
        current,
        version: offered,
        url: update.url.clone(),
        signature: update.signature.clone(),
        sha256: update.sha256.clone(),
        notes: manifest.notes,
    })
}

/// Fetch + parse through the policy, with an explicit offline error.
pub fn check_update(
    fetcher: &dyn ManifestFetcher,
    manifest_url: &str,
    current: &str,
    platform: &str,
) -> Result<UpdateCandidate, UpdateError> {
    validate_https(manifest_url)?;
    let text = fetcher.fetch(manifest_url).map_err(UpdateError::Offline)?;
    parse_manifest(&text, current, platform)
}

/// Verify a downloaded artifact against the manifest's minisign signature
/// (and optional SHA-256). The public key is the app's embedded key.
pub fn verify_artifact(
    bytes: &[u8],
    signature: &str,
    expected_sha256: Option<&str>,
    public_key_b64: &str,
) -> Result<(), UpdateError> {
    if let Some(want) = expected_sha256 {
        let got = sha256_hex(bytes);
        if !got.eq_ignore_ascii_case(want) {
            return Err(UpdateError::CorruptArtifact(
                "SHA-256 does not match the manifest".to_string(),
            ));
        }
    }
    let public_key = decode_public_key(public_key_b64)?;
    let sig = decode_signature(signature)?;
    public_key
        .verify(bytes, &sig, false)
        .map_err(|e| UpdateError::Signature(e.to_string()))
}

/// Accept either the full `minisign.pub` text or the base64-of-full-file
/// form Tauri's updater config uses.
fn decode_public_key(input: &str) -> Result<PublicKey, UpdateError> {
    if input.contains('\n') {
        return PublicKey::decode(input)
            .map_err(|e| UpdateError::Signature(format!("public key: {e}")));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(input.trim())
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok());
    if let Some(text) = decoded.filter(|t| t.contains('\n')) {
        return PublicKey::decode(&text)
            .map_err(|e| UpdateError::Signature(format!("public key: {e}")));
    }
    PublicKey::from_base64(input).map_err(|e| UpdateError::Signature(format!("public key: {e}")))
}

/// Accept full `.minisig` text or the base64-of-full-file form used in the
/// Tauri updater manifest's `signature` field.
fn decode_signature(input: &str) -> Result<Signature, UpdateError> {
    if input.contains('\n') {
        return Signature::decode(input)
            .map_err(|e| UpdateError::Signature(format!("signature: {e}")));
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(input.trim())
        .map_err(|e| UpdateError::Signature(format!("signature base64: {e}")))?;
    let text = String::from_utf8(decoded)
        .map_err(|e| UpdateError::Signature(format!("signature text: {e}")))?;
    Signature::decode(&text).map_err(|e| UpdateError::Signature(format!("signature: {e}")))
}

pub fn verify_artifact_file(
    path: &Path,
    signature: &str,
    expected_sha256: Option<&str>,
    public_key_b64: &str,
) -> Result<(), UpdateError> {
    let bytes = std::fs::read(path)
        .map_err(|e| UpdateError::CorruptArtifact(format!("{}: {e}", path.display())))?;
    verify_artifact(&bytes, signature, expected_sha256, public_key_b64)
}

/// Lowercase SHA-256 hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}
