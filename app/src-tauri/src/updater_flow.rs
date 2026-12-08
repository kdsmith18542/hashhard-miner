//! Thin bridge from the Tauri updater plugin to the tested app-core policy.
//!
//! Production endpoints are HTTPS-only (checked in `update_settings`), and an
//! HTTPS manifest may only send the artifact download to an HTTPS URL
//! ([`download_url_allowed`], checked before any download). The plugin's own
//! config also has `allowDowngrades = false`. Tests can point the same
//! builder at a local fixture server with a temp executable path.

use serde::Serialize;
use std::path::Path;
use tauri::{AppHandle, Runtime, Url};
use tauri_plugin_updater::UpdaterExt;

#[derive(Debug, Clone, Serialize)]
pub struct UpdateInfo {
    pub current_version: String,
    pub version: String,
    pub notes: Option<String>,
}

fn builder<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
    executable: Option<&Path>,
) -> Result<tauri_plugin_updater::Updater, String> {
    let url = Url::parse(endpoint).map_err(|e| format!("update endpoint: {e}"))?;
    let mut b = app
        .updater_builder()
        .endpoints(vec![url])
        .map_err(|e| format!("update endpoint: {e}"))?
        .pubkey(pubkey);
    if let Some(path) = executable {
        b = b.executable_path(path);
    }
    b.build().map_err(|e| format!("updater: {e}"))
}

pub async fn check_with<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
) -> Result<Option<UpdateInfo>, String> {
    let updater = builder(app, endpoint, pubkey, None)?;
    let update = updater.check().await.map_err(|e| e.to_string())?;
    Ok(update.map(|u| UpdateInfo {
        current_version: u.current_version,
        version: u.version,
        notes: u.body,
    }))
}

/// The artifact URL a manifest names must be as secure as the manifest's
/// own endpoint: an HTTPS endpoint (every production one) may only point
/// the download at a clean HTTPS URL (app-core `validate_https`). Plain
/// HTTP is left only to an HTTP endpoint, i.e. local test fixtures.
pub fn download_url_allowed(endpoint: &str, download: &str) -> Result<(), String> {
    if endpoint.starts_with("https://") {
        hashhard_miner_app_core::updater::validate_https(download)
            .map_err(|e| format!("update download refused: {e}"))?;
    }
    Ok(())
}

async fn install<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
    executable: Option<&Path>,
) -> Result<String, String> {
    let updater = builder(app, endpoint, pubkey, executable)?;
    let update = updater
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no newer update".to_string())?;
    download_url_allowed(endpoint, update.download_url.as_str())?;
    let version = update.version.clone();
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|e| format!("install: {e}"))?;
    Ok(version)
}

pub async fn install_with<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
    executable: &Path,
) -> Result<String, String> {
    install(app, endpoint, pubkey, Some(executable)).await
}

/// Production install: the plugin uses the current AppImage path.
pub async fn install_default<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
) -> Result<String, String> {
    install(app, endpoint, pubkey, None).await
}

#[cfg(test)]
mod tests {
    use super::download_url_allowed;

    #[test]
    fn an_https_manifest_may_not_send_the_download_anywhere_but_https() {
        let ep = "https://hashhard.cc/miner/latest.json";
        assert!(download_url_allowed(ep, "https://hashhard.cc/miner/a.AppImage").is_ok());
        assert!(download_url_allowed(ep, "http://hashhard.cc/miner/a.AppImage").is_err());
        assert!(download_url_allowed(ep, "https://user@evil.example/a").is_err());
        assert!(download_url_allowed(ep, "file:///tmp/a.AppImage").is_err());
        // Local test fixtures serve both over plain loopback HTTP.
        assert!(download_url_allowed("http://127.0.0.1:9/m.json", "http://127.0.0.1:9/a").is_ok());
    }
}
