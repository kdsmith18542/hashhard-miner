//! Thin bridge from the Tauri updater plugin to the tested app-core policy.
//!
//! Production endpoints are HTTPS-only; the plugin's own config also has
//! `allowDowngrades = false`. Tests can point the same builder at a local
//! fixture server with a temp executable path.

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

pub async fn install_with<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
    executable: &Path,
) -> Result<String, String> {
    let updater = builder(app, endpoint, pubkey, Some(executable))?;
    let update = updater
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no newer update".to_string())?;
    let version = update.version.clone();
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|e| format!("install: {e}"))?;
    Ok(version)
}

/// Production install: the plugin uses the current AppImage path.
pub async fn install_default<R: Runtime>(
    app: &AppHandle<R>,
    endpoint: &str,
    pubkey: &str,
) -> Result<String, String> {
    let updater = builder(app, endpoint, pubkey, None)?;
    let update = updater
        .check()
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "no newer update".to_string())?;
    let version = update.version.clone();
    update
        .download_and_install(|_, _| {}, || {})
        .await
        .map_err(|e| format!("install: {e}"))?;
    Ok(version)
}
