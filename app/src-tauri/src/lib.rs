//! Tauri shell for HashHard Miner (T2, Linux).
//!
//! The shell owns three things only: the local profile store, the sidecar
//! lifecycle, and a read-only event log. It has no wallet/account code and
//! installs no shell/open/fs plugin; the miner is spawned directly from a
//! resolved path with a validated argv.

use hashhard_miner_app_core::{verify_sidecar, Profile, ProfileStore, SidecarEvent, Supervisor};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{Manager, State};

pub mod updater_flow;

/// Every command exposed to the webview. Keep this list in sync with the
/// `generate_handler!` list below; Tauri commands are not ACL-checked by
/// default, so the app surface stays deliberately small.
pub const COMMANDS: &[&str] = &[
    "list_profiles",
    "save_profile",
    "delete_profile",
    "sidecar_status",
    "start_miner",
    "stop_miner",
    "restart_miner",
    "drain_events",
    "run_tool",
    "export_logs",
    "check_updates",
    "install_update",
];

struct AppState {
    store: ProfileStore,
    supervisor: Mutex<Option<Supervisor>>,
    /// Events not yet collected by the UI.
    pending: Arc<Mutex<VecDeque<Value>>>,
    /// Full session history for export (bounded).
    history: Arc<Mutex<VecDeque<Value>>>,
    /// Resolved sidecar path, and the optional bundle SHA-256 pin. Both can
    /// be filled from the bundle resource directory in `setup`.
    binary: Mutex<Option<PathBuf>>,
    pin: Mutex<Option<String>>,
}

fn lock<T>(m: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, String> {
    m.lock().map_err(|_| "app state is poisoned".to_string())
}

/// Bundled sidecars live under `<prefix>/share/hashhard-miner/bin` in both the
/// `.deb` and AppImage. The resource-dir layout is kept as a fallback.
fn bundled_sidecar_dir(resource_dir: &Path) -> Option<PathBuf> {
    let share = resource_dir
        .parent()
        .and_then(Path::parent)
        .map(|prefix| prefix.join("share/hashhard-miner/bin"));
    share
        .into_iter()
        .chain(std::iter::once(resource_dir.join("bin")))
        .find(|dir| dir.join("hashhard-miner").is_file())
}

fn resolve_binary() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("HASHHARD_MINER_BIN") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if cfg!(debug_assertions) {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/hashhard-miner");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn log_value(event: SidecarEvent) -> Value {
    match event {
        SidecarEvent::Json(v) => v,
        SidecarEvent::Stderr(msg) => json!({"v": 1, "event": "stderr", "msg": msg}),
        SidecarEvent::Protocol(msg) => json!({"v": 1, "event": "protocol", "msg": msg}),
    }
}

fn start_impl(state: &AppState, profile: &Profile, pass: &str) -> Result<u32, String> {
    let binary = lock(&state.binary)?.clone().ok_or_else(|| {
        "miner sidecar not found (set HASHHARD_MINER_BIN or build the workspace)".to_string()
    })?;
    let pin = lock(&state.pin)?.clone();
    let mut slot = lock(&state.supervisor)?;
    if let Some(mut old) = slot.take() {
        old.stop()?;
    }
    let (tx, rx) = mpsc::channel();
    let sup = Supervisor::spawn(&binary, profile, pass, pin.as_deref(), tx)?;
    let pid = sup.pid();
    let pending = Arc::clone(&state.pending);
    let history = Arc::clone(&state.history);
    std::thread::spawn(move || {
        while let Ok(ev) = rx.recv() {
            let v = log_value(ev);
            if let Ok(mut p) = pending.lock() {
                p.push_back(v.clone());
                while p.len() > 20_000 {
                    p.pop_front();
                }
            }
            if let Ok(mut h) = history.lock() {
                h.push_back(v);
                while h.len() > 50_000 {
                    h.pop_front();
                }
            }
        }
    });
    *slot = Some(sup);
    Ok(pid)
}

#[tauri::command]
fn list_profiles(state: State<'_, AppState>) -> Result<Vec<Profile>, String> {
    state.store.load()
}

#[tauri::command]
fn save_profile(state: State<'_, AppState>, profile: Profile) -> Result<Vec<Profile>, String> {
    profile.validate()?;
    let mut profiles = state.store.load()?;
    match profiles.iter_mut().find(|p| p.id == profile.id) {
        Some(slot) => *slot = profile,
        None => profiles.push(profile),
    }
    state.store.save(&profiles)?;
    Ok(profiles)
}

#[tauri::command]
fn delete_profile(state: State<'_, AppState>, id: String) -> Result<Vec<Profile>, String> {
    let mut profiles = state.store.load()?;
    profiles.retain(|p| p.id != id);
    state.store.save(&profiles)?;
    Ok(profiles)
}

#[derive(Serialize)]
struct MinerStatus {
    running: bool,
    pid: Option<u32>,
    binary: Option<String>,
    pinned: bool,
}

#[tauri::command]
fn sidecar_status(state: State<'_, AppState>) -> Result<MinerStatus, String> {
    let mut slot = lock(&state.supervisor)?;
    let running = match slot.as_mut() {
        Some(s) => s.is_running()?,
        None => false,
    };
    let binary = lock(&state.binary)?;
    let pin = lock(&state.pin)?;
    Ok(MinerStatus {
        running,
        pid: slot.as_ref().map(Supervisor::pid),
        binary: binary.as_ref().map(|p| p.display().to_string()),
        pinned: pin.as_ref().is_some_and(|p| !p.is_empty()),
    })
}

#[tauri::command]
fn start_miner(state: State<'_, AppState>, profile: Profile, pass: String) -> Result<u32, String> {
    start_impl(&state, &profile, &pass)
}

#[tauri::command]
fn stop_miner(state: State<'_, AppState>) -> Result<(), String> {
    let mut slot = lock(&state.supervisor)?;
    if let Some(mut sup) = slot.take() {
        sup.stop()?;
    }
    Ok(())
}

#[tauri::command]
fn restart_miner(
    state: State<'_, AppState>,
    profile: Profile,
    pass: String,
) -> Result<u32, String> {
    start_impl(&state, &profile, &pass)
}

#[tauri::command]
fn drain_events(state: State<'_, AppState>) -> Result<Vec<Value>, String> {
    let mut q = lock(&state.pending)?;
    Ok(q.drain(..).collect())
}

#[derive(Serialize)]
struct ToolOutput {
    tool: String,
    status: Option<i32>,
    events: Vec<Value>,
    stderr: String,
}

fn tool_args(profile: &Profile, tool: &str) -> Result<Vec<String>, String> {
    let flag = match tool {
        "kat" => "--kat",
        "bench" => "--bench",
        "devices" => "--list-devices",
        other => return Err(format!("unknown tool '{other}'")),
    };
    // Utility commands ignore the pool/login flags they do not need; using
    // the same builder keeps device/thermal flags identical to mining.
    let mut args = profile.miner_args("", true);
    args.push(flag.to_string());
    Ok(args)
}

#[tauri::command]
async fn run_tool(
    state: State<'_, AppState>,
    profile: Profile,
    tool: String,
) -> Result<ToolOutput, String> {
    let binary = lock(&state.binary)?
        .clone()
        .ok_or_else(|| "miner sidecar not found".to_string())?;
    let pin = lock(&state.pin)?.clone();
    if let Some(pin) = pin.as_deref() {
        verify_sidecar(&binary, pin, None)?;
    }
    let tool_name = tool.clone();
    let args = tool_args(&profile, &tool)?;
    tauri::async_runtime::spawn_blocking(move || {
        let out = Command::new(&binary)
            .args(&args)
            .output()
            .map_err(|e| format!("cannot run {}: {e}", binary.display()))?;
        let events: Vec<Value> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|v| v.get("v").and_then(Value::as_u64) == Some(1))
            .collect();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() && events.is_empty() {
            return Err(format!(
                "{} failed ({}): {stderr}",
                tool_name,
                out.status.code().unwrap_or(-1)
            ));
        }
        Ok(ToolOutput {
            tool: tool_name,
            status: out.status.code(),
            events,
            stderr,
        })
    })
    .await
    .map_err(|e| format!("tool task failed: {e}"))?
}

#[tauri::command]
fn export_logs(state: State<'_, AppState>) -> Result<String, String> {
    let dir = state
        .store
        .path()
        .parent()
        .ok_or_else(|| "profile path has no directory".to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = dir.join(format!("miner-log-{stamp}.jsonl"));
    let history = lock(&state.history)?;
    let mut text = String::new();
    for event in history.iter() {
        text.push_str(&serde_json::to_string(event).map_err(|e| e.to_string())?);
        text.push('\n');
    }
    std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(path.display().to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let store = ProfileStore::new(
        ProfileStore::default_path().unwrap_or_else(|_| PathBuf::from("profiles.json")),
    );
    let state = AppState {
        store,
        supervisor: Mutex::new(None),
        pending: Arc::new(Mutex::new(VecDeque::new())),
        history: Arc::new(Mutex::new(VecDeque::new())),
        binary: Mutex::new(resolve_binary()),
        pin: Mutex::new(
            std::env::var("HASHHARD_MINER_SHA256")
                .ok()
                .filter(|s| !s.is_empty()),
        ),
    };
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(state)
        .on_window_event(|window, event| {
            if matches!(event, tauri::WindowEvent::CloseRequested { .. }) {
                let state = window.app_handle().state::<AppState>();
                if let Ok(mut slot) = state.supervisor.lock() {
                    if let Some(mut sup) = slot.take() {
                        let _ = sup.stop();
                    }
                };
            }
        })
        .setup(|app| {
            // Bundled layout: <prefix>/share/hashhard-miner/bin/{hashhard-miner,
            // sidecar-manifest.json}. Keep the old resource-dir/bin fallback.
            if let Ok(res) = app.path().resource_dir() {
                if let Some(dir) = bundled_sidecar_dir(&res) {
                    let state = app.state::<AppState>();
                    let sidecar = dir.join("hashhard-miner");
                    let mut slot = state
                        .binary
                        .lock()
                        .map_err(|_| "app state is poisoned".to_string())?;
                    if slot.is_none() {
                        *slot = Some(sidecar);
                    }
                    drop(slot);

                    let manifest = dir.join("sidecar-manifest.json");
                    // A dev override points at a different binary than the
                    // bundle manifest pins; do not apply the bundle pin to it.
                    let env_override = std::env::var_os("HASHHARD_MINER_BIN").is_some();
                    if !env_override {
                        if let Ok(text) = std::fs::read_to_string(&manifest) {
                            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                                if let Some(hash) = v["gpu"]["sha256"].as_str() {
                                    let mut pin = state
                                        .pin
                                        .lock()
                                        .map_err(|_| "app state is poisoned".to_string())?;
                                    if pin.is_none() {
                                        *pin = Some(hash.to_string());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            list_profiles,
            save_profile,
            delete_profile,
            sidecar_status,
            start_miner,
            stop_miner,
            restart_miner,
            drain_events,
            run_tool,
            export_logs,
            check_updates,
            install_update,
        ])
        .build(tauri::generate_context!())
        .expect("error while building the HashHard Miner app");
    app.run(|app_handle, event| {
        if matches!(event, tauri::RunEvent::Exit) {
            let state = app_handle.state::<AppState>();
            if let Ok(mut slot) = state.supervisor.lock() {
                if let Some(mut sup) = slot.take() {
                    let _ = sup.stop();
                }
            };
        }
    });
}

/// Runtime environment override first, then a value baked in at release-build
/// time. Release builds pass these to `cargo build`; desktop launchers have no
/// environment of their own.
fn update_setting(name: &str, baked: Option<&'static str>) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            baked
                .filter(|s| !s.trim().is_empty())
                .map(ToString::to_string)
        })
}

/// The Tauri plugin expects base64 of the whole minisign public-key file.
/// Accept the raw file text too, so a release build can pass either form.
fn normalize_pubkey(pubkey: String) -> String {
    use base64::Engine as _;
    if pubkey.contains('\n') {
        base64::engine::general_purpose::STANDARD.encode(pubkey.as_bytes())
    } else {
        pubkey
    }
}

fn update_settings() -> Result<(String, String), String> {
    let endpoint = update_setting(
        "HASHHARD_UPDATE_ENDPOINT",
        option_env!("HASHHARD_UPDATE_ENDPOINT"),
    )
    .ok_or_else(|| "updates are not configured (HASHHARD_UPDATE_ENDPOINT)".to_string())?;
    hashhard_miner_app_core::updater::validate_https(&endpoint).map_err(|e| e.to_string())?;
    let pubkey = update_setting(
        "HASHHARD_UPDATER_PUBKEY",
        option_env!("HASHHARD_UPDATER_PUBKEY"),
    )
    .ok_or_else(|| "updates are not configured (HASHHARD_UPDATER_PUBKEY)".to_string())?;
    Ok((endpoint, normalize_pubkey(pubkey)))
}

#[tauri::command]
async fn check_updates(app: tauri::AppHandle) -> Result<Option<updater_flow::UpdateInfo>, String> {
    let (endpoint, pubkey) = update_settings()?;
    updater_flow::check_with(&app, &endpoint, &pubkey).await
}

#[tauri::command]
async fn install_update(app: tauri::AppHandle) -> Result<String, String> {
    let (endpoint, pubkey) = update_settings()?;
    updater_flow::install_default(&app, &endpoint, &pubkey).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Profile {
        Profile::new(
            "p1",
            "Test",
            "scrypt",
            vec!["127.0.0.1:3345".into()],
            "LTCaddr.rig",
        )
    }

    #[test]
    fn command_surface_has_no_duplicates() {
        let mut seen = std::collections::HashSet::new();
        for c in COMMANDS {
            assert!(seen.insert(*c), "duplicate command {c}");
        }
        assert_eq!(seen.len(), 12);
    }

    #[test]
    fn sidecar_dir_prefers_the_share_layout() {
        let base = std::env::temp_dir().join(format!("hh-sidecar-dir-{}", std::process::id()));
        let res = base.join("usr/lib/HashHard Miner");
        let share = base.join("usr/share/hashhard-miner/bin");
        std::fs::create_dir_all(&res).unwrap();
        std::fs::create_dir_all(&share).unwrap();
        assert_eq!(bundled_sidecar_dir(&res), None);

        std::fs::write(share.join("hashhard-miner"), b"share").unwrap();
        assert_eq!(bundled_sidecar_dir(&res).as_deref(), Some(share.as_path()));

        std::fs::create_dir_all(res.join("bin")).unwrap();
        std::fs::write(res.join("bin/hashhard-miner"), b"resource").unwrap();
        assert_eq!(bundled_sidecar_dir(&res).as_deref(), Some(share.as_path()));

        std::fs::remove_file(share.join("hashhard-miner")).unwrap();
        assert_eq!(
            bundled_sidecar_dir(&res).as_deref(),
            Some(res.join("bin").as_path())
        );
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn raw_minisign_public_keys_are_base64_wrapped_for_the_plugin() {
        use base64::Engine as _;
        let raw = "untrusted comment: test public key\nRWQtestkeymaterial\n";
        let wrapped = normalize_pubkey(raw.to_string());
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(&wrapped)
                .unwrap(),
            raw.as_bytes()
        );
        assert_eq!(normalize_pubkey("YWJj".to_string()), "YWJj");
    }

    #[test]
    fn tool_args_carry_the_profile_and_json_flag() {
        let mut p = profile();
        p.cpu = true;
        p.gpu = true;
        p.devices = vec!["0".into()];
        let args = tool_args(&p, "kat").unwrap();
        assert!(args.windows(2).any(|w| w == ["--algo", "scrypt"]));
        assert!(args.windows(2).any(|w| w == ["--user", "LTCaddr.rig"]));
        assert!(args.contains(&"--json".to_string()));
        assert!(args.contains(&"--kat".to_string()));
        assert!(args.windows(2).any(|w| w == ["--device", "0"]));
        assert!(tool_args(&p, "nope").is_err());
    }
}
