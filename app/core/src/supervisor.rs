//! Sidecar process supervisor for the miner CLI.
//!
//! The app never uses a shell plugin: it spawns the one resolved miner
//! binary with an argv built from a validated profile. On Linux the child
//! gets `PR_SET_PDEATHSIG(SIGTERM)`, so a hard app crash does not leave an
//! orphan miner; a normal stop asks for SIGTERM and escalates to SIGKILL
//! after a short grace period.

use crate::profile::Profile;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// One line from the sidecar.
#[derive(Debug, Clone, PartialEq)]
pub enum SidecarEvent {
    /// A valid v1 JSON object on stdout.
    Json(Value),
    /// A human diagnostic line on stderr (never drives the UI state).
    Stderr(String),
    /// A stdout line that was not valid v1 JSON. A consumer may show it as
    /// a protocol incident but must not treat it as an event.
    Protocol(String),
}

impl SidecarEvent {
    #[must_use]
    pub fn json_event(&self) -> Option<&str> {
        self.as_json()?.get("event")?.as_str()
    }

    #[must_use]
    pub fn as_json(&self) -> Option<&Value> {
        match self {
            Self::Json(v) => Some(v),
            _ => None,
        }
    }
}

/// A running miner sidecar.
pub struct Supervisor {
    child: Child,
    pid: u32,
    binary: PathBuf,
    stdout: Option<JoinHandle<()>>,
    stderr: Option<JoinHandle<()>>,
    /// Keeps the spawning thread alive while this supervisor exists (see
    /// `spawn`); dropping it lets that thread exit.
    _spawner: Sender<()>,
}

impl Supervisor {
    /// Spawn `binary` with a validated profile. `expected_sha256` is an
    /// optional bundle pin; when present a mismatch refuses before spawn.
    /// `pass` is the runtime pool login parameter and is never persisted.
    pub fn spawn(
        binary: &Path,
        profile: &Profile,
        pass: &str,
        expected_sha256: Option<&str>,
        tx: Sender<SidecarEvent>,
    ) -> Result<Self, String> {
        profile.validate()?;
        if !binary.is_file() {
            return Err(format!("miner sidecar not found: {}", binary.display()));
        }
        if let Some(expected) = expected_sha256.filter(|s| !s.is_empty()) {
            verify_sidecar(binary, expected, None)?;
        }
        let mut cmd = Command::new(binary);
        cmd.args(profile.miner_args(pass, true))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Linux-only ticket; the pre-exec hook is async-signal-safe.
            unsafe {
                cmd.pre_exec(|| {
                    // SIGKILL, not SIGTERM: the miner installs a Ctrl-C
                    // handler that can keep it alive while it unwinds. If
                    // the app dies, the kernel must reap the sidecar even
                    // when no Rust destructor gets to run.
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    if libc::getppid() == 1 {
                        libc::_exit(1);
                    }
                    // Own process group: stop() can take down any helper
                    // the sidecar starts, not only the direct child.
                    if libc::setsid() == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        // PR_SET_PDEATHSIG fires when the *thread* that forked the child
        // exits, not the process. Callers spawn from short-lived workers
        // (Tauri's blocking pool reaps idle threads after ~10 s), so fork
        // from a dedicated thread that lives exactly as long as this
        // supervisor: the miner still dies with the app, never with a worker.
        let (child_tx, child_rx) = std::sync::mpsc::channel();
        let (spawner, keep) = std::sync::mpsc::channel::<()>();
        std::thread::Builder::new()
            .name("sidecar-spawner".into())
            .spawn(move || {
                let _ = child_tx.send(cmd.spawn());
                // Returns once the supervisor (the only sender) is dropped.
                let _ = keep.recv();
            })
            .map_err(|e| format!("cannot start spawner thread: {e}"))?;
        let mut child = child_rx
            .recv()
            .map_err(|_| "spawner thread exited".to_string())?
            .map_err(|e| format!("cannot start {}: {e}", binary.display()))?;
        let pid = child.id();
        let stdout = child.stdout.take().map(|r| {
            let tx = tx.clone();
            std::thread::spawn(move || pump(r, tx, false))
        });
        let stderr = child.stderr.take().map(|r| {
            let tx = tx.clone();
            std::thread::spawn(move || pump(r, tx, true))
        });
        Ok(Self {
            child,
            pid,
            binary: binary.to_path_buf(),
            stdout,
            stderr,
            _spawner: spawner,
        })
    }

    #[must_use]
    pub fn pid(&self) -> u32 {
        self.pid
    }

    #[must_use]
    pub fn binary(&self) -> &Path {
        &self.binary
    }

    /// `true` while the child has not exited. This also reaps an exited
    /// child, so the app can show "stopped/exited" without a waiter thread.
    pub fn is_running(&mut self) -> Result<bool, String> {
        Ok(self
            .child
            .try_wait()
            .map_err(|e| format!("cannot poll sidecar: {e}"))?
            .is_none())
    }

    /// Stop the child: SIGTERM, up to three seconds, then SIGKILL. Reader
    /// threads are joined after the pipes close, for at most about a second.
    pub fn stop(&mut self) -> Result<(), String> {
        if self.child.try_wait().map_err(|e| e.to_string())?.is_some() {
            self.join_readers();
            return Ok(());
        }
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.pid as i32), libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match self.child.try_wait().map_err(|e| e.to_string())? {
                Some(_) => break,
                None if Instant::now() >= deadline => {
                    #[cfg(unix)]
                    unsafe {
                        libc::kill(-(self.pid as i32), libc::SIGKILL);
                    }
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        }
        self.join_readers();
        Ok(())
    }

    /// Join the pipe readers, waiting at most about a second in total. A
    /// detached descendant can hold the pipes open after the sidecar is
    /// gone; its readers are then left to finish on their own (they end at
    /// EOF or when the event channel closes) instead of blocking stop.
    fn join_readers(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(1);
        for h in [self.stdout.take(), self.stderr.take()]
            .into_iter()
            .flatten()
        {
            while !h.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            if h.is_finished() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn pump<R: Read>(reader: R, tx: Sender<SidecarEvent>, stderr: bool) {
    let mut reader = BufReader::new(reader);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                while matches!(buf.last(), Some(b'\n' | b'\r')) {
                    buf.pop();
                }
                let text = String::from_utf8_lossy(&buf).to_string();
                if text.is_empty() {
                    continue;
                }
                let event = if stderr {
                    SidecarEvent::Stderr(text)
                } else {
                    match serde_json::from_str::<Value>(&text) {
                        Ok(v)
                            if v.get("v").and_then(Value::as_u64) == Some(1)
                                && v.get("event").and_then(Value::as_str).is_some() =>
                        {
                            SidecarEvent::Json(v)
                        }
                        _ => SidecarEvent::Protocol(text),
                    }
                };
                if tx.send(event).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

/// SHA-256 of a sidecar file, lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f =
        std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Refuse a sidecar whose SHA-256 does not match the bundle pin. A version
/// check is optional and runs `binary --version`, requiring the exact token.
pub fn verify_sidecar(
    path: &Path,
    expected_sha256: &str,
    expected_version: Option<&str>,
) -> Result<(), String> {
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("sidecar pin is not a 64-hex SHA-256".to_string());
    }
    let got = sha256_file(path)?;
    if got != expected {
        return Err(format!(
            "sidecar SHA-256 mismatch: {} has {got}, bundle expects {expected}",
            path.display()
        ));
    }
    if let Some(want) = expected_version {
        let out = Command::new(path)
            .arg("--version")
            .output()
            .map_err(|e| format!("cannot run {} --version: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || !text.split_whitespace().any(|t| t == want) {
            return Err(format!(
                "sidecar version mismatch: expected {want}, got {}",
                text.trim()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Profile;

    fn profile() -> Profile {
        Profile::new(
            "mock",
            "Mock pool",
            "scrypt",
            vec!["127.0.0.1:1".into()],
            "LTCaddr.rig",
        )
    }

    #[cfg(unix)]
    fn script(dir: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir).unwrap();
        let p = dir.join("fake-sidecar.sh");
        std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
        // Avoid a rare ETXTBSY race between closing the just-written test
        // script and exec'ing it.
        std::thread::sleep(Duration::from_millis(10));
        p
    }

    /// The app spawns from a short-lived worker thread (Tauri's blocking
    /// pool reaps idle threads). PR_SET_PDEATHSIG fires when the *spawning
    /// thread* exits, so the miner must outlive the thread that started it.
    #[cfg(unix)]
    #[test]
    fn child_outlives_the_thread_that_spawned_it() {
        let dir = std::env::temp_dir().join(format!("hh-app-pdeath-{}", std::process::id()));
        let bin = script(&dir, "sleep 30");
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut sup =
            std::thread::spawn(move || Supervisor::spawn(&bin, &profile(), "", None, tx).unwrap())
                .join()
                .unwrap();
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            sup.is_running().unwrap(),
            "sidecar died with its spawning thread"
        );
        sup.stop().unwrap();
        assert!(!sup.is_running().unwrap());
    }

    #[test]
    fn sha256_and_sidecar_pin() {
        let dir = std::env::temp_dir().join(format!(
            "hh-app-sha-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bin");
        std::fs::write(&p, b"abc").unwrap();
        let hash = sha256_file(&p).unwrap();
        assert_eq!(
            hash,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(verify_sidecar(&p, &hash, None), Ok(()));
        assert!(verify_sidecar(&p, &"0".repeat(64), None)
            .unwrap_err()
            .contains("mismatch"));
        assert!(verify_sidecar(&p, "not-a-hash", None).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn a_child_is_stopped_and_reaped() {
        let dir = std::env::temp_dir().join(format!(
            "hh-app-stop-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let bin = script(&dir, "exec sleep 60");
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut sup = Supervisor::spawn(&bin, &profile(), "x", None, tx).unwrap();
        assert!(sup.is_running().unwrap());
        sup.stop().unwrap();
        assert!(!sup.is_running().unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn stop_does_not_hang_on_a_detached_grandchild_holding_the_pipes() {
        let dir = std::env::temp_dir().join(format!(
            "hh-app-detach-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pidfile = dir.join("grandchild.pid");
        // The sidecar leaves its own session (out of reach of the group
        // kill) while still holding stdout/stderr, then exits.
        let bin = script(
            &dir,
            &format!(
                "setsid sh -c 'echo $$ > {}; exec sleep 30' &\nsleep 0.2",
                pidfile.display()
            ),
        );
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut sup = Supervisor::spawn(&bin, &profile(), "x", None, tx).unwrap();
        std::thread::sleep(Duration::from_millis(600));
        let t = Instant::now();
        sup.stop().unwrap();
        let took = t.elapsed();
        if let Ok(pid) = std::fs::read_to_string(&pidfile) {
            if let Ok(pid) = pid.trim().parse::<i32>() {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
        assert!(took < Duration::from_secs(3), "stop blocked for {took:?}");
    }

    #[cfg(unix)]
    #[test]
    fn split_json_and_stderr_are_classified() {
        let dir = std::env::temp_dir().join(format!(
            "hh-app-lines-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let body = concat!(
            "printf '%s\\n' '{\"v\":1,\"event\":\"info\",\"msg\":\"hello\"}'\n",
            "printf '%s\\n' 'not json' >&2\n",
            "exec sleep 60\n"
        );
        let bin = script(&dir, body);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut sup = Supervisor::spawn(&bin, &profile(), "x", None, tx).unwrap();
        let mut saw_json = false;
        let mut saw_stderr = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && !(saw_json && saw_stderr) {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(SidecarEvent::Json(v)) => {
                    assert_eq!(v["event"], "info");
                    saw_json = true;
                }
                Ok(SidecarEvent::Stderr(s)) => {
                    assert_eq!(s, "not json");
                    saw_stderr = true;
                }
                Ok(_) | Err(_) => {}
            }
        }
        assert!(saw_json && saw_stderr);
        sup.stop().unwrap();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bad_profiles_refuse_before_spawning() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut p = profile();
        p.algo = "bogus".into();
        let e = match Supervisor::spawn(Path::new("/bin/true"), &p, "x", None, tx) {
            Err(e) => e,
            Ok(_) => panic!("a bad profile must not spawn"),
        };
        assert!(e.contains("algo"), "{e}");
    }
}
