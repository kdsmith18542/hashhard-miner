//! Local-only profile store, schema v1.
//!
//! A profile holds *public* miner settings only: pool addresses, the login
//! address/rig string, algorithm and device/thermal flags. The pool
//! password/invite token is deliberately absent: it is supplied at start
//! time and never persisted. `#[serde(deny_unknown_fields)]` makes a
//! hand-edited file with a `pass`, `key` or `secret` field fail closed
//! instead of silently keeping it.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The only profile schema this build understands.
pub const SCHEMA: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema: u32,
    pub id: String,
    pub name: String,
    /// `scrypt` or `luckyhash`.
    pub algo: String,
    /// `[stratum+ssl://]host:port`, tried in order.
    pub pools: Vec<String>,
    /// Payout address/login string (`ADDR[.rig]` or the merged pair).
    pub user: String,
    pub cpu: bool,
    pub gpu: bool,
    pub threads: Option<usize>,
    pub devices: Vec<String>,
    pub max_temp: Option<i32>,
    pub lookup_gap: Option<usize>,
    pub gpu_threads: Option<usize>,
    pub gpu_batch: Option<usize>,
}

impl Profile {
    /// Schema-v1 defaults for a new profile. The caller supplies the id,
    /// name, algorithm, pools and login.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        algo: impl Into<String>,
        pools: Vec<String>,
        user: impl Into<String>,
    ) -> Self {
        Self {
            schema: SCHEMA,
            id: id.into(),
            name: name.into(),
            algo: algo.into(),
            pools,
            user: user.into(),
            cpu: true,
            gpu: false,
            threads: None,
            devices: Vec::new(),
            max_temp: None,
            lookup_gap: None,
            gpu_threads: None,
            gpu_batch: None,
        }
    }

    /// Fail closed on anything that would become a bad argv or a secret.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA {
            return Err(format!(
                "profile '{}' has schema {}, this app understands {}",
                self.name, self.schema, SCHEMA
            ));
        }
        if self.id.is_empty()
            || self.id.len() > 128
            || !self
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        {
            return Err("profile id must be 1-128 chars of [A-Za-z0-9_-]".to_string());
        }
        if self.name.trim().is_empty() || self.name.len() > 128 {
            return Err("profile name must be 1-128 characters".to_string());
        }
        if !matches!(self.algo.as_str(), "scrypt" | "luckyhash") {
            return Err(format!(
                "profile '{}': algo must be scrypt|luckyhash",
                self.name
            ));
        }
        validate_pools(&self.pools)?;
        if self.user.is_empty() || self.user.len() > 512 {
            return Err(format!(
                "profile '{}': login must be 1-512 characters",
                self.name
            ));
        }
        if self
            .user
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(format!(
                "profile '{}': login cannot contain whitespace or control characters",
                self.name
            ));
        }
        if let Some(threads) = self.threads {
            if !(1..=4096).contains(&threads) {
                return Err(format!("profile '{}': threads must be 1-4096", self.name));
            }
        }
        for d in &self.devices {
            if !valid_device(d) {
                return Err(format!(
                    "profile '{}': device '{d}' must be N or PLATFORM:DEVICE",
                    self.name
                ));
            }
        }
        if let Some(temp) = self.max_temp {
            if !(-40..=150).contains(&temp) {
                return Err(format!(
                    "profile '{}': max_temp must be -40..150 °C",
                    self.name
                ));
            }
        }
        if let Some(gap) = self.lookup_gap {
            if !matches!(gap, 1 | 2 | 4 | 8) {
                return Err(format!(
                    "profile '{}': lookup_gap must be 1, 2, 4 or 8",
                    self.name
                ));
            }
        }
        if self.gpu_threads == Some(0) || self.gpu_batch == Some(0) {
            return Err(format!(
                "profile '{}': gpu_threads/gpu_batch must be positive",
                self.name
            ));
        }
        Ok(())
    }

    /// The miner argv after the binary, including `--json` when asked.
    /// `pass` is runtime-only and never stored in a profile.
    #[must_use]
    pub fn miner_args(&self, pass: &str, json: bool) -> Vec<String> {
        let mut a = vec!["--algo".to_string(), self.algo.clone()];
        for pool in &self.pools {
            a.push("--pool".into());
            a.push(pool.clone());
        }
        a.push("--user".into());
        a.push(self.user.clone());
        a.push("--pass".into());
        a.push(pass.to_string());
        if json {
            a.push("--json".into());
        }
        if self.cpu {
            a.push("--cpu".into());
        }
        if self.gpu || !self.devices.is_empty() {
            a.push("--gpu".into());
        }
        if let Some(t) = self.threads {
            a.push("--threads".into());
            a.push(t.to_string());
        }
        for d in &self.devices {
            a.push("--device".into());
            a.push(d.clone());
        }
        if let Some(t) = self.max_temp {
            a.push("--max-temp".into());
            a.push(t.to_string());
        }
        if let Some(g) = self.lookup_gap {
            a.push("--lookup-gap".into());
            a.push(g.to_string());
        }
        if let Some(t) = self.gpu_threads {
            a.push("--gpu-threads".into());
            a.push(t.to_string());
        }
        if let Some(b) = self.gpu_batch {
            a.push("--gpu-batch".into());
            a.push(b.to_string());
        }
        a
    }
}

fn validate_pools(pools: &[String]) -> Result<(), String> {
    if pools.is_empty() || pools.len() > 8 {
        return Err("profile needs 1-8 pools".to_string());
    }
    for pool in pools {
        if pool.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(format!(
                "pool '{pool}' contains whitespace or control characters"
            ));
        }
        // The scheme is transport, not part of the host. Bare host:port is
        // plaintext, exactly as the CLI treats it.
        let rest = match pool.split_once("://") {
            Some((scheme, rest)) => {
                if !matches!(
                    scheme,
                    "stratum" | "stratum+tcp" | "stratum+ssl" | "stratum+tls" | "tls"
                ) {
                    return Err(format!("pool '{pool}' has an unsupported scheme"));
                }
                rest
            }
            None => pool.as_str(),
        };
        let Some((host, port)) = rest.rsplit_once(':') else {
            return Err(format!("pool '{pool}' must be HOST:PORT"));
        };
        if host.is_empty()
            || host.contains('/')
            || host.contains('?')
            || host.contains('#')
            || host.contains('@')
        {
            return Err(format!("pool '{pool}' has an invalid host"));
        }
        if host.starts_with('[') != host.ends_with(']') {
            return Err(format!("pool '{pool}' has mismatched IPv6 brackets"));
        }
        if host.contains(':') && !(host.starts_with('[') && host.ends_with(']')) {
            return Err(format!(
                "pool '{pool}' must wrap an IPv6 host in [brackets]"
            ));
        }
        if host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .is_empty()
        {
            return Err(format!("pool '{pool}' has an empty host"));
        }
        let port: u16 = port
            .parse()
            .map_err(|_| format!("pool '{pool}' has a non-numeric port"))?;
        if port == 0 {
            return Err(format!("pool '{pool}' port must be 1-65535"));
        }
    }
    Ok(())
}

fn valid_device(d: &str) -> bool {
    let mut parts = d.split(':');
    let first = parts.next().unwrap_or("");
    let ok_num = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    if !ok_num(first) {
        return false;
    }
    match parts.next() {
        None => parts.next().is_none(),
        Some(second) => ok_num(second) && parts.next().is_none(),
    }
}

/// Top-level file shape; the wrapper version lets a future app migrate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfilesFile {
    pub schema: u32,
    pub profiles: Vec<Profile>,
}

impl Default for ProfilesFile {
    fn default() -> Self {
        Self {
            schema: SCHEMA,
            profiles: Vec::new(),
        }
    }
}

/// Atomic, user-only profile file.
pub struct ProfileStore {
    path: PathBuf,
}

impl ProfileStore {
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// `$XDG_CONFIG_HOME/hashhard-miner/profiles.json`, else
    /// `$HOME/.config/hashhard-miner/profiles.json`.
    pub fn default_path() -> Result<PathBuf, String> {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .filter(|s| !s.is_empty())
                    .map(|h| Path::new(&h).join(".config"))
            })
            .ok_or_else(|| "cannot find a home/config directory".to_string())?;
        Ok(base.join("hashhard-miner").join("profiles.json"))
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> Result<Vec<Profile>, String> {
        let text = match std::fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("cannot read {}: {e}", self.path.display())),
        };
        let file: ProfilesFile = serde_json::from_str(&text)
            .map_err(|e| format!("cannot parse {}: {e}", self.path.display()))?;
        if file.schema != SCHEMA {
            return Err(format!(
                "{} schema {} is not supported (want {})",
                self.path.display(),
                file.schema,
                SCHEMA
            ));
        }
        let mut ids = std::collections::HashSet::new();
        for p in &file.profiles {
            p.validate()?;
            if !ids.insert(p.id.as_str()) {
                return Err(format!("duplicate profile id '{}'", p.id));
            }
        }
        Ok(file.profiles)
    }

    pub fn save(&self, profiles: &[Profile]) -> Result<(), String> {
        let mut ids = std::collections::HashSet::new();
        for p in profiles {
            p.validate()?;
            if !ids.insert(p.id.as_str()) {
                return Err(format!("duplicate profile id '{}'", p.id));
            }
        }
        let dir = self
            .path
            .parent()
            .ok_or_else(|| format!("{} has no parent directory", self.path.display()))?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("cannot protect {}: {e}", dir.display()))?;
        }
        let body = serde_json::to_string_pretty(&ProfilesFile {
            schema: SCHEMA,
            profiles: profiles.to_vec(),
        })
        .map_err(|e| format!("cannot serialize profiles: {e}"))?;
        let tmp = self
            .path
            .with_extension(format!("json.tmp-{}", std::process::id()));
        std::fs::write(&tmp, body).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("cannot protect {}: {e}", tmp.display()))?;
        }
        std::fs::rename(&tmp, &self.path)
            .map_err(|e| format!("cannot replace {}: {e}", self.path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "hh-app-profile-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn profile() -> Profile {
        Profile::new(
            "rig1",
            "Living room rig",
            "scrypt",
            vec!["hashhard.cc:3345".into()],
            "LTCADDR.rig1",
        )
    }

    #[test]
    fn a_profile_round_trips_without_secret_fields() {
        let mut p = profile();
        p.threads = Some(4);
        p.max_temp = Some(80);
        p.validate().unwrap();
        let text = serde_json::to_string(&p).unwrap();
        assert!(!text.contains("pass"), "{text}");
        assert!(!text.contains("secret"), "{text}");
        let back: Profile = serde_json::from_str(&text).unwrap();
        assert_eq!(back, p);
        // A hand-edited pass/key field is refused, not silently retained.
        assert!(serde_json::from_str::<Profile>(
            r#"{"schema":1,"id":"x","name":"x","algo":"scrypt","pools":["h:1"],"user":"u","cpu":true,"gpu":false,"threads":null,"devices":[],"max_temp":null,"lookup_gap":null,"gpu_threads":null,"gpu_batch":null,"pass":"oops"}"#
        )
        .is_err());
    }

    #[test]
    fn store_is_atomic_private_and_reloads() {
        let dir = temp_dir("store");
        let path = dir.join("profiles.json");
        let store = ProfileStore::new(&path);
        assert!(store.load().unwrap().is_empty());
        store.save(&[profile()]).unwrap();
        let loaded = store.load().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "rig1");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
            assert_eq!(
                std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bad_profiles_fail_closed() {
        let mut p = profile();
        p.schema = 2;
        assert!(p.validate().unwrap_err().contains("schema"));
        let mut p = profile();
        p.pools = vec!["hashhard.cc".into()];
        assert!(p.validate().unwrap_err().contains("HOST:PORT"));
        let mut p = profile();
        p.pools = vec!["https://hashhard.cc:3355".into()];
        assert!(p.validate().unwrap_err().contains("scheme"));
        let mut p = profile();
        p.pools = vec!["[]:3355".into()];
        assert!(p.validate().unwrap_err().contains("empty host"));
        let mut p = profile();
        p.algo = "sha256".into();
        assert!(p.validate().unwrap_err().contains("algo"));
        let mut p = profile();
        p.devices = vec!["gpu0".into()];
        assert!(p.validate().unwrap_err().contains("device"));
        let mut p = profile();
        p.user = "two words".into();
        assert!(p.validate().unwrap_err().contains("whitespace"));
    }

    #[test]
    fn tls_pool_scheme_is_accepted_and_passed_through() {
        let mut p = profile();
        p.pools = vec!["stratum+ssl://hashhard.cc:3355".into()];
        p.validate().unwrap();
        let args = p.miner_args("x", true);
        assert!(args
            .windows(2)
            .any(|w| w == ["--pool", "stratum+ssl://hashhard.cc:3355"]));
    }

    #[test]
    fn args_are_built_without_persisting_the_runtime_pass() {
        let mut p = profile();
        p.cpu = true;
        p.gpu = true;
        p.devices = vec!["0".into(), "1:2".into()];
        p.threads = Some(2);
        p.max_temp = Some(80);
        let args = p.miner_args("d=65536", true);
        assert_eq!(args[0], "--algo");
        assert_eq!(args[1], "scrypt");
        assert!(args.windows(2).any(|w| w == ["--pool", "hashhard.cc:3345"]));
        assert!(args.windows(2).any(|w| w == ["--pass", "d=65536"]));
        assert!(args.contains(&"--json".to_string()));
        assert!(args.windows(2).any(|w| w == ["--max-temp", "80"]));
        assert_eq!(args.iter().filter(|a| *a == "--device").count(), 2);
    }
}
