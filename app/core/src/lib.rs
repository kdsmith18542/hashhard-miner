//! Headless core for the HashHard Miner desktop app (Tauri T2).
//!
//! The Tauri shell is deliberately thin: profile storage, argument
//! construction, the sidecar supervisor and the JSON stream parser live
//! here and are tested without a webview or a live pool.

pub mod profile;
pub mod supervisor;

pub use profile::{Profile, ProfileStore, ProfilesFile};
pub use supervisor::{sha256_file, verify_sidecar, SidecarEvent, Supervisor};
