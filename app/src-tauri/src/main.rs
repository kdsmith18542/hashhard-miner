//! Desktop entry point for the Tauri shell.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    hashhard_miner_app_lib::run();
}
