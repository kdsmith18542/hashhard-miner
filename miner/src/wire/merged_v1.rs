//! Merged V1 client (LuckyHash): Task 8.

use super::SessionCtx;
use std::net::TcpStream;

pub(crate) fn session(_stream: TcpStream, _ctx: &mut SessionCtx<'_>) -> Result<bool, String> {
    Err("luckyhash client not built yet".into())
}
