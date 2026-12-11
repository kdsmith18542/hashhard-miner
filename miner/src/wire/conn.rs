//! Line-delimited JSON-RPC over a pool connection: plaintext TCP or TLS.
//!
//! The connection is single-threaded on purpose: Stratum V1 is a tiny
//! request/response stream and the session loop polls it every 20 ms while
//! draining mined candidates. TLS cannot be split across a reader thread
//! (`rustls::StreamOwned` needs `&mut` for both directions), so reads use a
//! short socket timeout and writes happen between them.

use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// One pool connection: plaintext or TLS over the same socket.
pub(crate) enum PoolStream {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl PoolStream {
    pub(crate) fn plain(tcp: TcpStream) -> Self {
        Self::Plain(tcp)
    }

    /// Wrap `tcp` in TLS, verifying the pool's certificate against the
    /// Mozilla root store. `host` is both the SNI name and the name checked
    /// against the certificate, so a TLS pool URL must use the same host
    /// miners reach it by.
    pub(crate) fn tls(tcp: TcpStream, host: &str) -> Result<Self, String> {
        let name = rustls::pki_types::ServerName::try_from(host.to_string())
            .map_err(|e| format!("TLS server name {host}: {e}"))?;
        let conn = rustls::ClientConnection::new(tls_config(), name)
            .map_err(|e| format!("TLS setup for {host}: {e}"))?;
        let mut stream = rustls::StreamOwned::new(conn, tcp);
        // The handshake gets a generous timeout; the session shortens it.
        stream
            .sock
            .set_read_timeout(Some(Duration::from_secs(10)))
            .map_err(|e| format!("TLS read timeout: {e}"))?;
        stream
            .conn
            .complete_io(&mut stream.sock)
            .map_err(|e| format!("TLS handshake with {host}: {e}"))?;
        Ok(Self::Tls(Box::new(stream)))
    }

    fn tcp(&self) -> &TcpStream {
        match self {
            Self::Plain(s) => s,
            Self::Tls(s) => &s.sock,
        }
    }

    fn set_read_timeout(&self, d: Duration) -> io::Result<()> {
        self.tcp().set_read_timeout(Some(d))
    }
}

impl Read for PoolStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for PoolStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

/// Built once per process. `webpki-roots` is static Mozilla data, so the
/// miner does not depend on the host's CA bundle (and cannot drift with it).
fn tls_config() -> Arc<rustls::ClientConfig> {
    static CONFIG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            Arc::new(
                rustls::ClientConfig::builder()
                    .with_root_certificates(roots)
                    .with_no_client_auth(),
            )
        })
        .clone()
}

pub(crate) struct Conn {
    stream: PoolStream,
    /// Bytes read but not yet delivered as a `\n`-terminated line.
    buf: Vec<u8>,
    next_id: u64,
    /// When the pool last sent anything.
    last: Instant,
}

impl Conn {
    pub(crate) fn new(stream: PoolStream) -> Result<Self, String> {
        Ok(Self {
            stream,
            buf: Vec::new(),
            next_id: 1,
            last: Instant::now(),
        })
    }

    /// Send a request; returns its id.
    pub(crate) fn call(&mut self, method: &str, params: Value) -> Result<u64, String> {
        let id = self.next_id;
        self.next_id += 1;
        let line = format!(
            "{}\n",
            json!({"id": id, "method": method, "params": params})
        );
        self.stream
            .write_all(line.as_bytes())
            .map_err(|e| format!("write: {e}"))?;
        Ok(id)
    }

    /// Next message, `Ok(None)` after `t` with nothing to deliver. Fails once
    /// the pool has been silent for longer than `limit`.
    pub(crate) fn recv(&mut self, t: Duration, limit: Duration) -> Result<Option<Value>, String> {
        let deadline = Instant::now() + t;
        loop {
            if let Some(line) = take_line(&mut self.buf, MAX_LINE)? {
                if line.trim().is_empty() {
                    continue;
                }
                let msg =
                    serde_json::from_str(&line).map_err(|e| format!("bad json from pool: {e}"))?;
                self.last = Instant::now();
                return Ok(Some(msg));
            }
            let now = Instant::now();
            if now >= deadline {
                if self.last.elapsed() > limit {
                    return Err(format!(
                        "no message from the pool for {}s",
                        self.last.elapsed().as_secs()
                    ));
                }
                return Ok(None);
            }
            self.stream
                .set_read_timeout((deadline - now).max(Duration::from_millis(1)))
                .map_err(|e| format!("read timeout: {e}"))?;
            let mut chunk = [0u8; 4096];
            match self.stream.read(&mut chunk) {
                Ok(0) => return Err("pool closed the connection".into()),
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) => {}
                Err(e) => return Err(format!("read: {e}")),
            }
        }
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        let _ = self.stream.tcp().shutdown(Shutdown::Both);
    }
}

/// Longest line accepted from a pool; real messages are a few KiB.
const MAX_LINE: usize = 64 * 1024;

/// Take one `\n`-terminated line (stripping `\r\n`) out of `buf`, or
/// `Ok(None)` if no complete line is buffered yet. A line over `max` is an
/// error, so a broken or hostile pool cannot grow the buffer without bound.
fn take_line(buf: &mut Vec<u8>, max: usize) -> Result<Option<String>, String> {
    if let Some(pos) = buf.iter().position(|b| *b == b'\n') {
        let mut line: Vec<u8> = buf.drain(..=pos).collect();
        line.pop(); // \n
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        if line.len() > max {
            return Err(format!("pool sent a line over {max} bytes"));
        }
        return String::from_utf8(line)
            .map(Some)
            .map_err(|_| "pool sent a line that is not UTF-8".into());
    }
    if buf.len() > max {
        return Err(format!("pool sent a line over {max} bytes"));
    }
    Ok(None)
}

/// The JSON-RPC error of a response as text.
pub(crate) fn error_text(m: &Value) -> String {
    match &m["error"] {
        Value::Null => "rejected".into(),
        Value::Array(a) => a
            .get(1)
            .and_then(Value::as_str)
            .unwrap_or("rejected")
            .to_string(),
        Value::Object(o) => o
            .get("message")
            .or_else(|| o.get("msg"))
            .and_then(Value::as_str)
            .unwrap_or("rejected")
            .to_string(),
        e => e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{error_text, take_line};
    use serde_json::json;

    #[test]
    fn partial_lines_stay_buffered_until_the_newline() {
        let mut buf = Vec::new();
        assert_eq!(take_line(&mut buf, 16).unwrap(), None);
        buf.extend_from_slice(b"{\"a\":1}");
        assert_eq!(take_line(&mut buf, 16).unwrap(), None);
        buf.extend_from_slice(b"\r\n{\"b\":2}\n");
        assert_eq!(
            take_line(&mut buf, 16).unwrap().as_deref(),
            Some("{\"a\":1}")
        );
        assert_eq!(
            take_line(&mut buf, 16).unwrap().as_deref(),
            Some("{\"b\":2}")
        );
        assert_eq!(take_line(&mut buf, 16).unwrap(), None);
    }

    #[test]
    fn lines_longer_than_the_cap_are_an_error_not_a_memory_hog() {
        let mut buf = vec![b'x'; 100_000];
        assert!(take_line(&mut buf, 65_536).is_err());
        let mut buf = vec![b'x'; 100_000];
        buf.push(b'\n');
        assert!(take_line(&mut buf, 65_536).is_err());
        let mut buf = b"\xff\xfe\n".to_vec();
        assert!(take_line(&mut buf, 16).is_err(), "not UTF-8");
    }

    #[test]
    fn error_text_reads_array_and_object_errors() {
        assert_eq!(
            error_text(&json!({"error": [23, "low difficulty share", null]})),
            "low difficulty share"
        );
        assert_eq!(
            error_text(&json!({"error": {"code": 21, "message": "stale job"}})),
            "stale job"
        );
        assert_eq!(
            error_text(&json!({"error": null, "result": false})),
            "rejected"
        );
    }

    /// The HashHard Pearl pool (plain dialect) sends `{"code", "msg"}`.
    #[test]
    fn error_text_reads_pearl_pool_msg_objects() {
        assert_eq!(
            error_text(&json!({"error": {"code": 25, "msg": "invalid wallet: needs a prl taproot address"}, "result": null})),
            "invalid wallet: needs a prl taproot address"
        );
    }
}
