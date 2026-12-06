//! Line-delimited JSON-RPC over TCP: a reader thread feeds a channel.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

pub(crate) struct Conn {
    w: TcpStream,
    lines: Receiver<Result<Value, String>>,
    next_id: u64,
    /// When the pool last sent anything.
    last: Instant,
}

impl Conn {
    pub(crate) fn new(stream: TcpStream) -> Result<Self, String> {
        let r = stream.try_clone().map_err(|e| e.to_string())?;
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            let mut r = BufReader::new(r);
            loop {
                let msg = match read_line_bounded(&mut r, MAX_LINE) {
                    Ok(None) => break,
                    Ok(Some(l)) if l.trim().is_empty() => continue,
                    Ok(Some(l)) => {
                        serde_json::from_str(&l).map_err(|e| format!("bad json from pool: {e}"))
                    }
                    Err(e) => Err(e),
                };
                let fatal = msg.is_err();
                if tx.send(msg).is_err() || fatal {
                    return;
                }
            }
            let _ = tx.send(Err("pool closed the connection".into()));
        });
        Ok(Self {
            w: stream,
            lines,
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
        self.w
            .write_all(line.as_bytes())
            .map_err(|e| format!("write: {e}"))?;
        Ok(id)
    }

    /// Next message, `Ok(None)` on timeout. Fails once the pool has been
    /// silent for longer than `limit`.
    pub(crate) fn recv(&mut self, t: Duration, limit: Duration) -> Result<Option<Value>, String> {
        match self.lines.recv_timeout(t) {
            Ok(m) => {
                self.last = Instant::now();
                m.map(Some)
            }
            Err(RecvTimeoutError::Timeout) if self.last.elapsed() > limit => Err(format!(
                "no message from the pool for {}s",
                self.last.elapsed().as_secs()
            )),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err("pool reader stopped".into()),
        }
    }
}

impl Drop for Conn {
    fn drop(&mut self) {
        let _ = self.w.shutdown(std::net::Shutdown::Both);
    }
}

/// Longest line accepted from a pool; real messages are a few KiB.
const MAX_LINE: usize = 64 * 1024;

/// One `\n`-terminated line of at most `max` bytes (the newline and a `\r`
/// stripped); `Ok(None)` at end of stream. A longer line is an error, so a
/// broken or hostile pool cannot grow the buffer without bound.
pub(crate) fn read_line_bounded<R: BufRead>(
    r: &mut R,
    max: usize,
) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    r.take(max as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|e| format!("read: {e}"))?;
    if buf.is_empty() {
        return Ok(None);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    } else if buf.len() > max {
        return Err(format!("pool sent a line over {max} bytes"));
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| "pool sent a line that is not UTF-8".into())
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
            .and_then(Value::as_str)
            .unwrap_or("rejected")
            .to_string(),
        e => e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{error_text, read_line_bounded};
    use serde_json::json;
    use std::io::{BufReader, Cursor};

    #[test]
    fn lines_longer_than_the_cap_are_an_error_not_a_memory_hog() {
        let mut r = BufReader::new(Cursor::new(b"ab\ncdef\n".to_vec()));
        assert_eq!(read_line_bounded(&mut r, 4).unwrap(), Some("ab".into()));
        assert_eq!(read_line_bounded(&mut r, 4).unwrap(), Some("cdef".into()));
        assert_eq!(read_line_bounded(&mut r, 4).unwrap(), None);
        let mut r = BufReader::new(Cursor::new(vec![b'x'; 100_000]));
        assert!(read_line_bounded(&mut r, 65_536).is_err());
        let mut r = BufReader::new(Cursor::new(b"\xff\xfe\n".to_vec()));
        assert!(read_line_bounded(&mut r, 16).is_err(), "not UTF-8");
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
}
