//! Line-delimited JSON-RPC over TCP: a reader thread feeds a channel.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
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
            for line in BufReader::new(r).lines() {
                let msg = match line {
                    Ok(l) if l.trim().is_empty() => continue,
                    Ok(l) => {
                        serde_json::from_str(&l).map_err(|e| format!("bad json from pool: {e}"))
                    }
                    Err(e) => Err(format!("read: {e}")),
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
    use super::error_text;
    use serde_json::json;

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
