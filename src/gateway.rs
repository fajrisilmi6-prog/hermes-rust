//! Gateway bridge: HTTP webhook surface for chat platforms.
//!
//! One step of the strangler port: a localhost-only HTTP server that
//! accepts messages (Telegram Bot API update shape and a generic JSON
//! shape), runs them through the agent loop with a stable per-conversation
//! session, and replies. Live platform transports (Telegram long-poll /
//! Discord gateway) need a TLS client and are a later spike; this bridge
//! is the transport-agnostic core they will plug into.
//!
//! ponytail: hand-rolled HTTP/1.1 (one request per connection, read until
//! Content-Length), matching the raw-stdlib approach in agent.rs. No TLS:
//! bind stays on loopback and callers are expected to be local bridges.

use crate::agent::Agent;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;

/// Inbound normalized message from any platform adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct Inbound {
    pub platform: String,
    pub external_id: String,
    pub text: String,
    pub user: String,
}

/// Parse a webhook body into a normalized Inbound.
/// Accepts Telegram Bot API updates (`message.chat.id`, `message.text`,
/// `message.from.username`) and the generic bridge shape
/// (`{"platform": "...", "external_id": "...", "text": "...", "user": "..."}`).
pub fn parse_inbound(body: &[u8]) -> Option<Inbound> {
    let v: Value = serde_json::from_slice(body).ok()?;
    // Telegram Bot API update shape first (no top-level `text` field).
    if let Some(msg) = v.get("message") {
        let chat_id = msg
            .get("chat")
            .and_then(|c| c.get("id"))
            .and_then(|i| {
                i.as_i64()
                .map(|n| n.to_string())
                .or_else(|| i.as_str().map(|s| s.to_string()))
            });
        if let (Some(chat_id), Some(text)) = (chat_id, msg.get("text").and_then(|t| t.as_str())) {
            return Some(Inbound {
                platform: "telegram".to_string(),
                external_id: chat_id,
                text: text.to_string(),
                user: msg
                    .get("from")
                    .and_then(|f| f.get("username"))
                    .and_then(|u| u.as_str())
                    .unwrap_or("")
                    .to_string(),
            });
        }
    }

    // Generic bridge shape (explicit fields).
    let text = v.get("text").and_then(|t| t.as_str())?;
    if !text.trim().is_empty() {
        let platform = v
            .get("platform")
            .and_then(|p| p.as_str())
            .unwrap_or("generic")
            .to_string();
        let external_id = v
            .get("external_id")
            .and_then(|e| e.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                v.get("chat_id")
                    .and_then(|c| c.as_i64())
                    .map(|n| n.to_string())
                    .or_else(|| {
                        v.get("chat_id")
                            .and_then(|c| c.as_str())
                            .map(|s| s.to_string())
                    })
            })?;
        return Some(Inbound {
            platform,
            external_id,
            text: text.to_string(),
            user: v
                .get("user")
                .and_then(|u| u.as_str())
                .unwrap_or("")
                .to_string(),
        });
    }
    None
}

/// Read one HTTP request (headers + Content-Length body) and return
/// (method, path, body). One request per connection.
fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subseq(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let first = headers.lines().next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut want = 0usize;
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            want = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = buf.split_off(header_end);
    while body.len() < want {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(want);
    Some((method, path, body))
}

fn find_subseq(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn respond(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "OK",
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// Handle one connection. `agent` is shared behind a Mutex because the
/// agent's store owns a single SQLite connection.
fn handle_conn(mut stream: TcpStream, agent: &Mutex<Agent>) {
    let Some((method, path, body)) = read_request(&mut stream) else {
        return;
    };
    let route = path.split('?').next().unwrap_or(&path);
    if route == "/health" {
        if method != "GET" {
            respond(&mut stream, 405, "text/plain", b"method not allowed\n");
            return;
        }
        respond(&mut stream, 200, "text/plain", b"ok\n");
        return;
    }
    if route != "/webhook" {
        respond(&mut stream, 404, "text/plain", b"not found\n");
        return;
    }
    if method != "POST" {
        respond(&mut stream, 405, "text/plain", b"method not allowed\n");
        return;
    }
    let Some(inb) = parse_inbound(&body) else {
        respond(
            &mut stream,
            400,
            "application/json",
            b"{\"error\":\"unrecognized payload\"}\n",
        );
        return;
    };
    let external_id = format!("{}:{}", inb.platform, inb.external_id);
    let reply = match agent.lock() {
        Ok(guard) => {
            let mut sink = |_t: &str| {};
            guard.handle_external(&external_id, &inb.text, &mut sink)
        }
        Err(_) => Err("agent mutex poisoned".to_string()),
    };
    match reply {
        Ok(text) => {
            let payload = json!({
                "ok": true,
                "platform": inb.platform,
                "external_id": inb.external_id,
                "reply": text,
            })
            .to_string();
            respond(&mut stream, 200, "application/json", payload.as_bytes());
        }
        Err(e) => {
            let payload = json!({"ok": false, "error": e}).to_string();
            respond(&mut stream, 500, "application/json", payload.as_bytes());
        }
    }
}

/// Serve the gateway until killed. Binds recently and stays in foreground;
/// Ctrl-C / SIGTERM ends the process (default handlers).
pub fn serve(agent: Agent, bind: &str) -> Result<(), String> {
    let listener = TcpListener::bind(bind).map_err(|e| format!("bind {}: {}", bind, e))?;
    let agent = Mutex::new(agent);
    eprintln!("gateway listening on {}", bind);
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => handle_conn(stream, &agent),
            Err(e) => eprintln!("gateway accept error: {}", e),
        }
    }
    Ok(())
}
