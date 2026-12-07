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
        let chat_id = msg.get("chat").and_then(|c| c.get("id")).and_then(|i| {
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

// ---------------------------------------------------------------------------
// Telegram long-poll transport (live platform adapter)
// ---------------------------------------------------------------------------

/// Build the `getUpdates` long-poll URL for a bot token.
pub fn telegram_updates_url(token: &str, offset: i64, timeout_secs: u32) -> String {
    format!(
        "https://api.telegram.org/bot{}/getUpdates?offset={}&timeout={}&limit=100&allowed_updates=%5B%22message%22%5D",
        token, offset, timeout_secs
    )
}

/// Build the `sendMessage` URL for a bot token.
pub fn telegram_send_url(token: &str) -> String {
    format!("https://api.telegram.org/bot{}/sendMessage", token)
}

/// Bomb-proof JSON POST to api.telegram.org via `ureq` (rustls TLS).
/// Returns the parsed response body on HTTP 2xx; errors carry the
/// upstream status + a short body excerpt (never the token).
fn telegram_post(url: &str, body: &Value) -> Result<Value, String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(70)))
        .build()
        .new_agent();
    let resp = agent
        .post(url)
        .header("content-type", "application/json")
        .send(body.to_string().as_bytes())
        .map_err(|e| format!("telegram request failed: {}", e))?;
    let text = resp
        .into_body()
        .read_to_string()
        .map_err(|e| format!("telegram read failed: {}", e))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("telegram bad json: {} ({} bytes)", e, text.len()))
}

/// POST a Bot API method and return the HTTP status (body discarded).
/// Used by cron delivery; errors carry no token.
fn telegram_send_status(token: &str, method: &str, body: &Value) -> Result<u16, String> {
    let url = format!("https://api.telegram.org/bot{}/{}", token, method);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build()
        .new_agent();
    let resp = agent
        .post(&url)
        .header("content-type", "application/json")
        .send(body.to_string().as_bytes());
    match resp {
        Ok(r) => Ok(r.status().as_u16()),
        Err(ureq::Error::StatusCode(code)) => Ok(code),
        Err(e) => Err(format!("telegram send failed: {}", e)),
    }
}

/// One getUpdates round: returns (updates, next_offset). Empty result
/// when Telegram has nothing new yet.
fn telegram_poll_once(
    token: &str,
    offset: i64,
    timeout_secs: u32,
) -> Result<(Vec<Value>, i64), String> {
    let url = telegram_updates_url(token, offset, timeout_secs);
    let v = telegram_post(&url, &json!({}))?;
    if v.get("ok").and_then(|o| o.as_bool()) != Some(true) {
        return Err(format!(
            "telegram getUpdates not ok: {}",
            v.get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("(no description)")
        ));
    }
    let mut next = offset;
    let mut out = Vec::new();
    if let Some(arr) = v.get("result").and_then(|r| r.as_array()) {
        for u in arr {
            if let Some(id) = u.get("update_id").and_then(|i| i.as_i64()) {
                next = next.max(id + 1);
                out.push(u.clone());
            }
        }
    }
    Ok((out, next))
}

/// Run the Telegram long-poll loop forever: poll getUpdates, normalize
/// each message update through `parse_inbound`, run it through the agent
/// with a stable per-chat session, and answer via sendMessage.
/// `allowed_users` (Telegram numeric user ids) filters senders when
/// non-empty. Returns only on a fatal transport error.
pub fn serve_telegram(agent: Agent, token: String, allowed_users: Vec<i64>) -> Result<(), String> {
    let agent = Mutex::new(agent);
    let mut offset: i64 = 0;
    eprintln!(
        "telegram long-poll active ({} allowed user(s))",
        allowed_users.len()
    );
    loop {
        let (updates, next) = match telegram_poll_once(&token, offset, 30) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("telegram poll error: {}; retrying in 5s", e);
                std::thread::sleep(std::time::Duration::from_secs(5));
                continue;
            }
        };
        offset = next;
        for u in &updates {
            let Some(msg) = u.get("message") else {
                continue;
            };
            let Some(text) = msg.get("text").and_then(|t| t.as_str()) else {
                continue;
            };
            if text.trim().is_empty() {
                continue;
            }
            let user_id = msg
                .get("from")
                .and_then(|f| f.get("id"))
                .and_then(|i| i.as_i64())
                .unwrap_or(0);
            if !allowed_users.is_empty() && user_id != 0 && !allowed_users.contains(&user_id) {
                eprintln!(
                    "telegram: ignoring message from non-allowed user {}",
                    user_id
                );
                continue;
            }
            let Some(inb) = parse_inbound(&u.to_string().into_bytes()) else {
                continue;
            };
            let external_id = format!("{}:{}", inb.platform, inb.external_id);
            let reply = match agent.lock() {
                Ok(guard) => {
                    let mut sink = |_t: &str| {};
                    guard.handle_external(&external_id, &inb.text, &mut sink)
                }
                Err(_) => Err("agent mutex poisoned".to_string()),
            };
            let chat_id: i64 = inb.external_id.parse().unwrap_or(0);
            if chat_id == 0 {
                continue;
            }
            let send = match reply {
                Ok(text) if !text.trim().is_empty() => {
                    json!({"chat_id": chat_id, "text": text})
                }
                Ok(_) => continue,
                Err(e) => {
                    eprintln!("telegram agent error: {}", e);
                    json!({"chat_id": chat_id, "text": format!("error: {}", e)})
                }
            };
            if let Err(e) = telegram_post(&telegram_send_url(&token), &send) {
                eprintln!("telegram sendMessage failed: {}", e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Discord gateway transport (live platform adapter)
// ---------------------------------------------------------------------------

/// Discord REST base (v10).
pub const DISCORD_API_BASE: &str = "https://discord.com/api/v10";

/// URL of the gateway bot endpoint (`GET /gateway/bot` response shape:
/// `{"url": "...", "shards": n, "session_start_limit": {...}}`).
pub fn discord_gateway_bot_url(_token: &str) -> String {
    format!("{}/gateway/bot", DISCORD_API_BASE)
}

/// Build the identify payload (opcode 2) for gateway v10.
pub fn discord_identify_payload(token: &str) -> Value {
    json!({
        "op": 2,
        "d": {
            "token": token,
            "intents": 33281,
            "properties": {
                "os": "linux",
                "browser": "hermes-rust",
                "device": "hermes-rust"
            }
        }
    })
}

/// Build the resume payload (opcode 6).
pub fn discord_resume_payload(token: &str, session_id: &str, seq: Option<i64>) -> Value {
    json!({
        "op": 6,
        "d": {
            "token": token,
            "session_id": session_id,
            "seq": seq
        }
    })
}

/// Build the heartbeat payload (opcode 1).
pub fn discord_heartbeat_payload(seq: Option<i64>) -> Value {
    json!({"op": 1, "d": seq})
}

/// Build a channel-message-create REST URL (reply target).
pub fn discord_channel_messages_url(channel_id: &str) -> String {
    format!("{}/channels/{}/messages", DISCORD_API_BASE, channel_id)
}

/// Normalize a MESSAGE_CREATE event into an Inbound, or None when the
/// event should be ignored (bot's own messages, empty content).
/// `bot_user_id` is the bot's own user id from READY ("" until known).
pub fn parse_discord_message_create(ev: &Value, bot_user_id: &str) -> Option<Inbound> {
    if ev.get("t").and_then(|t| t.as_str()) != Some("MESSAGE_CREATE") {
        return None;
    }
    let d = ev.get("d")?;
    let author_id = d
        .get("author")
        .and_then(|a| a.get("id"))
        .and_then(|i| i.as_str())
        .unwrap_or("");
    if !bot_user_id.is_empty() && author_id == bot_user_id {
        return None;
    }
    if d.get("author")
        .and_then(|a| a.get("bot"))
        .and_then(|b| b.as_bool())
        .unwrap_or(false)
    {
        return None;
    }
    let channel_id = d.get("channel_id").and_then(|c| c.as_str())?;
    let content = d.get("content").and_then(|c| c.as_str())?;
    if content.trim().is_empty() {
        return None;
    }
    let user = d
        .get("author")
        .and_then(|a| a.get("username"))
        .and_then(|u| u.as_str())
        .unwrap_or("")
        .to_string();
    Some(Inbound {
        platform: "discord".to_string(),
        external_id: channel_id.to_string(),
        text: content.to_string(),
        user,
    })
}

/// Extract the wss URL for this session from a `gateway.com` or direct
/// payload: prefer a top-level `url` string starting with `wss://`.
pub fn discord_ws_url_from(gateway_bot: &Value) -> Option<String> {
    let url = gateway_bot.get("url").and_then(|u| u.as_str())?;
    if url.starts_with("wss://") {
        Some(url.to_string())
    } else {
        None
    }
}

/// One REST call to api.discord.com with the bot token.
/// Returns status + body text; the token never appears in errors.
fn discord_rest(
    method: &str,
    url: &str,
    token: &str,
    body: Option<&Value>,
) -> Result<(u16, String), String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build()
        .new_agent();
    let resp = match method {
        "GET" => agent
            .get(url)
            .header("authorization", format!("Bot {}", token))
            .header("user-agent", "hermes-rust/0.1.0")
            .call(),
        "POST" => {
            let b = body.ok_or_else(|| "POST without body".to_string())?;
            agent
                .post(url)
                .header("authorization", format!("Bot {}", token))
                .header("user-agent", "hermes-rust/0.1.0")
                .header("content-type", "application/json")
                .send(b.to_string().as_bytes())
        }
        other => return Err(format!("unsupported method {}", other)),
    };
    match resp {
        Ok(r) => {
            let status = r.status().as_u16();
            let text = r
                .into_body()
                .read_to_string()
                .map_err(|e| format!("discord read failed: {}", e))?;
            Ok((status, text))
        }
        Err(ureq::Error::StatusCode(code)) => Ok((code, String::new())),
        Err(e) => Err(format!("discord request failed: {}", e)),
    }
}

/// Run the Discord gateway loop: connect, identify/resume, heartbeat,
/// answer MESSAGE_CREATE events. Reconnects with backoff. The agent
/// runs on a blocking thread pool (spawn_blocking) because it is a
/// synchronous loop over TcpStream; gateway I/O stays async.
pub fn serve_discord(agent: Agent, token: String) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {}", e))?;
    let agent = std::sync::Arc::new(Mutex::new(agent));
    rt.block_on(async move {
        let mut backoff = std::time::Duration::from_secs(1);
        loop {
            match discord_session(&agent, &token).await {
                Ok(reason) => {
                    eprintln!("discord session ended: {}; reconnecting", reason);
                }
                Err(e) => {
                    eprintln!("discord session error: {}; reconnecting", e);
                }
            }
            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(std::time::Duration::from_secs(60));
        }
    })
}

/// One gateway connection lifecycle. Returns Ok(reason) on clean-ish
/// close, Err on transport/protocol failure.
async fn discord_session(
    agent: &std::sync::Arc<Mutex<Agent>>,
    token: &str,
) -> Result<String, String> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::HeaderValue;
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::{connect_async_tls_with_config, Connector};

    // 1. Discover the gateway URL.
    let (status, text) = discord_rest("GET", &discord_gateway_bot_url(token), token, None)?;
    if status != 200 {
        return Err(format!("gateway/bot HTTP {}", status));
    }
    let gw: Value = serde_json::from_str(&text).map_err(|e| format!("gateway/bot json: {}", e))?;
    let ws_url = discord_ws_url_from(&gw)
        .ok_or_else(|| "gateway/bot response missing wss url".to_string())?;
    let mut url = ws_url.trim_end_matches('/').to_string();
    if !url.ends_with('/') {
        url.push('/');
    }
    if url.contains('?') {
        url.push_str("&v=10&encoding=json");
    } else {
        url.push_str("?v=10&encoding=json");
    }

    // 2. Connect (wss via rustls; chatty error strings sans token).
    // Explicit rustls connector (webpki roots + ring provider) via
    // connect_async_tls_with_config for a deterministic TLS stack.
    // The URL must carry a '/' path before '?' (see url build above),
    // otherwise tungstenite glues the query onto the Host header and
    // Cloudflare answers HTTP 400 on every handshake.
    let ws_req_url = url.clone();
    let mut ws_req = url
        .into_client_request()
        .map_err(|e| format!("discord ws request build failed: {}", e))?;
    ws_req.headers_mut().insert(
        "user-agent",
        HeaderValue::from_static(
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        ),
    );
    let connector = {
        #[allow(deprecated)]
        {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let mut roots = rustls::RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let cfg = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        Connector::Rustls(std::sync::Arc::new(cfg))
    };
    let (ws, _resp) = connect_async_tls_with_config(ws_req, None, false, Some(connector))
        .await
        .map_err(|e| format!("discord ws connect failed: {}", e))?;
    eprintln!(
        "discord ws connected ({}): handshake ok",
        ws_req_url.split('?').next().unwrap_or("")
    );

    let (tx, mut rx) = tokio::sync::mpsc::channel::<Message>(32);
    let (writer, reader) = ws.split();
    let writer_task = tokio::spawn(async move {
        let mut writer = writer;
        while let Some(m) = rx.recv().await {
            if writer.send(m).await.is_err() {
                break;
            }
        }
    });
    let mut ws = reader;
    let mut seq: Option<i64> = None;
    let mut session_id: Option<String> = None;
    let mut bot_user_id = String::new();
    let mut heartbeat_interval: Option<u64> = None;
    let mut last_heartbeat_ack = std::time::Instant::now();
    let mut heartbeat_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut hello_seen = false;

    loop {
        let item = ws.next().await;
        let Some(item) = item else {
            return Ok("server closed stream".to_string());
        };
        let msg = item.map_err(|e| format!("discord ws read: {}", e))?;
        let text = match msg {
            Message::Text(t) => t.to_string(),
            Message::Ping(p) => {
                let _ = tx.send(Message::Pong(p)).await;
                continue;
            }
            Message::Close(f) => {
                return Ok(format!("server close {:?}", f.map(|c| c.code)));
            }
            _ => continue,
        };
        let ev: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(s) = ev.get("s").and_then(|s| s.as_i64()) {
            seq = Some(s);
        }
        let op = ev.get("op").and_then(|o| o.as_i64()).unwrap_or(-1);
        match op {
            10 => {
                // HELLO: start heartbeat loop + identify/resume.
                let interval = ev
                    .get("d")
                    .and_then(|d| d.get("heartbeat_interval"))
                    .and_then(|i| i.as_u64())
                    .unwrap_or(41_250);
                heartbeat_interval = Some(interval);
                last_heartbeat_ack = std::time::Instant::now();
                if !hello_seen {
                    hello_seen = true;
                    let tx_hb = tx.clone();
                    let seq_hb = std::sync::Arc::new(std::sync::Mutex::new(seq));
                    heartbeat_task = Some(tokio::spawn(async move {
                        let mut ticker =
                            tokio::time::interval(std::time::Duration::from_millis(interval));
                        ticker.tick().await;
                        loop {
                            ticker.tick().await;
                            let s = *seq_hb.lock().unwrap_or_else(|p| p.into_inner());
                            let payload = discord_heartbeat_payload(s);
                            if tx_hb
                                .send(Message::Text(payload.to_string().into()))
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                    }));
                }
                let payload = match &session_id {
                    Some(sid) => discord_resume_payload(token, sid, seq),
                    None => discord_identify_payload(token),
                };
                tx.send(Message::Text(payload.to_string().into()))
                    .await
                    .map_err(|_| "discord ws send identify failed".to_string())?;
            }
            11 => {
                last_heartbeat_ack = std::time::Instant::now();
            }
            0 => {
                let t = ev.get("t").and_then(|x| x.as_str()).unwrap_or("");
                match t {
                    "READY" => {
                        if let Some(sid) = ev
                            .get("d")
                            .and_then(|d| d.get("session_id"))
                            .and_then(|s| s.as_str())
                        {
                            session_id = Some(sid.to_string());
                        }
                        if let Some(uid) = ev
                            .get("d")
                            .and_then(|d| d.get("user"))
                            .and_then(|u| u.get("id"))
                            .and_then(|i| i.as_str())
                        {
                            bot_user_id = uid.to_string();
                        }
                        eprintln!(
                            "discord gateway ready (session resumed={})",
                            session_id.is_some()
                        );
                    }
                    "RESUMED" => {
                        eprintln!("discord gateway resumed");
                    }
                    "MESSAGE_CREATE" => {
                        if let Some(inb) = parse_discord_message_create(&ev, &bot_user_id) {
                            let agent = agent.clone();
                            let token = token.to_string();
                            let channel_id = inb.external_id.clone();
                            let user_text = inb.text.clone();
                            let external_id = format!("{}:{}", inb.platform, inb.external_id);
                            match tokio::task::spawn_blocking(move || {
                                let guard = agent
                                    .lock()
                                    .map_err(|_| "agent mutex poisoned".to_string())?;
                                let mut sink = |_t: &str| {};
                                guard.handle_external(&external_id, &user_text, &mut sink)
                            })
                            .await
                            {
                                Ok(Ok(reply)) => {
                                    if !reply.trim().is_empty() {
                                        let body = json!({"content": reply});
                                        match discord_rest(
                                            "POST",
                                            &discord_channel_messages_url(&channel_id),
                                            &token,
                                            Some(&body),
                                        ) {
                                            Ok((st, _)) if st == 200 || st == 201 => {}
                                            Ok((st, _)) => {
                                                eprintln!("discord reply HTTP {}", st)
                                            }
                                            Err(e) => eprintln!("discord reply failed: {}", e),
                                        }
                                    }
                                }
                                Ok(Err(e)) => eprintln!("discord agent error: {}", e),
                                Err(e) => eprintln!("discord agent task failed: {}", e),
                            }
                        }
                    }
                    _ => {}
                }
            }
            7 => {
                return Ok("server requested reconnect (op 7)".to_string());
            }
            9 => {
                // Invalid session: drop resume state.
                session_id = None;
                seq = None;
                let payload = discord_identify_payload(token);
                tx.send(Message::Text(payload.to_string().into()))
                    .await
                    .map_err(|_| "discord ws send identify failed".to_string())?;
            }
            _ => {}
        }

        // Keep the heartbeat task's seq snapshot current, and watch
        // for a dead connection: if no ACK arrived within ~2 intervals
        // after HELLO, drop the session so we reconnect.
        if let Some(iv) = heartbeat_interval {
            let due = std::time::Duration::from_millis(iv.saturating_mul(2));
            if last_heartbeat_ack.elapsed() >= due {
                writer_task.abort();
                if let Some(h) = heartbeat_task.take() {
                    h.abort();
                }
                return Err("discord heartbeat ack timeout".to_string());
            }
        }
    }
}
/// Normalize one bridge `/messages` event into an Inbound, or None to
/// skip it. Only plain text messages count: the bridge sets
/// `hasMedia` for media events, and delivery receipts (`isDelivery` /
/// `deliveryStatus`) plus poll updates carry no user text for us.
/// `chatId` is the reply target and session key; `senderId` tells us
/// who sent it (already allowlist-filtered by the bridge).
pub fn parse_whatsapp_event(ev: &Value) -> Option<Inbound> {
    if ev
        .get("isDelivery")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return None;
    }
    if ev.get("deliveryStatus").is_some() {
        return None;
    }
    if ev
        .get("hasMedia")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return None;
    }
    let body = ev.get("body").and_then(|v| v.as_str())?;
    if body.trim().is_empty() {
        return None;
    }
    // Self-chat echoes of our own replies are dropped by the bridge;
    // a `fromMe` flag here means the owner talking to themselves —
    // keep those (bridge mode=self-chat relies on them).
    let chat_id = ev.get("chatId").and_then(|v| v.as_str())?;
    if chat_id.is_empty() {
        return None;
    }
    let user = ev
        .get("senderName")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            ev.get("senderId")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim_end_matches("@s.whatsapp.net")
                .trim_end_matches("@lid")
                .to_string()
        });
    Some(Inbound {
        platform: "whatsapp".to_string(),
        external_id: chat_id.to_string(),
        text: body.to_string(),
        user,
    })
}

/// URL of the bridge messages endpoint (drains the queue).
pub fn whatsapp_messages_url(base: &str) -> String {
    format!("{}/messages", base.trim_end_matches('/'))
}

/// URL of the bridge send endpoint.
pub fn whatsapp_send_url(base: &str) -> String {
    format!("{}/send", base.trim_end_matches('/'))
}

/// URL of the bridge health endpoint.
pub fn whatsapp_health_url(base: &str) -> String {
    format!("{}/health", base.trim_end_matches('/'))
}

/// One authenticated GET against the local bridge. Returns (status, body).
fn whatsapp_get(url: &str, token: &str) -> Result<(u16, String), String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(15)))
        .build()
        .new_agent();
    let resp = agent
        .get(url)
        .header("authorization", format!("Bearer {}", token))
        .call();
    match resp {
        Ok(r) => {
            let status = r.status().as_u16();
            let text = r
                .into_body()
                .read_to_string()
                .map_err(|e| format!("whatsapp read failed: {}", e))?;
            Ok((status, text))
        }
        Err(ureq::Error::StatusCode(code)) => Ok((code, String::new())),
        Err(e) => Err(format!("whatsapp request failed: {}", e)),
    }
}

/// One authenticated POST ({chatId, message}) against the bridge /send.
fn whatsapp_post_send(
    base: &str,
    token: &str,
    chat_id: &str,
    message: &str,
) -> Result<u16, String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build()
        .new_agent();
    let body = json!({"chatId": chat_id, "message": message});
    let resp = agent
        .post(&whatsapp_send_url(base))
        .header("authorization", format!("Bearer {}", token))
        .header("content-type", "application/json")
        .send(body.to_string().as_bytes());
    match resp {
        Ok(r) => Ok(r.status().as_u16()),
        Err(ureq::Error::StatusCode(code)) => Ok(code),
        Err(e) => Err(format!("whatsapp send failed: {}", e)),
    }
}

/// Live WhatsApp transport over the local Baileys bridge (default
/// `http://127.0.0.1:3000`): poll `GET /messages` (the bridge drains its
/// queue on every call and has already applied DM/group policy), run
/// each text message through the agent with a stable per-chat session,
/// reply with `POST /send`. The bearer token authenticates every
/// request and never appears in logs. Polls every `poll_secs`.
pub fn serve_whatsapp(
    agent: Agent,
    base: String,
    token: String,
    poll_secs: u64,
) -> Result<(), String> {
    let agent = agent;
    let poll = std::time::Duration::from_secs(poll_secs.max(1));
    eprintln!(
        "whatsapp bridge transport -> {} (poll {}s)",
        whatsapp_health_url(&base),
        poll.as_secs()
    );
    loop {
        let (status, text) = match whatsapp_get(&whatsapp_messages_url(&base), &token) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("whatsapp poll failed: {}; retrying", e);
                std::thread::sleep(poll);
                continue;
            }
        };
        if status != 200 {
            eprintln!("whatsapp poll HTTP {}; retrying", status);
            std::thread::sleep(poll);
            continue;
        }
        let events: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => {
                std::thread::sleep(poll);
                continue;
            }
        };
        let Some(arr) = events.as_array() else {
            std::thread::sleep(poll);
            continue;
        };
        for ev in arr {
            let Some(inb) = parse_whatsapp_event(ev) else {
                continue;
            };
            let external_id = format!("{}:{}", inb.platform, inb.external_id);
            let mut sink = |_t: &str| {};
            match agent.handle_external(&external_id, &inb.text, &mut sink) {
                Ok(reply) => {
                    if reply.trim().is_empty() {
                        continue;
                    }
                    match whatsapp_post_send(&base, &token, &inb.external_id, &reply) {
                        Ok(200) => {}
                        Ok(st) => eprintln!("whatsapp reply HTTP {}", st),
                        Err(e) => eprintln!("whatsapp reply failed: {}", e),
                    }
                }
                Err(e) => eprintln!("whatsapp agent error: {}", e),
            }
        }
        std::thread::sleep(poll);
    }
}

// ---------------------------------------------------------------------------
// Cron scheduler (strangler port of the Python cron ticker)
// ---------------------------------------------------------------------------
//
// Reads the Python store `~/.hermes/cron/jobs.json` (read-only — the
// Python gateway owns the file during the strangler phase) and executes
// due jobs every tick:
//   - `schedule.kind == "cron"`    : 5-field cron expr, evaluated in the
//                                     system LOCAL timezone (matches the
//                                     Python ticker; cron machines are
//                                     single-timezone by convention).
//   - `schedule.kind == "interval"`: every `schedule.minutes` minutes
//                                     since `last_run_at` (or creation).
//   - `schedule.kind == "once"`    : at `schedule.run_at` (RFC3339-ish).
// Execution mirrors the Python no_agent/script jobs and agent jobs:
//   - jobs with a `script` field run the script via `sh <script>`;
//   - otherwise the `prompt` runs through the agent loop and the reply
//     is delivered to the job's `deliver` target when it names a
//     platform we can reach (discord channel / whatsapp chat / telegram
//     chat), else printed to stderr (origin/local delivery).
// State (`last_run_at`, `next_run_at`) is tracked in OUR OWN store
// (`cron_state` table), never written back to the Python file.

/// One cron job as stored in the Python `cron/jobs.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct CronJob {
    pub id: String,
    pub name: String,
    pub schedule_kind: String,
    /// Cron expression for kind=cron; RFC3339-ish timestamp for kind=once.
    pub expr_or_run_at: String,
    /// Interval length in minutes for kind=interval (0 otherwise).
    pub interval_minutes: i64,
    pub enabled: bool,
    /// Agent prompt (empty for script-only jobs).
    pub prompt: String,
    /// Optional script path (run with `sh` when set).
    pub script: String,
    /// Optional delivery target (`origin`, `local`, `discord:<id>`,
    /// `whatsapp:<chatId>`, `telegram:<chatId>`).
    pub deliver: String,
}

/// Parse the Python `cron/jobs.json` document (`{"jobs": [...]}` or a
/// bare array). Jobs without an id are skipped.
pub fn parse_cron_jobs(doc: &Value) -> Vec<CronJob> {
    let arr = match doc {
        Value::Array(a) => a.clone(),
        Value::Object(_) => doc
            .get("jobs")
            .and_then(|j| j.as_array())
            .cloned()
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    let mut out = Vec::new();
    for j in arr.iter() {
        let id = j
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if id.is_empty() {
            continue;
        }
        let sched = j.get("schedule");
        let kind = sched
            .and_then(|s| s.get("kind"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let expr_or_run_at = match kind.as_str() {
            "cron" => sched
                .and_then(|s| s.get("expr"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            "once" => sched
                .and_then(|s| s.get("run_at"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        let interval_minutes = sched
            .and_then(|s| s.get("minutes"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        out.push(CronJob {
            id,
            name: j
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            schedule_kind: kind,
            expr_or_run_at,
            interval_minutes,
            enabled: j.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
            prompt: j
                .get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            script: j
                .get("script")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            deliver: j
                .get("deliver")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        });
    }
    out
}

/// Minimal 5-field cron matcher: `minute hour dom month dow`.
/// Supports `*`, `*/n`, lists `a,b`, ranges `a-b`, and `a-b/n`.
/// Day-of-month/day-of-week use classic cron OR semantics (when both
/// are restricted, a match in either fires). Day-of-week 7 == Sunday.
pub fn cron_matches(expr: &str, minute: u32, hour: u32, dom: u32, month: u32, dow: u32) -> bool {
    let f: Vec<&str> = expr.split_whitespace().collect();
    if f.len() != 5 {
        return false;
    }
    let m = field_matches(f[0], minute, 0, 59);
    let h = field_matches(f[1], hour, 0, 23);
    let dom_ok = field_matches(f[2], dom, 1, 31);
    let mon_ok = field_matches(f[3], month, 1, 12);
    let dow_ok = field_matches(f[4], dow % 7, 0, 6) || field_matches(f[4], dow, 0, 7);
    let dom_restricted = f[2] != "*";
    let dow_restricted = f[4] != "*";
    let day_ok = if dom_restricted && dow_restricted {
        dom_ok || dow_ok
    } else {
        dom_ok && dow_ok
    };
    m && h && mon_ok && day_ok
}

fn field_matches(spec: &str, value: u32, lo: u32, hi: u32) -> bool {
    spec.split(',').any(|part| {
        let (base, step) = match part.split_once('/') {
            Some((b, s)) => (b, s.trim().parse::<u32>().unwrap_or(1)),
            None => (part, 1),
        };
        if step == 0 {
            return false;
        }
        let (a, b) = if base == "*" {
            (lo, hi)
        } else if let Some((x, y)) = base.split_once('-') {
            match (x.trim().parse::<u32>(), y.trim().parse::<u32>()) {
                (Ok(x), Ok(y)) => (x, y),
                _ => return false,
            }
        } else {
            match base.trim().parse::<u32>() {
                Ok(v) => {
                    if step == 1 {
                        return value == v;
                    }
                    (v, v)
                }
                Err(_) => return false,
            }
        };
        if value < a || value > b {
            return false;
        }
        (value - a).is_multiple_of(step)
    })
}

/// Local broken-down time from a Unix timestamp, via `std` only.
/// Uses the libc localtime through `/etc/localtime`-aware arithmetic:
/// we read the TZ offset by shelling out is overkill — instead use
/// `date` is also overkill. Ponytail: compute UTC fields from the
/// timestamp, then convert to local by reading the offset from the
/// `TZ` handling in libc via a tiny `extern "C"` localtime_r call.
#[derive(Debug, Clone, Copy)]
pub struct LocalTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    /// Seconds within the minute (kept for completeness; currently
    /// unused by the scheduler — `#[allow(dead_code)]` silences clippy).
    #[allow(dead_code)]
    pub second: u32,
    /// 0 = Sunday .. 6 = Saturday.
    pub weekday: u32,
}

#[repr(C)]
struct CTm {
    tm_year: i32,
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_mday_yday: i32,
    tm_wday: i32,
    tm_isdst: i32,
    tm_gmtoff: i64,
    tm_zone: *const u8,
}

extern "C" {
    fn localtime_r(timep: *const i64, result: *mut CTm) -> *mut CTm;
}

/// Local time for `ts` (seconds since epoch) using libc localtime_r.
pub fn local_time(ts: i64) -> LocalTime {
    let mut tm = CTm {
        tm_year: 0,
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_mday_yday: 0,
        tm_wday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    let t = ts;
    unsafe {
        localtime_r(&t as *const i64, &mut tm as *mut CTm);
    }
    LocalTime {
        year: tm.tm_year as i64 + 1900,
        month: (tm.tm_mon + 1) as u32,
        day: tm.tm_mday as u32,
        hour: tm.tm_hour as u32,
        minute: tm.tm_min as u32,
        second: tm.tm_sec as u32,
        weekday: tm.tm_wday as u32,
    }
}

/// Parse an RFC3339 timestamp (`YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM]`)
/// into Unix seconds (UTC). Returns None on malformed input.
pub fn parse_rfc3339(s: &str) -> Option<i64> {
    let s = s.trim();
    // Date part.
    let (date, rest) = s.split_once('T').or_else(|| s.split_once(' '))?;
    let mut dparts = date.split('-');
    let year: i64 = dparts.next()?.parse().ok()?;
    let month: u32 = dparts.next()?.parse().ok()?;
    let day: u32 = dparts.next()?.parse().ok()?;
    if dparts.next().is_some() {
        return None;
    }
    // Time part (strip fractional seconds and zone suffix).
    let mut time = rest;
    let mut offset_secs: i64 = 0;
    if let Some(stripped) = time.strip_suffix('Z') {
        time = stripped;
    } else if let Some(idx) = time.rfind('+') {
        let zone = &time[idx + 1..];
        if zone.contains(':') {
            let (h, m) = zone.split_once(':')?;
            let hh: i64 = h.parse().ok()?;
            let mm: i64 = m.parse().ok()?;
            offset_secs = hh * 3600 + mm * 60;
            time = &time[..idx];
        }
    } else if let Some(idx) = time.rfind('-') {
        // Ambiguity: '-' appears in the zone offset only after the time.
        let zone = &time[idx + 1..];
        if zone.contains(':') && zone.len() <= 6 {
            let (h, m) = zone.split_once(':')?;
            let hh: i64 = h.parse().ok()?;
            let mm: i64 = m.parse().ok()?;
            offset_secs = -(hh * 3600 + mm * 60);
            time = &time[..idx];
        }
    }
    if let Some((t, _frac)) = time.split_once('.') {
        time = t;
    }
    let mut tparts = time.split(':');
    let hour: i64 = tparts.next()?.parse().ok()?;
    let minute: i64 = tparts.next()?.parse().ok()?;
    let second: i64 = tparts.next().map(|p| p.parse().unwrap_or(0)).unwrap_or(0);
    // Days since epoch (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as i64;
    let mp = (month + 9) % 12;
    let doy = (153 * mp as i64 + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86400 + hour * 3600 + minute * 60 + second - offset_secs)
}

/// Is this job due at `now_ts` given its last recorded run?
///   - cron exprs fire when the CURRENT local minute matches (the
///     ticker ticks every ~20s and dedupes via cron_state within the
///     same minute using last_run_at's minute).
///   - intervals fire when `now - last >= minutes*60`; a never-run
///     interval job fires immediately (matches Python behavior of
///     running on first tick after creation for short intervals —
///     to avoid a thundering herd on first deploy, never-run jobs
///     wait one interval from store-open time via `first_seen`).
///   - `once` fires when now >= run_at.
pub fn cron_due(job: &CronJob, now_ts: i64, last_run: Option<f64>, first_seen_ts: i64) -> bool {
    if !job.enabled {
        return false;
    }
    match job.schedule_kind.as_str() {
        "cron" => {
            let lt = local_time(now_ts);
            if !cron_matches(
                &job.expr_or_run_at,
                lt.minute,
                lt.hour,
                lt.day,
                lt.month,
                lt.weekday,
            ) {
                return false;
            }
            // Same-minute dedup: already ran this minute?
            if let Some(lr) = last_run {
                let ll = local_time(lr as i64);
                if ll.year == lt.year
                    && ll.month == lt.month
                    && ll.day == lt.day
                    && ll.hour == lt.hour
                    && ll.minute == lt.minute
                {
                    return false;
                }
            }
            true
        }
        "interval" => {
            if job.interval_minutes <= 0 {
                return false;
            }
            let anchor = last_run.unwrap_or(first_seen_ts as f64);
            now_ts as f64 - anchor >= job.interval_minutes as f64 * 60.0
        }
        "once" => match parse_rfc3339(&job.expr_or_run_at) {
            Some(t) => now_ts >= t && last_run.is_none(),
            None => false,
        },
        _ => false,
    }
}

/// Deliver a cron result to the job's target. Recognized targets:
/// `discord:<channel_id>`, `whatsapp:<chatId>`, `telegram:<chat_id>`
/// (with tokens/base from the environment, resolved by the caller via
/// `delivery_tokens`); anything else (`origin`, `local`, empty) is
/// printed to stderr. Delivery failures are logged, never fatal.
pub struct DeliveryTokens {
    pub discord_bot_token: String,
    pub whatsapp_base: String,
    pub whatsapp_bridge_token: String,
    pub telegram_bot_token: String,
}

pub fn cron_deliver(job: &CronJob, text: &str, tokens: &DeliveryTokens) {
    let deliver = job.deliver.trim();
    if deliver.is_empty() || deliver == "local" || deliver == "origin" {
        eprintln!("[cron {}] {}", job.id, text);
        return;
    }
    if let Some(channel) = deliver.strip_prefix("discord:") {
        if tokens.discord_bot_token.is_empty() {
            eprintln!(
                "[cron {}] discord deliver skipped (no token): {}",
                job.id, text
            );
            return;
        }
        let body = json!({"content": text});
        match discord_rest(
            "POST",
            &discord_channel_messages_url(channel),
            &tokens.discord_bot_token,
            Some(&body),
        ) {
            Ok((st, _)) if st == 200 || st == 201 => {}
            Ok((st, _)) => eprintln!("[cron {}] discord deliver HTTP {}", job.id, st),
            Err(e) => eprintln!("[cron {}] discord deliver failed: {}", job.id, e),
        }
        return;
    }
    if let Some(chat) = deliver.strip_prefix("whatsapp:") {
        if tokens.whatsapp_bridge_token.is_empty() {
            eprintln!(
                "[cron {}] whatsapp deliver skipped (no bridge token): {}",
                job.id, text
            );
            return;
        }
        match whatsapp_post_send(
            &tokens.whatsapp_base,
            &tokens.whatsapp_bridge_token,
            chat,
            text,
        ) {
            Ok(200) => {}
            Ok(st) => eprintln!("[cron {}] whatsapp deliver HTTP {}", job.id, st),
            Err(e) => eprintln!("[cron {}] whatsapp deliver failed: {}", job.id, e),
        }
        return;
    }
    if let Some(chat) = deliver.strip_prefix("telegram:") {
        if tokens.telegram_bot_token.is_empty() {
            eprintln!(
                "[cron {}] telegram deliver skipped (no token): {}",
                job.id, text
            );
            return;
        }
        let body = json!({"chat_id": chat, "text": text});
        match telegram_send_status(&tokens.telegram_bot_token, "sendMessage", &body) {
            Ok(200) => {}
            Ok(st) => eprintln!("[cron {}] telegram deliver HTTP {}", job.id, st),
            Err(e) => eprintln!("[cron {}] telegram deliver failed: {}", job.id, e),
        }
        return;
    }
    eprintln!("[cron {}] {}", job.id, text);
}

/// Run one cron job: script jobs via `sh <script>`, prompt jobs through
/// the agent. Returns the output text to deliver.
fn cron_run_job(job: &CronJob, agent: &mut Agent) -> Result<String, String> {
    if !job.script.trim().is_empty() {
        let out = std::process::Command::new("sh")
            .arg(&job.script)
            .output()
            .map_err(|e| format!("spawn script {}: {}", job.script, e))?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if out.status.success() {
            Ok(if stdout.trim().is_empty() {
                stderr
            } else {
                stdout
            })
        } else {
            Err(format!(
                "script {} exited {}: {}",
                job.script,
                out.status,
                if stderr.trim().is_empty() {
                    stdout
                } else {
                    stderr
                }
            ))
        }
    } else if !job.prompt.trim().is_empty() {
        let external_id = format!("cron:{}", job.id);
        let mut sink = |_t: &str| {};
        agent.handle_external(&external_id, &job.prompt, &mut sink)
    } else {
        Ok(String::new())
    }
}

/// Cron ticker: re-read `jobs_path` every tick, execute due jobs, record
/// state in our own store. Runs forever (Ctrl-C / SIGTERM to stop).
pub fn serve_cron(
    agent: Agent,
    jobs_path: std::path::PathBuf,
    tokens: DeliveryTokens,
    tick_secs: u64,
) -> Result<(), String> {
    let mut agent = agent;
    let tick = std::time::Duration::from_secs(tick_secs.max(5));
    let first_seen = now_unix();
    eprintln!(
        "cron ticker -> {} (tick {}s)",
        jobs_path.display(),
        tick.as_secs()
    );
    loop {
        let now = now_unix();
        let jobs = match std::fs::read_to_string(&jobs_path) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(doc) => parse_cron_jobs(&doc),
                Err(e) => {
                    eprintln!("cron: jobs.json parse failed: {}", e);
                    Vec::new()
                }
            },
            Err(e) => {
                eprintln!("cron: cannot read {}: {}", jobs_path.display(), e);
                Vec::new()
            }
        };
        for job in &jobs {
            let last = agent.store.cron_last_run(&job.id).unwrap_or(None);
            if !cron_due(job, now, last, first_seen) {
                continue;
            }
            eprintln!(
                "cron: running job {} ({})",
                job.id,
                if job.name.is_empty() {
                    &job.id
                } else {
                    &job.name
                }
            );
            match cron_run_job(job, &mut agent) {
                Ok(out) => {
                    if !out.trim().is_empty() {
                        cron_deliver(job, &out, &tokens);
                    }
                    let _ = agent.store.cron_record_run(&job.id, now as f64, None);
                }
                Err(e) => {
                    eprintln!("cron: job {} failed: {}", job.id, e);
                    let _ = agent.store.cron_record_run(&job.id, now as f64, None);
                }
            }
        }
        std::thread::sleep(tick);
    }
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
