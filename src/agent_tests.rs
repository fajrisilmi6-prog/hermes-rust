//! Self-checks for the agent core (`src/agent.rs`), wired into `cargo test`.
//!
//! A fake OpenAI-compatible upstream is served from a `TcpListener` so the
//! full loop — streaming SSE parse, tool dispatch, persistence — is
//! exercised end to end without a real provider.

use crate::agent::*;
use std::io::{Read, Write};
use std::net::TcpListener;

#[test]
fn parse_sse_collects_content_and_tools() {
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n\
               data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n\
               data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/hostname\\\"}\"}}]}}]}\n\n\
               data: [DONE]\n\n";
    let mut streamed = String::new();
    let (content, calls, err) = parse_sse(sse, &mut |t| streamed.push_str(t));
    assert!(err.is_empty(), "err: {}", err);
    assert_eq!(content, "Hello");
    assert_eq!(streamed, "Hello");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "read_file");
    assert_eq!(calls[0].id, "call_1");
    assert!(calls[0].function.arguments.contains("/etc/hostname"));
}

#[test]
fn decode_chunks_handles_split_frames() {
    let mut pending: Vec<u8> = b"5\r\nhello".to_vec();
    let mut out: Vec<u8> = Vec::new();
    assert!(!decode_chunks(&mut pending, &mut out).unwrap());
    assert!(out.is_empty());
    pending.extend_from_slice(b"\r\n0\r\n\r\n");
    assert!(decode_chunks(&mut pending, &mut out).unwrap());
    assert_eq!(String::from_utf8_lossy(&out), "hello");
}

#[test]
fn dispatch_read_file_and_exec() {
    let dir = std::env::temp_dir().join(format!("hrust-dispatch-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let p = dir.join("probe.txt");
    std::fs::write(&p, "rust-agent-probe").unwrap();
    let call = ToolCall {
        id: "c1".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "read_file".into(),
            arguments: format!("{{\"path\":\"{}\"}}", p.display()),
        },
    };
    assert!(dispatch_tool(&call).contains("rust-agent-probe"));

    let exec_call = ToolCall {
        id: "c2".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "exec".into(),
            arguments: "{\"command\":\"echo rust-exec-ok\"}".into(),
        },
    };
    let out = dispatch_tool(&exec_call);
    assert!(out.contains("rust-exec-ok"), "got: {}", out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn store_roundtrip_persists_messages() {
    let dir = std::env::temp_dir().join(format!("hrust-store-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let store = Store::open(&dir.join("t.db")).unwrap();
    let sid = store.create_session("probe title").unwrap();
    store
        .append(
            &sid,
            &Message {
                role: "user".into(),
                content: Some("hello rust".into()),
                tool_calls: None,
                tool_call_id: None,
                created_at: None,
            },
        )
        .unwrap();
    store
        .append(
            &sid,
            &Message {
                role: "assistant".into(),
                content: Some("hi from rust".into()),
                tool_calls: None,
                tool_call_id: None,
                created_at: None,
            },
        )
        .unwrap();
    assert_eq!(store.session_count().unwrap(), 1);
    let hist = store.history(&sid).unwrap();
    assert_eq!(hist.len(), 2);
    assert_eq!(hist[0].content.as_deref(), Some("hello rust"));
    assert_eq!(hist[1].content.as_deref(), Some("hi from rust"));
    assert_eq!(store.list_sessions(5).unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Read one full HTTP request: headers up to CRLFCRLF, then exactly
/// Content-Length body bytes. Reading only once truncated the body and
/// the socket close sent RST before the client finished writing.
fn read_request(s: &mut std::net::TcpStream) -> String {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        let n = s.read(&mut chunk).unwrap();
        if n == 0 {
            break None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break Some(pos + 4);
        }
    };
    let Some(hend) = header_end else {
        return String::from_utf8_lossy(&buf).to_string();
    };
    let headers = String::from_utf8_lossy(&buf[..hend]).to_string();
    let mut want = 0usize;
    for line in headers.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            want = v.trim().parse().unwrap_or(0);
        }
    }
    while buf.len() < hend + want {
        let n = s.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    String::from_utf8_lossy(&buf).to_string()
}

/// Fake OpenAI-compatible upstream: first request returns a tool_call
/// SSE stream, second request returns the final answer. Drives the
/// real Agent loop end to end over TCP.
#[test]
fn fake_upstream_loop() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let body1 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/hostname\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n";
        let body2 = "data: {\"choices\":[{\"delta\":{\"content\":\"hostname read ok\"}}]}\n\ndata: [DONE]\n\n";
        for (i, body) in [body1, body2].iter().enumerate() {
            let (mut c, _sid) = listener.accept().unwrap();
            c.set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            let req = read_request(&mut c);
            assert!(
                req.contains("POST /v1/chat/completions"),
                "req {}: {}",
                i,
                req
            );
            assert!(req.contains("\"stream\":true"), "req {}: {}", i, req);
            if i == 1 {
                assert!(
                    req.contains("\"role\":\"tool\""),
                    "second req must carry tool result: {}",
                    req
                );
            }
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                body.len(),
                body
            );
            c.write_all(resp.as_bytes()).unwrap();
            let _ = c.flush();
        }
    });

    let dir = std::env::temp_dir().join(format!("hrust-loop-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let cfg = AgentConfig {
        base_url: format!("http://127.0.0.1:{}/v1", port),
        api_key: "test-key".into(),
        model: "fake-model".into(),
    };
    let store = Store::open(&dir.join("loop.db")).unwrap();
    let agent = Agent::new(cfg, store);
    let mut streamed = String::new();
    let sid = agent
        .run_prompt(None, "read /etc/hostname please", &mut |t| {
            streamed.push_str(t)
        })
        .unwrap();
    handle.join().unwrap();
    assert!(
        streamed.contains("hostname read ok"),
        "streamed: {}",
        streamed
    );
    let hist = agent.store.history(&sid).unwrap();
    let roles: Vec<&str> = hist.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, vec!["user", "assistant", "tool", "assistant"]);
    assert!(hist[3].content.as_deref() == Some("hostname read ok"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression: a non-200 JSON error body (e.g. 9Router "Missing API
/// key") must surface as Err, not as a silently blank assistant answer.
#[test]
fn http_error_surfaces_not_blank_answer() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let (mut c, _) = listener.accept().unwrap();
        c.set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .unwrap();
        let _req = read_request(&mut c);
        let body = "{\"error\":{\"message\":\"Missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}";
        let resp = format!(
            "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        c.write_all(resp.as_bytes()).unwrap();
        let _ = c.flush();
    });
    let dir = std::env::temp_dir().join(format!("hrust-401-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let cfg = AgentConfig {
        base_url: format!("http://127.0.0.1:{}/v1", port),
        api_key: String::new(),
        model: "fake-model".into(),
    };
    let store = Store::open(&dir.join("loop.db")).unwrap();
    let agent = Agent::new(cfg, store);
    let mut streamed = String::new();
    let err = agent
        .run_prompt(None, "hello", &mut |t| streamed.push_str(t))
        .unwrap_err();
    handle.join().unwrap();
    assert!(err.contains("401"), "err should carry HTTP status: {}", err);
    assert!(
        err.contains("Missing API key"),
        "err should carry upstream message: {}",
        err
    );
    assert!(
        streamed.is_empty(),
        "nothing should stream on error: {}",
        streamed
    );
    assert_eq!(agent.store.session_count().unwrap(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn config_yaml_parses_model_block() {
    let text = r#"
model:
  default: AGY
  provider: custom
  base_url: http://localhost:20128/v1
  api_key: sk-secret
custom_providers:
  - name: AGY9Router
"#;
    let (b, k, m, _ke) = parse_config_yaml(text).unwrap();
    assert_eq!(b, "http://localhost:20128/v1");
    assert_eq!(k, "sk-secret");
    assert_eq!(m, "AGY");
}

#[test]
fn config_yaml_quotes_and_missing_block() {
    let text = "model:\n  default: 'my-model'\n  base_url: \"http://h:1/v1\" # comment\n  api_key: key # trailing\n";
    let (b, k, m, _ke) = parse_config_yaml(text).unwrap();
    assert_eq!(m, "my-model");
    assert_eq!(b, "http://h:1/v1");
    assert_eq!(k, "key");
    assert!(parse_config_yaml("other:\n  default: x\n").is_none());
}

#[test]
fn resolve_config_env_wins_then_yaml_then_defaults() {
    let yaml = Some((
        "http://yaml:9/v1".into(),
        "yaml-key".into(),
        "yaml-model".into(),
        String::new(),
    ));
    let c = resolve_config(
        Some("http://env:1/v1".into()),
        None,
        Some("env-model".into()),
        yaml.clone(),
    );
    assert_eq!(c.base_url, "http://env:1/v1");
    assert_eq!(c.api_key, "yaml-key");
    assert_eq!(c.model, "env-model");
    let c = resolve_config(None, None, None, yaml);
    assert_eq!(c.base_url, "http://yaml:9/v1");
    assert_eq!(c.model, "yaml-model");
    assert_eq!(c.api_key, "yaml-key");
    let c = resolve_config(None, None, None, None);
    assert_eq!(c.base_url, "http://127.0.0.1:20128/v1");
    assert_eq!(c.model, "gpt-5.5");
    assert!(c.api_key.is_empty());
}

#[test]
fn config_yaml_picks_key_env_from_matching_provider() {
    let text = r#"
model:
  default: AGY
  base_url: http://localhost:20128/v1
  api_key: stale-key-in-yaml
custom_providers:
  - name: other
    base_url: http://elsewhere:9/v1
    key_env: OTHER_KEY
  - name: AGY9Router
    base_url: http://localhost:20128/v1
    key_env: LIVE_KEY
"#;
    let (_b, _k, _m, ke) = parse_config_yaml(text).unwrap();
    assert_eq!(ke, "LIVE_KEY");
}

#[test]
fn dotenv_key_reads_env_file() {
    let dir = std::env::temp_dir().join(format!("hrust-dotenv-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(
        dir.join(".env"),
        "FOO=bar\n# comment\nLIVE_KEY=\"fresh-value\"\nexport OTHER=zzz\n",
    )
    .unwrap();
    assert_eq!(dotenv_key(&dir, "LIVE_KEY").as_deref(), Some("fresh-value"));
    assert!(dotenv_key(&dir, "MISSING").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gateway_parses_telegram_and_generic_shapes() {
    use crate::gateway::parse_inbound;
    // Telegram Bot API update shape.
    let tg = r#"{"update_id":1,"message":{"message_id":9,"from":{"id":42,"username":"fajri"},"chat":{"id":12345,"type":"private"},"text":"halo dari telegram"}}"#;
    let inb = parse_inbound(tg.as_bytes()).unwrap();
    assert_eq!(inb.platform, "telegram");
    assert_eq!(inb.external_id, "12345");
    assert_eq!(inb.text, "halo dari telegram");
    assert_eq!(inb.user, "fajri");

    // Generic bridge shape (what local bridges send).
    let g = r#"{"platform":"discord","external_id":"chan-7","text":"ping","user":"fajri"}"#;
    let inb = parse_inbound(g.as_bytes()).unwrap();
    assert_eq!(inb.platform, "discord");
    assert_eq!(inb.external_id, "chan-7");
    assert_eq!(inb.text, "ping");

    // Junk and text-less payloads are rejected.
    assert!(parse_inbound(b"not json").is_none());
    assert!(parse_inbound(br#"{"message":{"chat":{"id":1}}}"#).is_none());
}

#[test]
fn store_maps_external_ids_to_stable_sessions() {
    let dir = std::env::temp_dir().join(format!("hrust-gwmap-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let store = Store::open(&dir.join("gw.db")).unwrap();
    let a = store.session_for_external("telegram:12345").unwrap();
    let a2 = store.session_for_external("telegram:12345").unwrap();
    assert_eq!(a, a2, "same external id must map to the same session");
    let b = store.session_for_external("discord:chan-7").unwrap();
    assert_ne!(a, b, "different platforms/chats must not collide");
    let count = store.session_count().unwrap();
    assert_eq!(count, 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn telegram_urls_and_poll_parse() {
    use crate::gateway::{telegram_send_url, telegram_updates_url};
    let u = telegram_updates_url("TOK", 42, 30);
    assert!(
        u.starts_with("https://api.telegram.org/botTOK/getUpdates?"),
        "{}",
        u
    );
    assert!(u.contains("offset=42"), "{}", u);
    assert!(u.contains("timeout=30"), "{}", u);
    assert_eq!(
        telegram_send_url("TOK"),
        "https://api.telegram.org/botTOK/sendMessage"
    );

    // getUpdates result shape -> next offset advances past the last id.
    let body = r#"{"ok":true,"result":[{"update_id":10,"message":{"chat":{"id":7},"text":"a"}},{"update_id":11,"message":{"chat":{"id":7},"text":"b"}}]}"#;
    let v: serde_json::Value = serde_json::from_str(body).unwrap();
    let mut next = 0i64;
    for u in v["result"].as_array().unwrap() {
        let id = u["update_id"].as_i64().unwrap();
        next = next.max(id + 1);
    }
    assert_eq!(next, 12);
}

#[test]
fn discord_payloads_and_message_parse() {
    use crate::gateway::{
        discord_channel_messages_url, discord_gateway_bot_url, discord_heartbeat_payload,
        discord_identify_payload, discord_resume_payload, discord_ws_url_from,
        parse_discord_message_create,
    };
    assert_eq!(
        discord_gateway_bot_url("T"),
        "https://discord.com/api/v10/gateway/bot"
    );
    let idf = discord_identify_payload("T");
    assert_eq!(idf["op"], 2);
    assert_eq!(idf["d"]["token"], "T");
    assert!(idf["d"]["intents"].as_i64().unwrap() > 0);
    let res = discord_resume_payload("T", "sess-1", Some(42));
    assert_eq!(res["op"], 6);
    assert_eq!(res["d"]["session_id"], "sess-1");
    assert_eq!(res["d"]["seq"], 42);
    assert_eq!(discord_heartbeat_payload(Some(7))["d"], 7);
    assert_eq!(
        discord_channel_messages_url("999"),
        "https://discord.com/api/v10/channels/999/messages"
    );
    let gw: serde_json::Value =
        serde_json::from_str(r#"{"url":"wss://gateway.discord.gg","shards":1}"#).unwrap();
    assert_eq!(
        discord_ws_url_from(&gw).as_deref(),
        Some("wss://gateway.discord.gg")
    );

    // MESSAGE_CREATE from a human in a channel.
    let ev: serde_json::Value = serde_json::from_str(
        r#"{"op":0,"t":"MESSAGE_CREATE","s":5,"d":{"id":"111","channel_id":"chan-9","content":"halo discord","author":{"id":"user-1","username":"fajri","bot":false}}}"#,
    )
    .unwrap();
    let inb = parse_discord_message_create(&ev, "bot-1").unwrap();
    assert_eq!(inb.platform, "discord");
    assert_eq!(inb.external_id, "chan-9");
    assert_eq!(inb.text, "halo discord");
    assert_eq!(inb.user, "fajri");

    // Own messages and other bots are ignored.
    let own: serde_json::Value = serde_json::from_str(
        r#"{"op":0,"t":"MESSAGE_CREATE","d":{"channel_id":"c","content":"hi","author":{"id":"bot-1","username":"hermes-rust","bot":true}}}"#,
    )
    .unwrap();
    assert!(parse_discord_message_create(&own, "bot-1").is_none());
    let other_bot: serde_json::Value = serde_json::from_str(
        r#"{"op":0,"t":"MESSAGE_CREATE","d":{"channel_id":"c","content":"hi","author":{"id":"x","username":"other","bot":true}}}"#,
    )
    .unwrap();
    assert!(parse_discord_message_create(&other_bot, "bot-1").is_none());

    // Non-message events are ignored.
    let ready: serde_json::Value =
        serde_json::from_str(r#"{"op":0,"t":"READY","d":{"session_id":"s"}}"#).unwrap();
    assert!(parse_discord_message_create(&ready, "").is_none());
}

#[test]
fn whatsapp_event_parse_and_urls() {
    use crate::gateway::{
        parse_whatsapp_event, whatsapp_health_url, whatsapp_messages_url, whatsapp_send_url,
    };
    assert_eq!(
        whatsapp_messages_url("http://127.0.0.1:3000/"),
        "http://127.0.0.1:3000/messages"
    );
    assert_eq!(
        whatsapp_send_url("http://127.0.0.1:3000"),
        "http://127.0.0.1:3000/send"
    );
    assert_eq!(
        whatsapp_health_url("http://127.0.0.1:3000"),
        "http://127.0.0.1:3000/health"
    );

    // Plain DM text from a human.
    let ev: serde_json::Value = serde_json::from_str(
        r#"{"messageId":"m1","chatId":"62812@s.whatsapp.net","senderId":"62812@s.whatsapp.net","senderName":"Fajri","isGroup":false,"body":"halo wa","hasMedia":false,"timestamp":1}"#,
    )
    .unwrap();
    let inb = parse_whatsapp_event(&ev).unwrap();
    assert_eq!(inb.platform, "whatsapp");
    assert_eq!(inb.external_id, "62812@s.whatsapp.net");
    assert_eq!(inb.text, "halo wa");
    assert_eq!(inb.user, "Fajri");

    // Group message: chatId is the reply target.
    let grp: serde_json::Value = serde_json::from_str(
        r#"{"messageId":"m2","chatId":"120363@g.us","senderId":"62899@s.whatsapp.net","body":"halo grup","hasMedia":false}"#,
    )
    .unwrap();
    let inb = parse_whatsapp_event(&grp).unwrap();
    assert_eq!(inb.external_id, "120363@g.us");
    assert_eq!(inb.user, "62899");

    // Media, delivery receipts, empty and keyless events are skipped.
    let media: serde_json::Value =
        serde_json::from_str(r#"{"chatId":"c@s.whatsapp.net","body":"","hasMedia":true}"#).unwrap();
    assert!(parse_whatsapp_event(&media).is_none());
    let receipt: serde_json::Value =
        serde_json::from_str(r#"{"chatId":"c@s.whatsapp.net","body":"ok","isDelivery":true}"#)
            .unwrap();
    assert!(parse_whatsapp_event(&receipt).is_none());
    let blank: serde_json::Value =
        serde_json::from_str(r#"{"chatId":"c@s.whatsapp.net","body":"  "}"#).unwrap();
    assert!(parse_whatsapp_event(&blank).is_none());
    let no_chat: serde_json::Value = serde_json::from_str(r#"{"body":"hi"}"#).unwrap();
    assert!(parse_whatsapp_event(&no_chat).is_none());
}

#[test]
fn cron_parse_match_and_rfc3339() {
    use crate::gateway::{cron_due, cron_matches, parse_cron_jobs, parse_rfc3339, CronJob};
    // 2026-12-07 19:05:00 +07:00 == 2026-12-07T12:05:00Z
    assert_eq!(parse_rfc3339("2026-12-07T12:05:00Z"), Some(1_796_645_100));
    assert_eq!(
        parse_rfc3339("2026-12-07T19:05:00+07:00"),
        Some(1_796_645_100)
    );
    assert_eq!(
        parse_rfc3339("2026-12-07T19:05:00.500+07:00"),
        Some(1_796_645_100)
    );
    assert_eq!(parse_rfc3339("garbage"), None);
    assert!(parse_rfc3339("2026-13-45T99:99:99Z").is_some()); // lenient parse, no crash

    // cron exprs: minute hour dom month dow
    assert!(cron_matches("0 0,6,12,18 * * *", 0, 6, 7, 12, 1));
    assert!(!cron_matches("0 0,6,12,18 * * *", 0, 7, 7, 12, 1));
    assert!(cron_matches("*/15 * * * *", 30, 3, 7, 12, 1));
    assert!(!cron_matches("*/15 * * * *", 31, 3, 7, 12, 1));
    assert!(cron_matches("0 9-17 * * 1-5", 0, 10, 7, 12, 3)); // Wed 10:00
    assert!(!cron_matches("0 9-17 * * 1-5", 0, 10, 7, 12, 0)); // Sun 10:00
    assert!(cron_matches("0 0 1 * *", 0, 0, 1, 12, 4));
    assert!(!cron_matches("0 0 1 * *", 0, 0, 2, 12, 4));
    assert!(!cron_matches("bad expr", 0, 0, 1, 1, 1));

    let doc: serde_json::Value = serde_json::from_str(
        r#"{"jobs":[
          {"id":"a1","name":"every 2h","schedule":{"kind":"interval","minutes":120},"enabled":true,"prompt":"p","deliver":"discord:123"},
          {"id":"b2","name":"daily","schedule":{"kind":"cron","expr":"0 0 * * *"},"enabled":false,"script":"/tmp/x.sh"},
          {"id":"c3","schedule":{"kind":"once","run_at":"2026-12-07T12:05:00Z"},"enabled":true,"prompt":"once!"}
        ]}"#,
    )
    .unwrap();
    let jobs = parse_cron_jobs(&doc);
    assert_eq!(jobs.len(), 3);
    assert_eq!(jobs[0].interval_minutes, 120);
    assert_eq!(jobs[0].deliver, "discord:123");
    assert!(jobs[1].schedule_kind == "cron" && !jobs[1].enabled);
    assert_eq!(jobs[2].expr_or_run_at, "2026-12-07T12:05:00Z");

    let mk = |kind: &str, expr: &str, mins: i64, en: bool| CronJob {
        id: "t".into(),
        name: String::new(),
        schedule_kind: kind.into(),
        expr_or_run_at: expr.into(),
        interval_minutes: mins,
        enabled: en,
        prompt: "p".into(),
        script: String::new(),
        deliver: String::new(),
    };
    // interval: not due at first_seen, due after interval, not again right after
    let iv = mk("interval", "", 120, true);
    assert!(!cron_due(&iv, 1_796_645_100, None, 1_796_645_100));
    assert!(cron_due(&iv, 1_796_645_100 + 7200, None, 1_796_645_100));
    assert!(!cron_due(
        &iv,
        1_796_645_100 + 7300,
        Some((1_796_645_100 + 7200) as f64),
        1_796_645_100
    ));
    // once: due at run_at, not after it ran
    let once = mk("once", "2026-12-07T12:05:00Z", 0, true);
    assert!(cron_due(&once, 1_796_645_100, None, 0));
    assert!(!cron_due(&once, 1_796_645_100, Some(1_796_645_100.0), 0));
    // disabled never due
    assert!(!cron_due(
        &mk("interval", "", 1, false),
        9_999_999_999,
        None,
        0
    ));
}

#[test]
fn skills_scan_parse_and_load() {
    use crate::skills::{load_skill_body, parse_frontmatter, scan_skills, skill_body};
    let md =
        "---\nname: demo-skill\ndescription: Use for demo things.\n---\n\n# Demo\n\nBody text.\n";
    let (name, desc) = parse_frontmatter(md, "fallback");
    assert_eq!(name, "demo-skill");
    assert_eq!(desc, "Use for demo things.");
    assert_eq!(skill_body(md), "# Demo\n\nBody text.");

    // No frontmatter: name falls back to dir name, description empty.
    let (n2, d2) = parse_frontmatter("# Plain\n", "plain-skill");
    assert_eq!(n2, "plain-skill");
    assert_eq!(d2, "");

    // Scan a temp tree: flat + one nested category level.
    let base = std::path::PathBuf::from(format!("/tmp/hr-skills-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("demo-skill")).unwrap();
    std::fs::create_dir_all(base.join("cat").join("nested-skill")).unwrap();
    std::fs::write(base.join("demo-skill").join("SKILL.md"), md).unwrap();
    std::fs::write(
        base.join("cat").join("nested-skill").join("SKILL.md"),
        "---\nname: nested-skill\ndescription: Nested one.\n---\nNested body.\n",
    )
    .unwrap();
    let idx = scan_skills(&base);
    assert_eq!(idx.len(), 2);
    assert_eq!(idx[0].name, "demo-skill");
    assert_eq!(idx[1].name, "nested-skill");
    assert_eq!(
        load_skill_body(&base, "nested-skill").unwrap(),
        "Nested body."
    );
    assert!(load_skill_body(&base, "nope").is_err());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn context_files_load_soul_memory_user() {
    let base = std::path::PathBuf::from(format!("/tmp/hr-ctx-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("memories")).unwrap();
    std::fs::write(base.join("SOUL.md"), "# Soul persona\n").unwrap();
    std::fs::write(base.join("memories").join("MEMORY.md"), "secret fact\n").unwrap();
    std::fs::write(base.join("memories").join("USER.md"), "user is fajri\n").unwrap();
    let ctx = crate::agent::load_context_files(&base);
    assert!(ctx.contains("===== SOUL.md ====="), "{}", ctx);
    assert!(ctx.contains("===== MEMORY.md ====="), "{}", ctx);
    assert!(ctx.contains("===== USER.md ====="), "{}", ctx);
    assert!(ctx.contains("user is fajri"), "{}", ctx);
    // Missing home -> empty, no panic.
    let none = std::path::PathBuf::from("/tmp/hr-ctx-missing-xyz");
    let _ = std::fs::remove_dir_all(&none);
    assert_eq!(crate::agent::load_context_files(&none), "");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn write_file_and_patch_tools() {
    use crate::agent::{dispatch_tool, ToolCall};
    let base = std::path::PathBuf::from(format!("/tmp/hr-wf-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let file = base.join("sub").join("a.txt");
    let mk = |name: &str, arguments: String| ToolCall {
        id: "t1".into(),
        kind: "function".into(),
        function: crate::agent::FunctionCall {
            name: name.into(),
            arguments,
        },
    };
    let r = dispatch_tool(&mk(
        "write_file",
        format!(
            "{{\"path\":{},\"content\":\"hello world\\nline2\"}}",
            serde_json::to_string(&file.to_string_lossy()).unwrap()
        ),
    ));
    assert!(r.starts_with("wrote"), "{}", r);
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        "hello world\nline2"
    );

    let r2 = dispatch_tool(&mk(
        "patch",
        format!(
            "{{\"path\":{},\"old_string\":\"world\",\"new_string\":\"rust\"}}",
            serde_json::to_string(&file.to_string_lossy()).unwrap()
        ),
    ));
    assert!(r2.starts_with("patched"), "{}", r2);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "hello rust\nline2");

    // Missing old_string -> error, file untouched.
    let r3 = dispatch_tool(&mk(
        "patch",
        format!(
            "{{\"path\":{},\"old_string\":\"nope\",\"new_string\":\"x\"}}",
            serde_json::to_string(&file.to_string_lossy()).unwrap()
        ),
    ));
    assert!(r3.starts_with("error:"), "{}", r3);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "hello rust\nline2");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn memory_tool_add_read_replace() {
    use crate::agent::{dispatch_tool, FunctionCall, ToolCall};
    let base = std::path::PathBuf::from(format!("/tmp/hr-mem-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("memories")).unwrap();
    std::env::set_var("HERMES_HOME", &base);
    let mk = |arguments: String| ToolCall {
        id: "t1".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "memory".into(),
            arguments,
        },
    };
    let r = dispatch_tool(&mk(
        "{\"action\":\"add\",\"target\":\"memory\",\"content\":\"server has 1.8GiB ram\"}".into(),
    ));
    assert!(r.starts_with("saved"), "{}", r);
    let mem_path = base.join("memories").join("MEMORY.md");
    assert!(std::fs::read_to_string(&mem_path)
        .unwrap()
        .contains("server has 1.8GiB ram"));

    // Duplicate add is skipped.
    let r2 = dispatch_tool(&mk(
        "{\"action\":\"add\",\"target\":\"memory\",\"content\":\"server has 1.8GiB ram\"}".into(),
    ));
    assert_eq!(r2, "already present, skipped");

    // Read echoes the file.
    let r3 = dispatch_tool(&mk("{\"action\":\"read\",\"target\":\"memory\"}".into()));
    assert!(r3.contains("server has 1.8GiB ram"), "{}", r3);

    // Replace works; missing old_text errors.
    let r4 = dispatch_tool(&mk(
        "{\"action\":\"replace\",\"target\":\"memory\",\"old_text\":\"1.8GiB\",\"content\":\"2GiB\"}"
            .into(),
    ));
    assert!(r4.starts_with("replaced"), "{}", r4);
    let r5 = dispatch_tool(&mk(
        "{\"action\":\"replace\",\"target\":\"memory\",\"old_text\":\"nope\",\"content\":\"x\"}"
            .into(),
    ));
    assert!(r5.starts_with("error:"), "{}", r5);
    std::env::remove_var("HERMES_HOME");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn web_strip_html_and_ddg_parse() {
    let html = "<html><head><style>body{color:red}</style><script>var x=1;</script></head><body><h1>Hello &amp; welcome</h1><p>Text <b>bold</b> here.</p></body></html>";
    let text = crate::web::strip_html(html);
    assert_eq!(text, "Hello & welcome Text bold here.", "{}", text);

    let ddg = r#"<div class="result"><h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&amp;rut=abc">Example Title</a></h2><a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com">A nice snippet</a></div>"#;
    let results = crate::web::parse_ddg_html(ddg);
    assert_eq!(results.len(), 1, "{:?}", results);
    assert_eq!(results[0].0, "Example Title");
    assert_eq!(results[0].1, "https://example.com/page");
    assert_eq!(results[0].2, "A nice snippet");
}

#[test]
fn delegate_depth_guard_and_skills_list() {
    use crate::agent::{dispatch_tool, FunctionCall, ToolCall};
    let mk = |name: &str, arguments: String| ToolCall {
        id: "t1".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: name.into(),
            arguments,
        },
    };
    // Deep nesting is refused before any subprocess spawns.
    std::env::set_var("HERMES_RUST_DELEGATE_DEPTH", "2");
    let r = dispatch_tool(&mk("delegate_task", "{\"goal\":\"do a thing\"}".into()));
    assert!(r.starts_with("error:"), "{}", r);
    std::env::remove_var("HERMES_RUST_DELEGATE_DEPTH");

    // skills_list over an empty root reports cleanly.
    let base = std::path::PathBuf::from(format!("/tmp/hr-sl-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    crate::agent::set_skills_root_global(base.clone());
    let r2 = dispatch_tool(&mk("skills_list", "{}".into()));
    assert_eq!(r2, "no skills found");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn todo_list_ops_and_clarify_render() {
    let base = std::path::PathBuf::from(format!("/tmp/hr-todo-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::env::set_var("HERMES_HOME", &base);
    std::env::set_var("HERMES_RUST_SESSION", "testsession");
    let add = crate::todo::dispatch_todo(
        "{\"operations\":[{\"action\":\"add\",\"content\":\"step one\"},{\"action\":\"add\",\"content\":\"step two\"}]}",
    );
    assert!(
        add.contains("step one") && add.contains("step two"),
        "{}",
        add
    );
    let complete = crate::todo::dispatch_todo(
        "{\"operations\":[{\"action\":\"complete\",\"old_text\":\"step one\"}]}",
    );
    assert!(complete.contains("[x] step one"), "{}", complete);
    let read = crate::todo::dispatch_todo("{\"operations\":[]}");
    assert_eq!(read, complete);
    let removed = crate::todo::dispatch_todo(
        "{\"operations\":[{\"action\":\"remove\",\"old_text\":\"step two\"}]}",
    );
    assert!(!removed.contains("step two"), "{}", removed);
    std::env::remove_var("HERMES_RUST_SESSION");

    // Clarify with empty questions errors instead of hanging.
    let empty = crate::agent::clarify_dispatch("{\"questions\":[]}");
    assert!(empty.starts_with("error:"), "{}", empty);
    std::env::remove_var("HERMES_HOME");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn media_b64_and_mime() {
    // RFC 4648 vectors.
    assert_eq!(crate::media::b64_for_test(b""), "");
    assert_eq!(crate::media::b64_for_test(b"f"), "Zg==");
    assert_eq!(crate::media::b64_for_test(b"fo"), "Zm8=");
    assert_eq!(crate::media::b64_for_test(b"foo"), "Zm9v");
    assert_eq!(crate::media::b64_for_test(b"foobar"), "Zm9vYmFy");
    // Missing file errors cleanly, no network.
    let r = crate::media::vision_analyze("/tmp/hr-no-such-image.png", "what?");
    assert!(r.starts_with("error reading"), "{}", r);
    let r2 = crate::media::speech_to_text("/tmp/hr-no-such-audio.mp3");
    assert!(r2.starts_with("error reading"), "{}", r2);
}
