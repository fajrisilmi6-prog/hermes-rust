//! Agent core for hermes-rust: talks to any OpenAI-compatible endpoint
//! (chat completions + SSE streaming + tool calling), dispatches tools,
//! and persists its own sessions to `hermes-rust.db` in `$HERMES_HOME`.
//!
//! Stdlib-only HTTP (plain TcpStream + chunked decoding): no TLS, no async
//! runtime. The endpoint is expected to be local plaintext (e.g. 9Router
//! on 127.0.0.1:20128) — https upstreams are the upgrade path (ureq/rustls).
//!
//! Tool contract mirrors Hermes: `read_file(path)` and `exec(command)`.
//! The agent alternates user/assistant/tool roles strictly; tool results
//! are fed back as `role: tool` messages until the model answers plainly.

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

/// Read the always-on context files (SOUL.md, memories/MEMORY.md,
/// memories/USER.md) from the Hermes home. Each file is capped at
/// 8000 characters, mirroring the read_file tool truncation. Files
/// that do not exist are skipped silently.
pub fn load_context_files(home: &std::path::Path) -> String {
    let mut out = String::new();
    let candidates = [
        home.join("SOUL.md"),
        home.join("memories").join("MEMORY.md"),
        home.join("memories").join("USER.md"),
    ];
    for path in &candidates {
        if let Ok(text) = std::fs::read_to_string(path) {
            let label = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let body: String = if text.chars().count() > 8000 {
                text.chars().take(8000).collect::<String>() + "\n[truncated]"
            } else {
                text
            };
            out.push_str(&format!("\n\n===== {} =====\n{}", label, body.trim()));
        }
    }
    out
}

pub const SYSTEM_PROMPT: &str = "You are hermes-rust, a single-binary Rust agent \
built as a full rewrite of Hermes Agent. You have tools: read_file(path) reads a \
text file, exec(command) runs a shell command and returns combined output. \
Use tools when a task needs local files or commands, then answer in plain text. \
Be concise and factual.";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

pub struct AgentConfig {
    pub base_url: String, // e.g. http://127.0.0.1:20128/v1
    pub api_key: String,
    pub model: String,
}

fn home_dir() -> PathBuf {
    home_dir_path()
}

/// Public alias so sibling modules (todo) can resolve the hermes
/// home the same way the agent does.
pub fn home_dir_pub() -> PathBuf {
    home_dir_path()
}

fn home_dir_path() -> PathBuf {
    if let Ok(h) = std::env::var("HERMES_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    let base = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(base).join(".hermes")
}

fn yaml_value(v: &str) -> String {
    let v = v.trim();
    if let Some(q) = v.chars().next().filter(|c| *c == '"' || *c == '\'') {
        return match v[1..].find(q) {
            Some(end) => v[1..1 + end].to_string(),
            None => v[1..].to_string(),
        };
    }
    let v = match v.find(" #") {
        Some(i) => &v[..i],
        None => v,
    };
    v.trim().to_string()
}

/// Parse the top-level `model:` block of Hermes' config.yaml into
/// (base_url, api_key, model). ponytail: hand-rolled line scan — no YAML
/// dep; only the three keys the agent needs, quoted values and trailing
/// comments handled. The model name lives under `default:` (the key the
/// Python CLI writes).
pub(crate) fn parse_config_yaml(text: &str) -> Option<(String, String, String, String)> {
    let (mut base_url, mut api_key, mut model, mut key_env) =
        (String::new(), String::new(), String::new(), String::new());
    let mut in_model = false;
    let mut found = false;
    for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent == 0 {
            in_model = trimmed == "model:" || trimmed.starts_with("model: ");
            found = found || in_model;
            continue;
        }
        if !in_model {
            continue;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let val = yaml_value(v);
        match k.trim() {
            "base_url" => base_url = val,
            "api_key" => api_key = val,
            "default" | "model" => model = val,
            _ => {}
        }
    }
    // model.* entries win; only fill gaps from custom_providers: pick the
    // entry whose base_url matches model.base_url (or the first entry).
    if key_env.is_empty() {
        let mut first: Option<String> = None;
        let mut cur_base = String::new();
        let mut cur_key_env = String::new();
        let mut in_list = false;
        let mut saw_entry = false;
        for raw in text.lines() {
            let line = raw.trim_end_matches('\r');
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = line.len() - line.trim_start().len();
            if indent == 0 {
                in_list =
                    trimmed == "custom_providers:" || trimmed.starts_with("custom_providers: ");
                continue;
            }
            if !in_list {
                continue;
            }
            if trimmed.starts_with("- ") || trimmed == "-" {
                if saw_entry {
                    if first.is_none() {
                        first = Some(cur_key_env.clone());
                    }
                    if !base_url.is_empty() && !cur_base.is_empty() && cur_base == base_url {
                        key_env = cur_key_env.clone();
                        break;
                    }
                }
                saw_entry = true;
                cur_base = String::new();
                cur_key_env = String::new();
                if let Some(rest) = trimmed.strip_prefix("- ") {
                    if let Some((k, v)) = rest.split_once(':') {
                        match k.trim() {
                            "base_url" => cur_base = yaml_value(v),
                            "key_env" => cur_key_env = yaml_value(v),
                            _ => {}
                        }
                    }
                }
                continue;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                match k.trim() {
                    "base_url" => cur_base = yaml_value(v),
                    "key_env" => cur_key_env = yaml_value(v),
                    _ => {}
                }
            }
        }
        if key_env.is_empty() && saw_entry {
            if first.is_none() {
                first = Some(cur_key_env.clone());
            }
            if !base_url.is_empty() && !cur_base.is_empty() && cur_base == base_url {
                key_env = cur_key_env.clone();
            } else if let Some(f) = first {
                key_env = f;
            }
        }
    }
    if found {
        Some((base_url, api_key, model, key_env))
    } else {
        None
    }
}

/// Look up a key in `$HERMES_HOME/.env` (KEY=value lines, optional quotes
/// and `export` prefix). Returns None when unset/absent. Secrets are
/// never logged by callers.
pub fn dotenv_key(home: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(home.join(".env")).ok()?;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.strip_prefix("export ").unwrap_or(line).split_once('=') else {
            continue;
        };
        if k.trim() == name {
            let val = yaml_value(v);
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

/// Precedence: env > config.yaml > built-in defaults.
pub(crate) fn resolve_config(
    env_base: Option<String>,
    env_key: Option<String>,
    env_model: Option<String>,
    yaml: Option<(String, String, String, String)>,
) -> AgentConfig {
    let pick = |env: Option<String>, y: String| -> String {
        match env {
            Some(v) if !v.trim().is_empty() => v,
            _ if !y.trim().is_empty() => y,
            _ => String::new(),
        }
    };
    let (yb, yk, ym, ykenv) = yaml.unwrap_or_default();
    let base_url = pick(env_base, yb);
    let model = pick(env_model, ym);
    // model.api_key in config.yaml can be stale (Hermes resolves the live
    // key from the provider's key_env in .env); prefer the .env value when
    // the provider declared key_env and the env var is present there.
    let envfile_key = if ykenv.trim().is_empty() {
        String::new()
    } else {
        dotenv_key(&home_dir(), ykenv.trim()).unwrap_or_default()
    };
    let api_key = if !envfile_key.trim().is_empty() {
        envfile_key
    } else {
        pick(env_key, yk)
    };
    AgentConfig {
        base_url: if base_url.trim().is_empty() {
            "http://127.0.0.1:20128/v1".into()
        } else {
            base_url
        },
        api_key,
        model: if model.trim().is_empty() {
            "gpt-5.5".into()
        } else {
            model
        },
    }
}

impl AgentConfig {
    pub fn from_env() -> Result<AgentConfig, String> {
        let yaml = std::fs::read_to_string(home_dir().join("config.yaml"))
            .ok()
            .and_then(|t| parse_config_yaml(&t));
        Ok(resolve_config(
            std::env::var("HERMES_RUST_BASE_URL").ok(),
            std::env::var("HERMES_RUST_API_KEY").ok(),
            std::env::var("HERMES_RUST_MODEL").ok(),
            yaml,
        ))
    }

    fn chat_url(&self) -> (String, u16, String) {
        // base_url is http://host[:port][/prefix]; default port 80.
        let rest = self
            .base_url
            .strip_prefix("http://")
            .unwrap_or(&self.base_url);
        let (hostport, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        let (host, port) = match hostport.rfind(':') {
            Some(i) => (
                hostport[..i].to_string(),
                hostport[i + 1..].parse::<u16>().unwrap_or(80),
            ),
            None => (hostport.to_string(), 80u16),
        };
        let path = if path.is_empty() {
            "/chat/completions".to_string()
        } else {
            format!("{}/chat/completions", path.trim_end_matches('/'))
        };
        (host, port, path)
    }
}

// ---------------------------------------------------------------------------
// Messages + tools
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Local DB timestamp (seconds since epoch), populated by
    /// `Store::history`; `#[serde(skip)]` keeps the wire payload
    /// unchanged for the chat-completions API.
    #[serde(skip)]
    pub created_at: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn default_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

fn tool_schemas() -> Value {
    json!([
        {"type": "function", "function": {
            "name": "write_file",
            "description": "Write a text file (creates parent dirs). Overwrites existing content.",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Absolute or relative file path"},
                "content": {"type": "string", "description": "Full file content"}
            }, "required": ["path", "content"]}
        }},
        {"type": "function", "function": {
            "name": "patch",
            "description": "Replace an exact string in a file. Fails if old_string is not found exactly once (unless replace_all).",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "File path"},
                "old_string": {"type": "string", "description": "Exact text to replace"},
                "new_string": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)"}
            }, "required": ["path", "old_string", "new_string"]}
        }},
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read a text file and return its contents (truncated to 8000 chars).",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string", "description": "Absolute or relative file path"}
            }, "required": ["path"]}
        }},
        {"type": "function", "function": {
            "name": "exec",
            "description": "Run a shell command via /bin/sh -c and return combined stdout+stderr (truncated to 8000 chars).",
            "parameters": {"type": "object", "properties": {
                "command": {"type": "string", "description": "Shell command to run"}
            }, "required": ["command"]}
        }},
        {"type": "function", "function": {
            "name": "load_skill",
            "description": "Load the full instructions of a named skill from the skills index in the system prompt.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "Skill name from the index"}
            }, "required": ["name"]}
        }},
        {"type": "function", "function": {
            "name": "memory",
            "description": "Read or update persistent memory files (memories/MEMORY.md or USER.md). action: add | replace | read.",
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "description": "add, replace, or read"},
                "target": {"type": "string", "description": "memory (default) or user"},
                "content": {"type": "string", "description": "New entry text (add/replace)"},
                "old_text": {"type": "string", "description": "Text to replace (replace)"}
            }, "required": ["action"]}
        }},
        {"type": "function", "function": {
            "name": "web_search",
            "description": "Search the web (DuckDuckGo). Returns titles, URLs, snippets.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max results (default 5)"}
            }, "required": ["query"]}
        }},
        {"type": "function", "function": {
            "name": "web_extract",
            "description": "Fetch a URL and return its readable text (tags stripped, capped at 12000 chars). No JS rendering.",
            "parameters": {"type": "object", "properties": {
                "url": {"type": "string", "description": "http(s) URL to fetch"},
                "char_limit": {"type": "integer", "description": "Char cap (default 12000)"}
            }, "required": ["url"]}
        }},
        {"type": "function", "function": {
            "name": "skills_list",
            "description": "List installed skills (name — description), one per line.",
            "parameters": {"type": "object", "properties": {}}
        }},
        {"type": "function", "function": {
            "name": "delegate_task",
            "description": "Delegate a focused subtask to a fresh hermes-rust chat process and return its answer. Use for independent parallel work or long research, not for quick local facts.",
            "parameters": {"type": "object", "properties": {
                "goal": {"type": "string", "description": "What the subagent should accomplish"},
                "context": {"type": "string", "description": "Background the subagent needs (file paths, facts, constraints)"}
            }, "required": ["goal"]}
        }},
        {"type": "function", "function": {
            "name": "todo_list",
            "description": "Track task list for multi-step work (3+ steps). One call with full operations list applies atomically. Item: {action: add|patch|remove|complete, content?, old_text?}. Call with operations=[] to read.",
            "parameters": {"type": "object", "properties": {
                "operations": {"type": "array", "description": "List of {action, content, old_text} ops", "items": {"type": "object", "properties": {
                    "action": {"type": "string"},
                    "content": {"type": "string"},
                    "old_text": {"type": "string"}
                }, "required": ["action"]}}
            }, "required": ["operations"]}
        }},
        {"type": "function", "function": {
            "name": "clarify",
            "description": "Ask the user one or more questions when a decision is needed. Returns the user answers inline.",
            "parameters": {"type": "object", "properties": {
                "questions": {"type": "array", "description": "1-5 questions; each {question, choices?, multi_select?}", "items": {"type": "object", "properties": {
                    "question": {"type": "string"},
                    "choices": {"type": "array", "items": {"type": "string"}},
                    "multi_select": {"type": "boolean"}
                }, "required": ["question"]}}
            }, "required": ["questions"]}
        }},
        {"type": "function", "function": {
            "name": "vision_analyze",
            "description": "Analyze a local image file with a vision model. Returns the model's description/answer.",
            "parameters": {"type": "object", "properties": {
                "image_url": {"type": "string", "description": "Local image file path"},
                "question": {"type": "string", "description": "What to ask about the image"}
            }, "required": ["image_url", "question"]}
        }},
        {"type": "function", "function": {
            "name": "text_to_speech",
            "description": "Synthesize text to an mp3 file via the local 9Router audio endpoint.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "Text to speak"},
                "output_path": {"type": "string", "description": "Destination .mp3 path"}
            }, "required": ["text", "output_path"]}
        }},
        {"type": "function", "function": {
            "name": "speech_to_text",
            "description": "Transcribe a local audio file via the local 9Router audio endpoint.",
            "parameters": {"type": "object", "properties": {
                "audio_path": {"type": "string", "description": "Local audio file path"}
            }, "required": ["audio_path"]}
        }},
    ])
}

/// Render clarify questions to stderr and read one answer line per
/// question from stdin. Non-interactive stdin (EOF) yields empty
/// answers instead of blocking forever.
pub fn clarify_dispatch(arguments: &str) -> String {
    use std::io::BufRead;
    let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
    let questions = args.get("questions").and_then(|q| q.as_array()).cloned();
    let questions = match questions {
        Some(q) if !q.is_empty() => q,
        _ => return "error: questions is empty".to_string(),
    };
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let mut out = String::new();
    for (i, q) in questions.iter().enumerate() {
        let text = q.get("question").and_then(|v| v.as_str()).unwrap_or("");
        eprintln!("Q{}: {}", i + 1, text);
        if let Some(choices) = q.get("choices").and_then(|c| c.as_array()) {
            for (j, c) in choices.iter().enumerate() {
                eprintln!("  {}. {}", j + 1, c.as_str().unwrap_or(""));
            }
        }
        eprintln!("Answer (number or text, empty to skip):");
        let ans = lines.next().and_then(|l| l.ok()).unwrap_or_default();
        let ans = ans.trim();
        out.push_str(&format!("Q{}: {} -> {}\n", i + 1, text, ans));
    }
    out.trim_end().to_string()
}

pub fn dispatch_tool(call: &ToolCall) -> String {
    let args: Value = serde_json::from_str(&call.function.arguments).unwrap_or(Value::Null);
    let get = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    match call.function.name.as_str() {
        "write_file" => {
            let p = get("path");
            let content = get("content");
            let path = std::path::Path::new(p);
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        return format!("error creating dirs for {}: {}", p, e);
                    }
                }
            }
            match std::fs::write(path, content) {
                Ok(()) => format!("wrote {} bytes to {}", content.len(), p),
                Err(e) => format!("error writing {}: {}", p, e),
            }
        }
        "patch" => {
            let p = get("path");
            let old = get("old_string");
            let new = get("new_string");
            let replace_all = args
                .get("replace_all")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match std::fs::read_to_string(p) {
                Ok(text) => {
                    if old.is_empty() {
                        return "error: old_string is empty".to_string();
                    }
                    let count = text.matches(old).count();
                    if count == 0 {
                        return format!("error: old_string not found in {}", p);
                    }
                    if count > 1 && !replace_all {
                        return format!(
                            "error: old_string occurs {} times in {}; refine or set replace_all",
                            count, p
                        );
                    }
                    let replaced = if replace_all {
                        text.replace(old, new)
                    } else {
                        text.replacen(old, new, 1)
                    };
                    match std::fs::write(p, &replaced) {
                        Ok(()) => format!("patched {} ({} occurrence(s))", p, count),
                        Err(e) => format!("error writing {}: {}", p, e),
                    }
                }
                Err(e) => format!("error reading {}: {}", p, e),
            }
        }
        "read_file" => {
            let p = get("path");
            match std::fs::read_to_string(p) {
                Ok(mut txt) => {
                    if txt.chars().count() > 8000 {
                        txt = txt.chars().take(8000).collect::<String>() + "\n[truncated]";
                    }
                    txt
                }
                Err(e) => format!("error reading {}: {}", p, e),
            }
        }
        "exec" => {
            let cmd = get("command");
            match Command::new("/bin/sh")
                .arg("-c")
                .arg(cmd)
                .stdin(Stdio::null())
                .output()
            {
                Ok(out) => {
                    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
                    let se = String::from_utf8_lossy(&out.stderr);
                    if !se.is_empty() {
                        s.push_str(&se);
                    }
                    if s.chars().count() > 8000 {
                        s = s.chars().take(8000).collect::<String>() + "\n[truncated]";
                    }
                    format!("[exit {}]\n{}", out.status.code().unwrap_or(-1), s)
                }
                Err(e) => format!("error running command: {}", e),
            }
        }
        "load_skill" => {
            match crate::skills::load_skill_body(&crate::agent::skills_root_global(), get("name")) {
                Ok(mut body) => {
                    if body.chars().count() > 12000 {
                        body = body.chars().take(12000).collect::<String>() + "\n[truncated]";
                    }
                    body
                }
                Err(e) => format!("error: {}", e),
            }
        }
        "memory" => {
            let target = get("target");
            let action = get("action");
            let content = get("content");
            let home = crate::agent::home_dir();
            let path = match target {
                "user" => home.join("memories").join("USER.md"),
                _ => home.join("memories").join("MEMORY.md"),
            };
            match action {
                "add" => {
                    if content.is_empty() {
                        return "error: content is empty".to_string();
                    }
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let existing = std::fs::read_to_string(&path).unwrap_or_default();
                    let entry = content.trim();
                    if !existing.is_empty() && existing.contains(entry) {
                        return "already present, skipped".to_string();
                    }
                    let mut next = existing.clone();
                    if !next.is_empty() && !next.ends_with('\n') {
                        next.push('\n');
                    }
                    next.push_str(entry);
                    next.push('\n');
                    match std::fs::write(&path, &next) {
                        Ok(()) => format!(
                            "saved {} chars to {}",
                            entry.chars().count(),
                            path.display()
                        ),
                        Err(e) => format!("error writing memory: {}", e),
                    }
                }
                "replace" => {
                    let old = get("old_text");
                    let text = std::fs::read_to_string(&path).unwrap_or_default();
                    if old.is_empty() || !text.contains(old) {
                        return "error: old_text not found".to_string();
                    }
                    let replaced = text.replacen(old, content.trim(), 1);
                    match std::fs::write(&path, &replaced) {
                        Ok(()) => format!("replaced in {}", path.display()),
                        Err(e) => format!("error writing memory: {}", e),
                    }
                }
                _ => match std::fs::read_to_string(&path) {
                    Ok(t) => {
                        if t.chars().count() > 8000 {
                            t.chars().take(8000).collect::<String>() + "\n[truncated]"
                        } else {
                            t
                        }
                    }
                    Err(_e) => String::new(),
                },
            }
        }
        "web_search" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .clamp(1, 20) as usize;
            crate::web::web_search(get("query"), limit)
        }
        "web_extract" => {
            let limit = args
                .get("char_limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(12000)
                .clamp(500, 50000) as usize;
            crate::web::web_extract(get("url"), limit)
        }
        "skills_list" => {
            let root = crate::agent::skills_root_global();
            let infos = crate::skills::scan_skills(&root);
            if infos.is_empty() {
                return "no skills found".to_string();
            }
            let mut out = String::new();
            for s in &infos {
                out.push_str(&format!("{} — {}\n", s.name, s.description));
            }
            out.trim_end().to_string()
        }
        "delegate_task" => {
            let depth: i64 = std::env::var("HERMES_RUST_DELEGATE_DEPTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if depth >= 2 {
                return "error: delegation depth limit reached (2)".to_string();
            }
            let goal = get("goal");
            let context = get("context");
            let prompt = if context.is_empty() {
                goal.to_string()
            } else {
                format!("{}\n\nContext:\n{}", goal, context)
            };
            let exe = std::env::current_exe()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_e| "hermes-rust".to_string());
            match std::process::Command::new("timeout")
                .arg("240")
                .arg(&exe)
                .arg("chat")
                .arg(&prompt)
                .env("HERMES_RUST_DELEGATE_DEPTH", (depth + 1).to_string())
                .output()
            {
                Ok(out) => {
                    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
                    let se = String::from_utf8_lossy(&out.stderr);
                    if !se.is_empty() {
                        s.push_str(&se);
                    }
                    if s.chars().count() > 8000 {
                        s = s.chars().take(8000).collect::<String>() + "\n[truncated]";
                    }
                    s.trim().to_string()
                }
                Err(e) => format!("error delegating: {}", e),
            }
        }
        "todo_list" => crate::todo::dispatch_todo(&call.function.arguments),
        "clarify" => crate::agent::clarify_dispatch(&call.function.arguments),
        "vision_analyze" => crate::media::vision_analyze(get("image_url"), get("question")),
        "text_to_speech" => crate::media::text_to_speech(get("text"), get("output_path")),
        "speech_to_text" => crate::media::speech_to_text(get("audio_path")),
        other => format!("unknown tool: {}", other),
    }
}

// ---------------------------------------------------------------------------
// Skills root (process-global, set once by Agent::with_skills_root)
// ---------------------------------------------------------------------------

thread_local! {
    static SKILLS_ROOT: std::cell::RefCell<std::path::PathBuf> =
        const { std::cell::RefCell::new(std::path::PathBuf::new()) };
}

/// Root used by the free `dispatch_tool` for `load_skill`. Empty when
/// skills are disabled.
pub fn skills_root_global() -> std::path::PathBuf {
    SKILLS_ROOT.with(|r| r.borrow().clone())
}

pub fn set_skills_root_global(p: std::path::PathBuf) {
    SKILLS_ROOT.with(|r| *r.borrow_mut() = p);
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 client with chunked + SSE reading
// ---------------------------------------------------------------------------

fn read_streaming_response(
    mut stream: TcpStream,
    body: &[u8],
    host: &str,
    path: &str,
    api_key: &str,
    on_token: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(60)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
        path,
        host,
        api_key,
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| format!("write: {}", e))?;

    // Read headers until \r\n\r\n, then stream the body.
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    let header_end;
    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("read headers: {}", e))?;
        if n == 0 {
            return Err("connection closed before headers".into());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subseq(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() > 64 * 1024 {
            return Err("headers too large".into());
        }
    }
    let headers = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
    let status: u16 = headers
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let chunked = headers.contains("transfer-encoding: chunked");
    let mut rest = buf.split_off(header_end);

    // Decode chunked framing incrementally into `decoded`. Bytes already
    // read past the headers (`rest`) must seed `pending`, otherwise the
    // first chunk is lost and the decoder waits forever.
    let mut decoded: Vec<u8> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut done = false;
    if !chunked {
        decoded.extend_from_slice(&rest);
        rest.clear();
    } else {
        pending.extend_from_slice(&rest);
        match decode_chunks(&mut pending, &mut decoded) {
            Ok(true) => done = true,
            Ok(false) => {}
            Err(e) => return Err(e),
        }
    }
    while !done {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("read body: {}", e))?;
        if n == 0 {
            break;
        }
        pending.extend_from_slice(&chunk[..n]);
        if chunked {
            match decode_chunks(&mut pending, &mut decoded) {
                Ok(true) => done = true,
                Ok(false) => {}
                Err(e) => return Err(e),
            }
        } else {
            decoded.extend_from_slice(&pending);
            pending.clear();
        }
    }
    // ponytail: non-200 is an error, never an empty answer. Upstreams
    // report auth failures as JSON {"error":{...}} (e.g. 9Router
    // "Missing API key"), which parse_sse would otherwise swallow and
    // the caller would persist as a blank assistant message.
    if status != 200 {
        let body_text = String::from_utf8_lossy(&decoded).into_owned();
        let detail = serde_json::from_str::<Value>(&body_text)
            .ok()
            .and_then(|v| v.get("error").cloned())
            .map(|e| e.to_string())
            .filter(|s| s != "null")
            .unwrap_or_else(|| {
                let t = body_text.trim();
                if t.is_empty() {
                    "(empty body)".to_string()
                } else {
                    t.chars().take(300).collect()
                }
            });
        return Err(format!("HTTP {}: {}", status, detail));
    }
    let text = String::from_utf8_lossy(&decoded).into_owned();

    // SSE: aggregate data: lines, emit tokens, collect function_call deltas.
    let (content, tool_calls, raw_err) = parse_sse(&text, on_token);
    if !raw_err.is_empty() {
        return Err(raw_err);
    }
    let _ = text;
    Ok(serde_json::to_string(&json!({
        "content": content,
        "tool_calls": tool_calls,
    }))
    .unwrap_or_default())
}

fn find_subseq(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Decode as many complete chunks as available in `pending` into `out`.
/// Returns Ok(true) when the terminal 0-chunk was consumed.
pub(crate) fn decode_chunks(pending: &mut Vec<u8>, out: &mut Vec<u8>) -> Result<bool, String> {
    loop {
        let Some(eol) = find_subseq(pending, b"\r\n") else {
            return Ok(false);
        };
        let size_str = String::from_utf8_lossy(&pending[..eol]).trim().to_string();
        let size = usize::from_str_radix(size_str.split(';').next().unwrap_or(""), 16)
            .map_err(|_| format!("bad chunk size: {:?}", size_str))?;
        let start = eol + 2;
        if size == 0 {
            return Ok(true);
        }
        if pending.len() < start + size + 2 {
            return Ok(false);
        }
        out.extend_from_slice(&pending[start..start + size]);
        pending.drain(..start + size + 2);
    }
}

pub(crate) fn parse_sse(
    text: &str,
    on_token: &mut dyn FnMut(&str),
) -> (String, Vec<ToolCall>, String) {
    let mut content = String::new();
    let mut calls: BTreeMap<usize, ToolCall> = BTreeMap::new();
    let mut err = String::new();
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if let Some(e) = v.get("error") {
            err = e.to_string();
            continue;
        }
        let Some(choice) = v
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        else {
            continue;
        };
        let Some(delta) = choice.get("delta") else {
            continue;
        };
        if let Some(c) = delta.get("content").and_then(|c| c.as_str()) {
            if !c.is_empty() {
                content.push_str(c);
                on_token(c);
            }
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                let entry = calls.entry(idx).or_insert_with(|| ToolCall {
                    id: String::new(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: String::new(),
                        arguments: String::new(),
                    },
                });
                if let Some(id) = tc.get("id").and_then(|i| i.as_str()) {
                    if !id.is_empty() {
                        entry.id = id.to_string();
                    }
                }
                if let Some(f) = tc.get("function") {
                    if let Some(n) = f.get("name").and_then(|n| n.as_str()) {
                        if !n.is_empty() {
                            entry.function.name = n.to_string();
                        }
                    }
                    if let Some(a) = f.get("arguments").and_then(|a| a.as_str()) {
                        entry.function.arguments.push_str(a);
                    }
                }
            }
        }
    }
    let mut out: Vec<ToolCall> = calls.into_values().collect();
    out.retain(|c| !c.function.name.is_empty());
    for (i, c) in out.iter_mut().enumerate() {
        if c.id.is_empty() {
            c.id = format!("call_rust_{}", i);
        }
    }
    (content, out, err)
}

// ---------------------------------------------------------------------------
// Session store (owned SQLite DB — never touches the Python state.db)
// ---------------------------------------------------------------------------

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store, String> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
             CREATE TABLE IF NOT EXISTS cron_state (
                job_id TEXT PRIMARY KEY,
                last_run_at REAL NOT NULL,
                next_run_at REAL
            );
             CREATE TABLE IF NOT EXISTS gateway_sessions (
                external_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                created_at REAL NOT NULL
            );
             CREATE TABLE IF NOT EXISTS messages (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls TEXT,
                tool_call_id TEXT,
                created_at REAL NOT NULL
            );",
        )
        .map_err(|e| format!("init schema: {}", e))?;
        Ok(Store { conn })
    }

    pub fn create_session(&self, title: &str) -> Result<String, String> {
        let now = now_secs();
        // Counter keeps ids unique even when several sessions are created
        // within the same second (e.g. gateway bursts).
        let n = self
            .conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get::<_, i64>(0))
            .unwrap_or(0);
        let ms = (now * 1000.0) as i64;
        let id = format!("rust-{}-{}-{}", ms, std::process::id(), n);
        self.conn
            .execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?1, ?2, ?3, ?3)",
                params![id, title, now],
            )
            .map_err(|e| e.to_string())?;
        Ok(id)
    }

    pub fn append(&self, session_id: &str, msg: &Message) -> Result<(), String> {
        let tc = msg
            .tool_calls
            .as_ref()
            .map(|v| serde_json::to_string(v).unwrap_or_default());
        self.conn
            .execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    session_id,
                    msg.role,
                    msg.content,
                    tc,
                    msg.tool_call_id,
                    now_secs()
                ],
            )
            .map_err(|e| e.to_string())?;
        self.conn
            .execute(
                "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
                params![now_secs(), session_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn history(&self, session_id: &str) -> Result<Vec<Message>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT role, content, tool_calls, tool_call_id, created_at FROM messages
                 WHERE session_id = ?1 ORDER BY seq ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![session_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<f64>>(4)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            let (role, content, tc, tcid, created_at) = row.map_err(|e| e.to_string())?;
            out.push(Message {
                role,
                content,
                tool_calls: tc.and_then(|s| serde_json::from_str(&s).ok()),
                tool_call_id: tcid,
                created_at,
            });
        }
        Ok(out)
    }

    pub fn list_sessions(&self, limit: usize) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?1")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(format!(
                    "{}\t{}",
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?
                ))
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    /// Resolve or create the Rust session mapped to an external
    /// (platform) conversation id. Stored in `gateway_sessions`.
    pub fn session_for_external(&self, external_id: &str) -> Result<String, String> {
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT session_id FROM gateway_sessions WHERE external_id = ?1",
                params![external_id],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if let Some(sid) = existing {
            return Ok(sid);
        }
        let title: String = external_id.chars().take(60).collect();
        let sid = self.create_session(&format!("gateway: {}", title))?;
        self.conn
            .execute(
                "INSERT INTO gateway_sessions (external_id, session_id, created_at) VALUES (?1, ?2, ?3)",
                params![external_id, sid, now_secs()],
            )
            .map_err(|e| e.to_string())?;
        Ok(sid)
    }

    pub fn session_count(&self) -> Result<i64, String> {
        self.conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get::<_, i64>(0))
            .map_err(|e| e.to_string())
    }

    /// Last recorded run time (unix seconds) for a cron job, if any.
    pub fn cron_last_run(&self, job_id: &str) -> Result<Option<f64>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT last_run_at FROM cron_state WHERE job_id = ?1")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt
            .query(rusqlite::params![job_id])
            .map_err(|e| e.to_string())?;
        match rows.next().map_err(|e| e.to_string())? {
            Some(row) => Ok(Some(row.get::<_, f64>(0).map_err(|e| e.to_string())?)),
            None => Ok(None),
        }
    }

    /// Record a cron job execution (our state only; never the Python file).
    pub fn cron_record_run(
        &self,
        job_id: &str,
        last_run_at: f64,
        next_run_at: Option<f64>,
    ) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT INTO cron_state (job_id, last_run_at, next_run_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(job_id) DO UPDATE SET last_run_at = excluded.last_run_at,
                     next_run_at = excluded.next_run_at",
                rusqlite::params![job_id, last_run_at, next_run_at],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Agent loop
// ---------------------------------------------------------------------------

pub struct Agent {
    pub cfg: AgentConfig,
    pub store: Store,
    /// Skills root (`~/.hermes/skills`); empty = no skills support.
    /// Kept for introspection; the loader reads the thread-local copy
    /// set by `with_skills_root`.
    #[allow(dead_code)]
    pub skills_root: std::path::PathBuf,
    /// Compact index rendered into the system prompt.
    pub skills_index: Vec<crate::skills::SkillInfo>,
    /// Always-on context (SOUL + MEMORY + USER) rendered into the
    /// system prompt ahead of the skills index.
    pub context_text: String,
    /// Cooperative cancellation: when set, the tool loop aborts
    /// between rounds (the TUI flips this on Esc/Ctrl+C). A plain
    /// bool field is enough — `run_prompt` only reads it at round
    /// boundaries, and the worker thread owns the Agent.
    pub cancelled: std::sync::atomic::AtomicBool,
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl Agent {
    /// Agent without skills (tests).
    #[allow(dead_code)]
    pub fn new(cfg: AgentConfig, store: Store) -> Agent {
        Agent::with_skills_root(cfg, store, String::new())
    }

    /// Agent with an explicit skills root; an empty root disables skills.
    pub fn with_skills_root(cfg: AgentConfig, store: Store, skills_root: String) -> Agent {
        let root = std::path::PathBuf::from(&skills_root);
        let skills_index = if skills_root.is_empty() {
            Vec::new()
        } else {
            crate::skills::scan_skills(&root)
        };
        set_skills_root_global(root.clone());
        Agent {
            cfg,
            store,
            skills_root: root,
            skills_index,
            context_text: String::new(),
            cancelled: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Run one user prompt in a session; returns the session id.
    /// `on_token` receives streamed text deltas.
    pub fn run_prompt(
        &self,
        session_id: Option<&str>,
        user_text: &str,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, String> {
        self.run_prompt_ex(session_id, user_text, on_token, None)
    }

    /// Extended prompt loop with optional tool-event + usage hooks
    /// (used by the TUI to render live tool cards and a context
    /// gauge without changing the gateway/chat signatures).
    /// `on_tool` receives (tool_name, args_json, result) around each
    /// dispatch; `on_tool_result` receives (tool_name, result) after;
    /// `on_usage` receives (prompt_tokens, completion_tokens) from the
    /// final chunk when the upstream reports usage.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn run_prompt_ex(
        &self,
        session_id: Option<&str>,
        user_text: &str,
        on_token: &mut dyn FnMut(&str),
        hooks: Option<(
            &mut dyn FnMut(&str, &str),
            &mut dyn FnMut(&str, &str),
            &mut dyn FnMut(u64, u64),
        )>,
    ) -> Result<String, String> {
        let (mut on_tool_start, mut on_tool_result, mut on_usage) = match hooks {
            Some((a, b, c)) => (Some(a), Some(b), Some(c)),
            None => (None, None, None),
        };
        let _ = &mut on_tool_start;
        use std::sync::atomic::Ordering::SeqCst;
        let sid = match session_id {
            Some(s) => s.to_string(),
            None => {
                let title: String = user_text.chars().take(60).collect();
                self.store.create_session(&title)?
            }
        };
        let user_msg = Message {
            role: "user".into(),
            content: Some(user_text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            created_at: None,
        };
        self.store.append(&sid, &user_msg)?;

        let (host, port, path) = self.cfg.chat_url();
        let mut rounds = 0;
        loop {
            rounds += 1;
            if rounds > 12 {
                return Err("tool loop exceeded 12 rounds".into());
            }
            let history = self.store.history(&sid)?;
            let system_prompt = format!(
                "{}{}{}",
                SYSTEM_PROMPT,
                self.context_text,
                crate::skills::skills_index_text(&self.skills_index)
            );
            let mut wire: Vec<Message> = vec![Message {
                role: "system".into(),
                content: Some(system_prompt),
                tool_calls: None,
                tool_call_id: None,
                created_at: None,
            }];
            wire.extend(history.iter().cloned());
            let payload = json!({
                "model": self.cfg.model,
                "messages": wire,
                "tools": tool_schemas(),
                "stream": true,
                "stream_options": {"include_usage": true},
            });
            let body = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;
            let stream = TcpStream::connect((host.as_str(), port))
                .map_err(|e| format!("connect {}:{}: {}", host, port, e))?;
            let raw =
                read_streaming_response(stream, &body, &host, &path, &self.cfg.api_key, on_token)?;
            let parsed: Value =
                serde_json::from_str(&raw).map_err(|e| format!("parse response: {}", e))?;
            if self.cancelled.load(SeqCst) {
                return Err("cancelled by user".into());
            }
            if let Some(u) = parsed.get("usage") {
                let pt = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                let ct = u
                    .get("completion_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                if let Some(f) = on_usage.as_deref_mut() {
                    f(pt, ct);
                }
            }
            let content = parsed
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .to_string();
            let tool_calls: Vec<ToolCall> = parsed
                .get("tool_calls")
                .and_then(|t| serde_json::from_value(t.clone()).ok())
                .unwrap_or_default();

            if tool_calls.is_empty() {
                let msg = Message {
                    role: "assistant".into(),
                    content: Some(content),
                    tool_calls: None,
                    tool_call_id: None,
                    created_at: None,
                };
                self.store.append(&sid, &msg)?;
                return Ok(sid);
            }

            let msg = Message {
                role: "assistant".into(),
                content: if content.is_empty() {
                    None
                } else {
                    Some(content)
                },
                tool_calls: Some(tool_calls.clone()),
                tool_call_id: None,
                created_at: None,
            };
            self.store.append(&sid, &msg)?;
            for call in &tool_calls {
                if self.cancelled.load(SeqCst) {
                    return Err("cancelled by user".into());
                }
                if let Some(f) = on_tool_start.as_deref_mut() {
                    f(&call.function.name, &call.function.arguments);
                }
                let result = dispatch_tool(call);
                if let Some(f) = on_tool_result.as_deref_mut() {
                    f(&call.function.name, &result);
                }
                let tmsg = Message {
                    role: "tool".into(),
                    content: Some(result),
                    tool_calls: None,
                    tool_call_id: Some(call.id.clone()),
                    created_at: None,
                };
                self.store.append(&sid, &tmsg)?;
            }
        }
    }

    /// Gateway entry point: map an external conversation id to a Rust
    /// session, run one prompt in it, and return the FULL assistant reply
    /// (streamed tokens are also forwarded to `on_token`).
    pub fn handle_external(
        &self,
        external_id: &str,
        user_text: &str,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, String> {
        let sid = self.store.session_for_external(external_id)?;
        self.run_prompt(Some(&sid), user_text, on_token)?;
        let hist = self.store.history(&sid)?;
        for m in hist.iter().rev() {
            if m.role == "assistant" {
                if let Some(c) = &m.content {
                    if !c.trim().is_empty() {
                        return Ok(c.clone());
                    }
                }
            }
        }
        Ok(String::new())
    }
}
