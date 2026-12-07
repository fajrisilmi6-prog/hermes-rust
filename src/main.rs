//! hermes-rust: full-Rust rewrite of Hermes Agent (agent core).
//!
//! `chat` runs the real loop (OpenAI-compatible streaming + tool calling)
//! against a local endpoint (default 9Router on 127.0.0.1:20128) and
//! persists sessions to its own `hermes-rust.db`. `sessions ls` reads the
//! Python Hermes `state.db` read-only; `sessions rust ls|show` reads the
//! Rust store. Remaining ports (gateway platforms, TUI, desktop) follow
//! the `rust-anything analyze` unit plan; see README.md.

#[path = "agent.rs"]
mod agent;
#[cfg(test)]
mod agent_tests;
#[path = "gateway.rs"]
mod gateway;
#[path = "media.rs"]
mod media;
pub mod main_support {
    use crate::agent::{Agent, AgentConfig, Store};
    use crate::{agent_with_skills, rust_store};

    pub fn open_rust_store() -> Result<Store, String> {
        rust_store()
    }

    pub fn agent_for_tui(cfg: AgentConfig, store: Store) -> Agent {
        agent_with_skills(cfg, store)
    }
}
#[path = "sessions.rs"]
mod sessions;
#[path = "skills.rs"]
mod skills;
mod todo;
mod tui;
mod web;

use agent::{Agent, AgentConfig, Store};
use sessions::{session_count, sessions_ls};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

fn hermes_home() -> PathBuf {
    if let Ok(h) = std::env::var("HERMES_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    let base = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(base).join(".hermes")
}

fn cmd_doctor() -> ExitCode {
    let home = hermes_home();
    println!("hermes-rust {} doctor", env!("CARGO_PKG_VERSION"));
    println!("HERMES_HOME: {}", home.display());
    let db = home.join("state.db");
    match session_count(&db) {
        Ok(n) => {
            println!("state.db: {} ({} sessions)", db.display(), n);
            println!("rusqlite : ok (bundled sqlite reads the Python store)");
        }
        Err(e) => {
            eprintln!("state.db: MISSING/unreadable at {} ({})", db.display(), e);
            eprintln!("hint: set HERMES_HOME or run on a host with a Hermes install");
            return ExitCode::from(2);
        }
    }
    println!("ok");
    match rust_store().and_then(|s| s.session_count()) {
        Ok(n) => println!("hermes-rust.db: {} session(s) (Rust store)", n),
        Err(e) => println!("hermes-rust.db: not initialized ({})", e),
    }
    ExitCode::SUCCESS
}

fn rust_db_path() -> PathBuf {
    hermes_home().join("hermes-rust.db")
}

fn rust_store() -> Result<Store, String> {
    Store::open(&rust_db_path())
}

fn skills_root() -> PathBuf {
    hermes_home().join("skills")
}

/// Agent with the skills index loaded from `~/.hermes/skills` and the
/// always-on context files (SOUL/MEMORY/USER) loaded from hermes home.
fn agent_with_skills(cfg: AgentConfig, store: Store) -> Agent {
    let root = skills_root();
    let home = hermes_home();
    let mut agent = Agent::with_skills_root(cfg, store, root.to_string_lossy().into_owned());
    agent.context_text = crate::agent::load_context_files(&home);
    agent
}

fn cmd_skills(args: &[String]) -> ExitCode {
    let root = skills_root();
    match args.first().map(|s| s.as_str()) {
        Some("show") => {
            let name = match args.get(1) {
                Some(n) => n.clone(),
                None => {
                    eprintln!("usage: hermes-rust skills show <name>");
                    return ExitCode::from(2);
                }
            };
            match skills::load_skill_body(&root, &name) {
                Ok(body) => {
                    println!("{}", body);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("skills: {}", e);
                    ExitCode::from(2)
                }
            }
        }
        _ => {
            let idx = skills::scan_skills(&root);
            if idx.is_empty() {
                println!("(no skills found under {})", root.display());
            } else {
                for sk in &idx {
                    println!("{} — {}", sk.name, sk.description);
                }
            }
            ExitCode::SUCCESS
        }
    }
}

fn cmd_sessions_ls(limit: usize) -> ExitCode {
    let db = hermes_home().join("state.db");
    match sessions_ls(&db, limit) {
        Ok(rows) => {
            for r in rows {
                println!("{}", r);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("sessions ls: {}", e);
            ExitCode::from(2)
        }
    }
}

fn cmd_sessions_rust_ls(limit: usize) -> ExitCode {
    match rust_store().and_then(|s| s.list_sessions(limit)) {
        Ok(rows) => {
            for r in rows {
                println!("{}", r);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("sessions rust ls: {}", e);
            ExitCode::from(2)
        }
    }
}

fn cmd_sessions_rust_show(id: &str) -> ExitCode {
    match rust_store().and_then(|s| s.history(id)) {
        Ok(msgs) => {
            for m in msgs {
                match (&m.role[..], &m.content) {
                    (_, Some(c)) => println!("[{}] {}", m.role, c),
                    _ => println!("[{}]", m.role),
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("sessions rust show: {}", e);
            ExitCode::from(2)
        }
    }
}

fn cmd_chat(prompt: &str) -> ExitCode {
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    let mut on_token = |t: &str| {
        let _ = handle.write_all(t.as_bytes());
        let _ = handle.flush();
    };
    match agent.run_prompt(None, prompt, &mut on_token) {
        Ok(sid) => {
            let _ = handle.write_all(format!("\n[session {}]\n", sid).as_bytes());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("\nagent error: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_telegram() -> ExitCode {
    let token = std::env::var("TELEGRAM_BOT_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HERMES_RUST_TELEGRAM_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| crate::agent::dotenv_key(&hermes_home(), "TELEGRAM_BOT_TOKEN"))
        .filter(|s| !s.trim().is_empty());
    let Some(token) = token else {
        eprintln!("telegram: no bot token. Set TELEGRAM_BOT_TOKEN (env or ~/.hermes/.env).");
        return ExitCode::from(2);
    };
    let allowed_users: Vec<i64> = std::env::var("TELEGRAM_ALLOWED_USERS")
        .or_else(|_| {
            crate::agent::dotenv_key(&hermes_home(), "TELEGRAM_ALLOWED_USERS")
                .ok_or(std::env::VarError::NotPresent)
        })
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<i64>().ok())
                .collect()
        })
        .unwrap_or_default();
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    match gateway::serve_telegram(agent, token, allowed_users) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("telegram: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_cron() -> ExitCode {
    let jobs_path = hermes_home().join("cron").join("jobs.json");
    let load = |names: &[&str]| -> String {
        for n in names {
            if let Ok(v) = std::env::var(n) {
                if !v.trim().is_empty() {
                    return v;
                }
            }
        }
        for n in names {
            if let Some(v) = crate::agent::dotenv_key(&hermes_home(), n) {
                if !v.trim().is_empty() {
                    return v;
                }
            }
        }
        String::new()
    };
    let tokens = gateway::DeliveryTokens {
        discord_bot_token: load(&["DISCORD_BOT_TOKEN", "HERMES_RUST_DISCORD_TOKEN"]),
        whatsapp_base: {
            let b = load(&["HERMES_RUST_WHATSAPP_BRIDGE_URL", "WHATSAPP_BRIDGE_URL"]);
            if b.is_empty() {
                "http://127.0.0.1:3000".to_string()
            } else {
                b
            }
        },
        whatsapp_bridge_token: load(&[
            "HERMES_WHATSAPP_BRIDGE_TOKEN",
            "HERMES_RUST_WHATSAPP_BRIDGE_TOKEN",
            "WHATSAPP_BRIDGE_TOKEN",
        ]),
        telegram_bot_token: load(&["TELEGRAM_BOT_TOKEN", "HERMES_RUST_TELEGRAM_TOKEN"]),
    };
    let tick_secs: u64 = std::env::var("HERMES_RUST_CRON_TICK_SECS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(20);
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    match gateway::serve_cron(agent, jobs_path, tokens, tick_secs) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cron: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_whatsapp() -> ExitCode {
    let base = std::env::var("HERMES_RUST_WHATSAPP_BRIDGE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            crate::agent::dotenv_key(&hermes_home(), "WHATSAPP_BRIDGE_URL")
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "http://127.0.0.1:3000".to_string());
    let token = std::env::var("HERMES_WHATSAPP_BRIDGE_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HERMES_RUST_WHATSAPP_BRIDGE_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            crate::agent::dotenv_key(&hermes_home(), "HERMES_WHATSAPP_BRIDGE_TOKEN")
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            crate::agent::dotenv_key(&hermes_home(), "WHATSAPP_BRIDGE_TOKEN")
                .filter(|s| !s.trim().is_empty())
        });
    let Some(token) = token else {
        eprintln!(
            "whatsapp: no bridge token. Set HERMES_WHATSAPP_BRIDGE_TOKEN (env or ~/.hermes/.env)."
        );
        return ExitCode::from(2);
    };
    let poll_secs: u64 = std::env::var("HERMES_RUST_WHATSAPP_POLL_SECS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(2);
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    match gateway::serve_whatsapp(agent, base, token, poll_secs) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("whatsapp: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_discord() -> ExitCode {
    let token = std::env::var("DISCORD_BOT_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HERMES_RUST_DISCORD_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| crate::agent::dotenv_key(&hermes_home(), "DISCORD_BOT_TOKEN"))
        .filter(|s| !s.trim().is_empty());
    let Some(token) = token else {
        eprintln!("discord: no bot token. Set DISCORD_BOT_TOKEN (env or ~/.hermes/.env).");
        return ExitCode::from(2);
    };
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    match gateway::serve_discord(agent, token) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("discord: {}", e);
            ExitCode::from(1)
        }
    }
}

fn cmd_gateway(bind: &str) -> ExitCode {
    let cfg = match AgentConfig::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {}", e);
            return ExitCode::from(2);
        }
    };
    let store = match rust_store() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {}", e);
            return ExitCode::from(2);
        }
    };
    let agent = agent_with_skills(cfg, store);
    match gateway::serve(agent, bind) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gateway: {}", e);
            ExitCode::from(1)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("doctor") | None => cmd_doctor(),
        Some("sessions") => {
            // `sessions ls [N]` (Python store) | `sessions rust ls|show <id>`
            match args.get(1).map(|s| s.as_str()) {
                Some("rust") => match args.get(2).map(|s| s.as_str()) {
                    Some("show") => match args.get(3) {
                        Some(id) => cmd_sessions_rust_show(id),
                        None => {
                            eprintln!("usage: hermes-rust sessions rust show <id>");
                            ExitCode::from(2)
                        }
                    },
                    _ => {
                        let limit: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
                        cmd_sessions_rust_ls(limit)
                    }
                },
                _ => {
                    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
                    cmd_sessions_ls(limit)
                }
            }
        }
        Some("chat") => {
            let prompt = args[1..].join(" ");
            cmd_chat(if prompt.is_empty() {
                "<no prompt>"
            } else {
                &prompt
            })
        }
        Some("telegram") => cmd_telegram(),
        Some("discord") => cmd_discord(),
        Some("whatsapp") => cmd_whatsapp(),
        Some("cron") => cmd_cron(),
        Some("skills") => cmd_skills(&args[1..]),
        Some("tui") => match crate::tui::run_tui() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("tui: {}", e);
                ExitCode::from(1)
            }
        },
        Some("gateway") => {
            // `gateway [bind]` — default URL from env or 127.0.0.1:8642.
            let bind = args
                .get(1)
                .cloned()
                .or_else(|| std::env::var("HERMES_RUST_GATEWAY_BIND").ok())
                .unwrap_or_else(|| "127.0.0.1:8642".to_string());
            cmd_gateway(&bind)
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("hermes-rust {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown command: {}", other);
            eprintln!(
                "usage: hermes-rust [doctor|sessions [rust ]ls [N]|sessions rust show <id>|chat <prompt>|gateway [bind]|telegram|discord|whatsapp|cron|skills]"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn hermes_home_honors_env() {
        std::env::set_var("HERMES_HOME", "/tmp/fake-home");
        assert_eq!(hermes_home(), PathBuf::from("/tmp/fake-home"));
        std::env::remove_var("HERMES_HOME");
    }

    #[test]
    fn session_count_on_missing_db_errors() {
        let missing = Path::new("/nonexistent/hermes/state.db");
        assert!(session_count(missing).is_err());
    }

    #[test]
    fn sessions_ls_on_seeded_db() {
        let dir = std::env::temp_dir().join(format!("hermes-rust-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let db = dir.join("state.db");
        let _ = std::fs::remove_file(&db);
        {
            let conn = rusqlite::Connection::open(&db).unwrap();
            conn.execute_batch("CREATE TABLE sessions (id TEXT, title TEXT, updated_at INTEGER);")
                .unwrap();
            conn.execute(
                "INSERT INTO sessions (id, title, updated_at) VALUES ('s1', 'hello', 1)",
                [],
            )
            .unwrap();
        }
        let rows = sessions_ls(&db, 5).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].contains("s1"));
        assert_eq!(session_count(&db).unwrap(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
