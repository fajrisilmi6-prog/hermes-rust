//! hermes-rust v0 skeleton.
//!
//! Ponytail: this is the build-farm spike — CLI skeleton + doctor + read-only
//! session listing against the Python Hermes `state.db`. Real porting
//! (agent loop, LLM transports, tools, gateway platforms) lands one unit at
//! a time behind the `rust-anything analyze` migration plan.
//! Upgrade path: grow `sessions` into a full SQLite-backed store compatible
//! with `~/.hermes/state.db`, then wire the OpenAI-compatible streaming loop.

#[path = "sessions.rs"]
mod sessions;

use sessions::{session_count, sessions_ls};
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
    ExitCode::SUCCESS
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

fn cmd_chat(prompt: &str) -> ExitCode {
    // Ponytail: stub echo. The real loop (provider transports + streaming)
    // is the next spike; see README.md "Next spikes".
    println!("hermes-rust chat (v0 stub): {}", prompt);
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("doctor") | None => cmd_doctor(),
        Some("sessions") => {
            // `sessions ls [N]`
            let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
            cmd_sessions_ls(limit)
        }
        Some("chat") => {
            let prompt = args[1..].join(" ");
            cmd_chat(if prompt.is_empty() {
                "<no prompt>"
            } else {
                &prompt
            })
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("hermes-rust {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown command: {}", other);
            eprintln!("usage: hermes-rust [doctor|sessions ls [N]|chat <prompt>]");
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
