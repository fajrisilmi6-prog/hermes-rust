//! Task-list persistence: ~/.hermes/todos/<session>.json style store.
//! The agent calls todo_list with an atomic operations list; the
//! file is rewritten wholesale each call (tasks are tiny).

use serde_json::{json, Value};
use std::path::PathBuf;

fn todo_path() -> PathBuf {
    let home = crate::agent::home_dir_pub();
    let session = std::env::var("HERMES_RUST_SESSION").unwrap_or_else(|_| "default".to_string());
    let safe: String = session
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    home.join("todos").join(format!("{}.json", safe))
}

fn read_todos(path: &PathBuf) -> Vec<Value> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str::<Vec<Value>>(&text).unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}

fn write_todos(path: &PathBuf, todos: &[Value]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let text = serde_json::to_string_pretty(&json!(todos)).unwrap_or_default();
    let _ = std::fs::write(path, text);
}

fn render(todos: &[Value]) -> String {
    if todos.is_empty() {
        return "todo list is empty".to_string();
    }
    let mut out = String::new();
    for (i, t) in todos.iter().enumerate() {
        let done = t.get("done").and_then(|v| v.as_bool()).unwrap_or(false);
        let mark = if done { "x" } else { " " };
        let content = t.get("content").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str(&format!("{}. [{}] {}\n", i + 1, mark, content));
    }
    out.trim_end().to_string()
}

/// Apply one atomic operations batch, mirroring the Python
/// todo_list contract (add / patch / remove / complete, each op
/// {action, content?, old_text?}). Empty operations = read only.
pub fn dispatch_todo(arguments: &str) -> String {
    let args: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
    let ops = args
        .get("operations")
        .and_then(|o| o.as_array())
        .cloned()
        .unwrap_or_default();
    let path = todo_path();
    let mut todos = read_todos(&path);
    if ops.is_empty() {
        return render(&todos);
    }
    for op in &ops {
        let action = op.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let content = op.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let old_text = op.get("old_text").and_then(|v| v.as_str()).unwrap_or("");
        match action {
            "add" => {
                if !content.trim().is_empty() {
                    todos.push(json!({"content": content.trim(), "done": false}));
                }
            }
            "complete" => {
                let needle = if old_text.is_empty() {
                    content.trim()
                } else {
                    old_text.trim()
                };
                if let Some(t) = todos
                    .iter_mut()
                    .find(|t| t.get("content").and_then(|v| v.as_str()).unwrap_or("") == needle)
                {
                    t["done"] = json!(true);
                }
            }
            "remove" => {
                let needle = if old_text.is_empty() {
                    content.trim()
                } else {
                    old_text.trim()
                };
                todos.retain(|t| {
                    t.get("content").and_then(|v| v.as_str()).unwrap_or("") != needle
                });
            }
            "patch" => {
                if let Some(t) = todos.iter_mut().find(|t| {
                    t.get("content").and_then(|v| v.as_str()).unwrap_or("") == old_text.trim()
                }) {
                    t["content"] = json!(content.trim());
                }
            }
            _ => {}
        }
    }
    write_todos(&path, &todos);
    render(&todos)
}
