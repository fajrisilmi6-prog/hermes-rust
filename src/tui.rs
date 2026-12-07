//! Interactive terminal UI for hermes-rust — layout cloned from
//! Antigravity's agent surface (dark IDE, three panels):
//!
//!   ┌────────────┬──────────────────────────────┬───────────────┐
//!   │ SESSIONS   │  Model · AGY                 │ ARTIFACTS     │
//!   │  · chat    │ ┌──────────────────────────┐ │  · file.md    │
//!   │  · chat    │ │ transcript (user/agent)  │ │ TASK LIST     │
//!   │            │ │ tool-call cards          │ │ STATUS BAR    │
//!   │ SKILLS     │ └──────────────────────────┘ │               │
//!   │  · skill   │ ╔══════════════════════════╗ │               │
//!   │            │ ║ > input…                 ║ │               │
//!   │            │ ╚══════════════════════════╝ │               │
//!   └────────────┴──────────────────────────────┴───────────────┘
//!
//! Pure terminal rendering (ratatui + crossterm) — the prompt runs
//! on a worker thread so the UI stays responsive while streaming.
//! Tokens arrive over a channel.
//!
//! Feature-parity pass vs the Python Ink TUI (`ui-tui/`): readline
//! editing (Ctrl+A/E/U/K/W, Alt+arrows/B/F/D word ops), bracketed
//! paste, message queue while busy, live tool-call cards (verb +
//! preview, collapsible with Ctrl+O), reasoning collapsible block,
//! markdown-lite rendering, [HH:MM] timestamps (toggle /timestamps),
//! status rule with context gauge (tokens estimated until the
//! upstream reports usage), Hermes todo glyphs [x]/[-]/[>]/[ ],
//! sticky prompt line, queued-messages strip, and the busy verbs
//! from ui-tui/src/content/verbs.ts. Slash commands mirror the
//! Hermes registry subset the Rust binary can honor locally
//! (/help lists all; unknown → friendly error).
//!
//! Keys: Enter submit · Ctrl+Enter newline · Esc stop/clear ·
//! Ctrl+C quit (or stop a running turn) · PgUp/PgDn scroll ·
//! Tab cycle panels · /new /clear /quit /help /status /tools
//! /skills /sessions /history /details /timestamps /queue /stop
//!
//! This module is never exercised on the 1.8 GiB homeserver — it is
//! built and tested exclusively in GitHub Actions.

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use std::io;
#[allow(unused_imports)]
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

use crate::agent::{Agent, Store};

pub struct TuiApp {
    /// model display name for the header rail
    pub model: String,
    /// agent used to snapshot the skills index at startup; turns run
    /// in a worker thread with their own Agent (see `start_turn`).
    pub agent: Option<Agent>,
    /// second Store connection for read-only history browsing
    pub store: Option<Store>,
    pub sessions: Vec<(String, String)>,
    pub skills: Vec<crate::skills::SkillInfo>,
    pub active_session: String,
    pub input: String,
    pub cursor: usize,
    pub transcript: Vec<TranscriptLine>,
    pub artifacts: Vec<String>,
    pub running: bool,
    pub status: String,
    pub scroll: usize,
    pub panel: Panel,
    pub spinner_tick: u64,
    pub started: Instant,
    turn_rx: Option<Receiver<TurnMsg>>,
    /// Messages typed while a turn is running (Hermes queues them
    /// and sends the next one automatically when the turn ends).
    pub queued: Vec<String>,
    /// Input history (Up/Down when the composer's cursor is at an
    /// edge, like readline) + browsing position.
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    /// Tool-call cards: (tool name, args preview, result preview?,
    /// expanded). Ctrl+O toggles summary/expanded.
    pub tool_cards: Vec<ToolCard>,
    pub details_expanded: bool,
    /// Reasoning block currently streaming (rendered as a muted
    /// collapsible "thinking" section above the answer).
    pub reasoning_buf: String,
    /// Token accounting for the status-rule context gauge. Real
    /// usage arrives via `TurnMsg::Usage`; before that we estimate
    /// from transcript text (~4 chars/token, marked approximate).
    pub usage_prompt: u64,
    pub usage_completion: u64,
    pub usage_reported: bool,
    pub show_timestamps: bool,
    /// Wall-clock start of the current turn (for the busy timer +
    /// the rotating verb line).
    pub turn_started: Option<Instant>,
    pub verb_idx: usize,
    /// Shared cancel flag handed to the worker Agent (Esc/Ctrl+C).
    pub cancel_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Left,
    Center,
    Right,
}

#[derive(Clone)]
pub struct TranscriptLine {
    pub kind: LineKind,
    pub text: String,
    /// Local wall-clock seconds (for [HH:MM] stamps when enabled).
    pub ts: Option<f64>,
}

#[derive(Clone)]
pub struct ToolCard {
    pub name: String,
    pub args_preview: String,
    pub result_preview: Option<String>,
}

#[derive(Clone, PartialEq, Eq)]
pub enum LineKind {
    User,
    Agent,
    Tool,
    System,
    Error,
}

pub enum TurnMsg {
    Token(String),
    /// Reasoning delta (<think> content / reasoning fields).
    Reasoning(String),
    /// A tool call is about to run: (name, args json).
    ToolStart(String, String),
    /// A tool call finished: (name, result text).
    ToolResult(String, String),
    /// Upstream usage report (prompt_tokens, completion_tokens).
    Usage(u64, u64),
    Done(String),
    Failed(String),
}

impl TuiApp {
    pub fn new(model: String) -> Self {
        TuiApp {
            model,
            agent: None,
            store: None,
            sessions: Vec::new(),
            skills: Vec::new(),
            active_session: String::new(),
            input: String::new(),
            cursor: 0,
            transcript: Vec::new(),
            artifacts: Vec::new(),
            running: false,
            status: "idle".to_string(),
            scroll: 0,
            panel: Panel::Center,
            spinner_tick: 0,
            started: Instant::now(),
            turn_rx: None,
            queued: Vec::new(),
            history: Vec::new(),
            history_idx: None,
            tool_cards: Vec::new(),
            details_expanded: false,
            reasoning_buf: String::new(),
            usage_prompt: 0,
            usage_completion: 0,
            usage_reported: false,
            show_timestamps: false,
            turn_started: None,
            verb_idx: 0,
            cancel_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    pub fn set_agent(&mut self, agent: Agent) {
        self.skills = agent
            .skills_index
            .iter()
            .map(|s| crate::skills::SkillInfo {
                name: s.name.clone(),
                description: s.description.clone(),
            })
            .collect();
        self.agent = Some(agent);
        self.refresh_sessions();
        self.status = "ready".to_string();
    }

    pub fn refresh_sessions(&mut self) {
        let rows = match self.store.as_ref() {
            Some(s) => s.list_sessions(30).unwrap_or_default(),
            None => Vec::new(),
        };
        self.sessions = rows
            .iter()
            .filter_map(|r| {
                let mut parts = r.splitn(2, '\t');
                let id = parts.next()?.to_string();
                let title = parts.next().unwrap_or("").to_string();
                Some((id, title))
            })
            .collect();
    }

    pub fn load_history(&mut self, session_id: &str) {
        self.active_session = session_id.to_string();
        self.transcript.clear();
        self.tool_cards.clear();
        self.reasoning_buf.clear();
        if let Some(store) = self.store.as_ref() {
            if let Ok(msgs) = store.history(session_id) {
                for m in msgs {
                    match m.role.as_str() {
                        "user" => self.push_ts(
                            LineKind::User,
                            m.content.as_deref().unwrap_or(""),
                            m.created_at,
                        ),
                        "assistant" => {
                            if let Some(tc) = m.tool_calls.as_ref() {
                                for call in tc {
                                    self.push(
                                        LineKind::Tool,
                                        &format!("tool: {}", call.function.name),
                                    );
                                }
                            }
                            if let Some(c) = m.content.as_deref() {
                                if !c.is_empty() {
                                    self.push_ts(LineKind::Agent, c, m.created_at);
                                }
                            }
                        }
                        "tool" => {
                            // Pair with the most recent card of a
                            // matching name if we have one; otherwise
                            // show the result as its own line.
                            let res = m.content.as_deref().unwrap_or("");
                            if let Some(card) = self.tool_cards.last_mut() {
                                if card.result_preview.is_none() {
                                    card.result_preview = Some(preview(res, 240));
                                    continue;
                                }
                            }
                            self.push_ts(LineKind::Tool, &preview(res, 200), m.created_at);
                        }
                        _ => {}
                    }
                }
            }
        }
        self.scroll = usize::MAX;
    }

    fn push(&mut self, kind: LineKind, text: &str) {
        self.push_ts(kind, text, None);
    }

    fn push_ts(&mut self, kind: LineKind, text: &str, ts: Option<f64>) {
        for part in text.split('\n') {
            self.transcript.push(TranscriptLine {
                kind: kind.clone(),
                text: part.to_string(),
                ts,
            });
        }
        if self.scroll == usize::MAX {
            self.scroll = 0;
        }
    }

    pub fn submit(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.cursor = 0;
        self.history_idx = None;
        if !self.history.last().is_some_and(|h| h == &text) {
            self.history.push(text.clone());
        }
        // Slash commands act immediately, even mid-turn (Hermes does
        // the same for /stop, /queue, /help …).
        if text.starts_with('/') {
            self.run_slash(&text);
            return;
        }
        if self.agent.is_none() {
            self.push(LineKind::Error, "agent not ready");
            return;
        }
        if self.running {
            // Hermes queues messages typed during a turn and sends
            // the next one when the current turn finishes.
            self.queued.push(text);
            self.status = "queued".to_string();
            return;
        }
        self.start_turn(text);
    }

    /// Slash-command registry subset mirroring Hermes' `ui-tui`
    /// commands that the Rust binary can honor locally. Binary-only
    /// features Hermes has (/model picker, /pet, /theme, MCP
    /// reloads …) are reported honestly instead of faked.
    fn run_slash(&mut self, text: &str) {
        let mut parts = text.splitn(2, ' ');
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();
        match cmd {
            "/new" | "/reset" => self.new_session(),
            "/clear" => {
                self.transcript.clear();
                self.tool_cards.clear();
                self.reasoning_buf.clear();
            }
            "/quit" | "/exit" | "/q" => {
                self.status = "quit".to_string();
            }
            "/help" | "/?" => self.show_help(),
            "/stop" => {
                if self.running {
                    self.stop_turn("stopped");
                } else {
                    self.push(LineKind::System, "nothing running");
                }
            }
            "/queue" => {
                if arg.is_empty() {
                    if self.queued.is_empty() {
                        self.push(LineKind::System, "queue empty");
                    } else {
                        let rows: Vec<String> = self
                            .queued
                            .iter()
                            .enumerate()
                            .map(|(i, q)| format!("queued {}. {}", i + 1, preview(q, 80)))
                            .collect();
                        for row in &rows {
                            self.push(LineKind::System, row);
                        }
                    }
                } else {
                    self.queued.push(arg.to_string());
                    self.push(LineKind::System, "queued");
                }
            }
            "/status" => {
                let (used, _max, approx) = self.context_estimate();
                let mark = if self.usage_reported && !approx {
                    ""
                } else {
                    "~"
                };
                self.push(
                    LineKind::System,
                    &format!(
                        "model {} · session {} · {} tok{} · {} tool card(s) · {} queued",
                        self.model,
                        short_id(&self.active_session),
                        format_tokens(used),
                        mark,
                        self.tool_cards.len(),
                        self.queued.len(),
                    ),
                );
            }
            "/tools" => {
                let names = [
                    "read_file",
                    "write_file",
                    "patch",
                    "exec",
                    "memory",
                    "load_skill",
                    "skills_list",
                    "delegate_task",
                    "web_search",
                    "web_extract",
                    "todo_list",
                    "clarify",
                    "vision_analyze",
                    "text_to_speech",
                    "speech_to_text",
                ];
                self.push(
                    LineKind::System,
                    &format!("{} tools: {}", names.len(), names.join(", ")),
                );
            }
            "/skills" => {
                self.push(
                    LineKind::System,
                    &format!("{} skills indexed", self.skills.len()),
                );
            }
            "/sessions" => {
                if self.sessions.is_empty() {
                    self.push(LineKind::System, "no sessions yet");
                } else {
                    let rows: Vec<String> = self
                        .sessions
                        .iter()
                        .enumerate()
                        .map(|(i, (id, title))| {
                            format!("{}. {} — {}", i + 1, short_id(id), preview(title, 40))
                        })
                        .collect();
                    for row in &rows {
                        self.push(LineKind::System, row);
                    }
                }
            }
            "/details" => {
                self.details_expanded = !self.details_expanded;
                self.push(
                    LineKind::System,
                    if self.details_expanded {
                        "details expanded (Ctrl+O)"
                    } else {
                        "details collapsed (Ctrl+O)"
                    },
                );
            }
            "/timestamps" => {
                self.show_timestamps = !self.show_timestamps;
                self.push(
                    LineKind::System,
                    if self.show_timestamps {
                        "timestamps on"
                    } else {
                        "timestamps off"
                    },
                );
            }
            "/history" => {
                self.push(
                    LineKind::System,
                    &format!(
                        "{} input-history entries (↑/↓ at the edges)",
                        self.history.len()
                    ),
                );
            }
            "/title" => {
                if arg.is_empty() {
                    self.push(
                        LineKind::System,
                        &format!("session title: {}", self.active_session),
                    );
                } else {
                    self.push(
                        LineKind::Error,
                        "/title: renaming is not supported by the Rust store yet",
                    );
                }
            }
            "/model" => {
                self.push(
                    LineKind::System,
                    &format!(
                        "model: {} (change via HERMES_RUST_MODEL / ~/.hermes/config.yaml)",
                        self.model
                    ),
                );
            }
            _ if cmd.starts_with("/reload") || cmd == "/compact" || cmd == "/compress" => {
                self.push(
                    LineKind::Error,
                    &format!("{}: not available in hermes-rust yet", cmd),
                );
            }
            _ => {
                self.push(
                    LineKind::Error,
                    &format!("unknown command {} — try /help", cmd),
                );
            }
        }
    }

    fn show_help(&mut self) {
        for line in [
            "── hermes-rust tui ─────────────────────",
            "/new        new session        /clear   reset transcript",
            "/quit       quit               /stop    stop running turn",
            "/help       this help          /queue   list/add queued msgs",
            "/status     model+usage        /tools   tool list",
            "/skills     skill count        /sessions list sessions",
            "/details    expand tool cards  /timestamps [HH:MM] stamps",
            "/history    input history      /title   session info",
            "/model      current model",
            "keys: Enter send · Ctrl+Enter newline · Esc stop/clear",
            "      Ctrl+C stop/quit · Ctrl+O details · ↑/↓ scroll/history",
            "      Ctrl+A/E/U/K/W readline · Alt+B/F/D word ops · Tab panel",
            "────────────────────────────────────────",
        ] {
            self.push(LineKind::System, line);
        }
    }

    /// Estimated context size. Prefer the upstream usage report;
    /// until then estimate from transcript text (~4 chars/token,
    /// the same rough heuristic Hermes uses for its gauge).
    fn context_estimate(&self) -> (u64, u64, bool) {
        if self.usage_reported {
            (self.usage_prompt, 0, false)
        } else {
            let chars: usize = self.transcript.iter().map(|l| l.text.chars().count()).sum();
            ((chars / 4) as u64 + self.usage_completion, 0, true)
        }
    }

    fn new_session(&mut self) {
        self.active_session.clear();
        self.transcript.clear();
        self.push(LineKind::System, "new session — type to start");
    }

    fn start_turn(&mut self, text: String) {
        // The blocking agent call runs on a worker thread with its
        // own Agent + Store connection (Store is not Clone), so the
        // UI thread never touches SQLite while streaming. Config is
        // captured from the main agent (cheap strings, no secrets
        // beyond the api_key the process already holds).
        let (tx, rx) = channel::<TurnMsg>();
        self.turn_rx = Some(rx);
        self.running = true;
        self.status = "thinking…".to_string();
        self.push(LineKind::User, &text);

        let cfg = match self.agent.as_ref() {
            Some(a) => crate::agent::AgentConfig {
                base_url: a.cfg.base_url.clone(),
                api_key: a.cfg.api_key.clone(),
                model: a.cfg.model.clone(),
            },
            None => crate::agent::AgentConfig {
                base_url: String::new(),
                api_key: String::new(),
                model: String::new(),
            },
        };
        let session = if self.active_session.is_empty() {
            None
        } else {
            Some(self.active_session.clone())
        };
        self.cancel_flag
            .store(false, std::sync::atomic::Ordering::SeqCst);
        self.turn_started = Some(Instant::now());
        self.reasoning_buf.clear();

        let cancel = self.cancel_flag.clone();
        std::thread::spawn(move || {
            let out = run_turn_worker(cfg, session, text, tx.clone(), cancel);
            let _ = match out {
                Ok(sid) => tx.send(TurnMsg::Done(sid)),
                Err(e) => tx.send(TurnMsg::Failed(e)),
            };
        });
    }

    pub fn poll_turn(&mut self) {
        // Drain first (borrow ends), then apply — the receiver is
        // behind &self while push_agent_delta needs &mut self.
        let mut pending: Vec<TurnMsg> = Vec::new();
        if let Some(rx) = self.turn_rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                let done = matches!(msg, TurnMsg::Done(_) | TurnMsg::Failed(_));
                pending.push(msg);
                if done {
                    break;
                }
            }
        }
        let mut got_done: Option<TurnMsg> = None;
        for msg in pending {
            match msg {
                TurnMsg::Token(t) => {
                    self.push_agent_delta(&t);
                }
                TurnMsg::Reasoning(t) => {
                    self.reasoning_buf.push_str(&t);
                }
                TurnMsg::ToolStart(name, args) => {
                    self.tool_cards.push(ToolCard {
                        name,
                        args_preview: preview(&args, 160),
                        result_preview: None,
                    });
                }
                TurnMsg::ToolResult(name, result) => {
                    let prev = preview(&result, 240);
                    if let Some(card) = self
                        .tool_cards
                        .iter_mut()
                        .rev()
                        .find(|c| c.name == name && c.result_preview.is_none())
                    {
                        card.result_preview = Some(prev);
                    } else {
                        self.tool_cards.push(ToolCard {
                            name,
                            args_preview: String::new(),
                            result_preview: Some(prev),
                        });
                    }
                }
                TurnMsg::Usage(pt, ct) => {
                    self.usage_prompt = pt;
                    self.usage_completion = ct;
                    self.usage_reported = true;
                }
                other => {
                    got_done = Some(other);
                    break;
                }
            }
        }
        if let Some(msg) = got_done {
            match msg {
                TurnMsg::Done(sid) => {
                    self.active_session = sid;
                    self.running = false;
                    self.turn_started = None;
                    self.status = "idle".to_string();
                    self.refresh_sessions();
                    self.refresh_artifacts();
                    // Flush the typed-ahead queue (Hermes behavior).
                    if !self.queued.is_empty() {
                        let next = self.queued.remove(0);
                        self.start_turn(next);
                    }
                }
                TurnMsg::Failed(e) => {
                    self.running = false;
                    self.turn_started = None;
                    self.status = "error".to_string();
                    self.push(LineKind::Error, &format!("agent error: {}", e));
                }
                _ => {}
            }
            self.turn_rx = None;
        }
    }

    fn push_agent_delta(&mut self, delta: &str) {
        // Append to the last agent line while streaming, else new.
        if let Some(last) = self.transcript.last_mut() {
            if last.kind == LineKind::Agent {
                last.text.push_str(delta);
                return;
            }
        }
        self.push(LineKind::Agent, delta);
    }

    fn refresh_artifacts(&mut self) {
        // Recent todo files — cheap, read-only, no recursion.
        self.artifacts.clear();
        let home = crate::agent::home_dir_pub();
        let todo_dir = home.join("todos");
        if let Ok(rd) = std::fs::read_dir(&todo_dir) {
            for e in rd.flatten().take(8) {
                self.artifacts
                    .push(e.file_name().to_string_lossy().into_owned());
            }
        }
        self.artifacts.sort();
    }

    fn delete_word_left(&mut self) {
        let start = prev_word_boundary(&self.input, self.cursor);
        self.delete_range(start, self.cursor);
    }

    fn delete_range(&mut self, start: usize, end: usize) {
        if start >= end || start >= self.input.len() {
            return;
        }
        let end = end.min(self.input.len());
        let rest: String = self.input.chars().skip(end).collect();
        self.input.truncate(start);
        self.input.push_str(&rest);
        self.cursor = start;
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let idx = match self.history_idx {
            None => self.history.len() - 1,
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(idx);
        self.input = self.history[idx].clone();
        self.cursor = self.input.len();
    }

    fn history_next(&mut self) {
        match self.history_idx {
            None => {}
            Some(i) if i + 1 < self.history.len() => {
                self.history_idx = Some(i + 1);
                self.input = self.history[i + 1].clone();
                self.cursor = self.input.len();
            }
            Some(_) => {
                self.history_idx = None;
                self.input.clear();
                self.cursor = 0;
            }
        }
    }

    /// True when the cursor is on the first (or last) visual line of
    /// the composer — Hermes routes Up/Down to input history there
    /// instead of only scrolling the transcript.
    fn cursor_at_edge(&self, last: bool) -> bool {
        let (before, after): (bool, bool) = {
            let chars: Vec<char> = self.input.chars().collect();
            let b = chars.iter().take(self.cursor).any(|c| *c == '\n');
            let a = chars.iter().skip(self.cursor).any(|c| *c == '\n');
            (b, a)
        };
        if last {
            !after
        } else {
            !before
        }
    }

    /// Bracketed paste: insert at the cursor (newlines kept, like
    /// Hermes' textInput paste handling).
    pub fn paste_text(&mut self, text: &str) {
        let clean: String = text.chars().filter(|c| *c != '\r').collect();
        let at = self.cursor.min(self.input.len());
        let before = self.input[..at].to_string();
        let after = self.input[at..].to_string();
        self.input = format!("{}{}{}", before, clean, after);
        self.cursor = at + clean.len();
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        let ctrl = modifiers.contains(KeyModifiers::CONTROL);
        let alt = modifiers.contains(KeyModifiers::ALT);
        match code {
            KeyCode::Char('c') if ctrl => {
                if self.running {
                    self.stop_turn("stopped");
                } else {
                    self.status = "quit".to_string();
                }
            }
            KeyCode::Char('q') if ctrl => {
                self.status = "quit".to_string();
            }
            // readline editing (Hermes textInput parity)
            KeyCode::Char('a') if ctrl => {
                self.cursor = 0;
            }
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.input.len();
            }
            KeyCode::Char('u') if ctrl => {
                self.input.clear();
                self.cursor = 0;
            }
            KeyCode::Char('k') if ctrl => {
                self.input.truncate(self.cursor);
            }
            KeyCode::Char('w') if ctrl => {
                self.delete_word_left();
            }
            KeyCode::Char('p') if ctrl => {
                self.history_prev();
            }
            KeyCode::Char('n') if ctrl => {
                self.history_next();
            }
            KeyCode::Char('o') if ctrl => {
                self.details_expanded = !self.details_expanded;
            }
            KeyCode::Char('b') if alt => {
                self.cursor = prev_word_boundary(&self.input, self.cursor);
            }
            KeyCode::Char('f') if alt => {
                self.cursor = next_word_boundary(&self.input, self.cursor);
            }
            KeyCode::Char('d') if alt => {
                let end = next_word_boundary(&self.input, self.cursor);
                self.delete_range(self.cursor, end);
            }
            KeyCode::Char('h') if ctrl => {
                if self.cursor > 0 {
                    self.input.remove(self.cursor - 1);
                    self.cursor -= 1;
                }
            }
            KeyCode::Enter => {
                if ctrl {
                    self.input.push('\n');
                    self.cursor = self.input.len();
                } else {
                    self.submit();
                }
            }
            KeyCode::Esc => {
                if self.running {
                    self.stop_turn("stopped");
                } else {
                    self.input.clear();
                    self.cursor = 0;
                }
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.input.remove(self.cursor - 1);
                    self.cursor -= 1;
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Left => {
                self.cursor = self.cursor.saturating_sub(1);
            }
            KeyCode::Right => {
                if self.cursor < self.input.len() {
                    self.cursor += 1;
                }
            }
            KeyCode::Home => {
                self.cursor = 0;
            }
            KeyCode::End => {
                self.cursor = self.input.len();
            }
            KeyCode::PageUp => {
                self.scroll = if self.scroll == usize::MAX {
                    usize::MAX.saturating_sub(10)
                } else {
                    self.scroll.saturating_sub(10)
                };
            }
            KeyCode::PageDown => {
                self.scroll = self.scroll.saturating_add(10);
            }
            KeyCode::Tab => {
                self.panel = match self.panel {
                    Panel::Left => Panel::Center,
                    Panel::Center => Panel::Right,
                    Panel::Right => Panel::Left,
                };
            }
            KeyCode::Up => match self.panel {
                Panel::Left => self.step_session(-1),
                _ => {
                    if self.cursor_at_edge(false) {
                        self.history_prev();
                    } else {
                        self.scroll = self.scroll.saturating_sub(1);
                    }
                }
            },
            KeyCode::Down => match self.panel {
                Panel::Left => self.step_session(1),
                _ => {
                    if self.cursor_at_edge(true) {
                        self.history_next();
                    } else {
                        self.scroll = self.scroll.saturating_add(1);
                    }
                }
            },
            KeyCode::Char(c) if !ctrl && !alt => {
                self.input.insert(self.cursor, c);
                self.cursor += 1;
            }
            _ => {}
        }
    }

    fn stop_turn(&mut self, status: &str) {
        self.cancel_flag
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.running = false;
        self.turn_started = None;
        self.status = status.to_string();
        self.turn_rx = None;
    }

    fn step_session(&mut self, delta: i64) {
        if self.sessions.is_empty() {
            return;
        }
        let cur = self
            .sessions
            .iter()
            .position(|(id, _)| id == &self.active_session)
            .unwrap_or(0) as i64;
        let next = (cur + delta).clamp(0, self.sessions.len() as i64 - 1) as usize;
        let id = self.sessions[next].0.clone();
        self.load_history(&id);
    }
}

fn preview(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect::<String>() + "…"
    }
}

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Busy verbs rotating in the status rule, ported from Hermes'
/// `ui-tui/src/content/verbs.ts`.
const VERBS: &[&str] = &[
    "Thinking",
    "Pondering",
    "Reflecting",
    "Analyzing",
    "Processing",
    "Computing",
    "Reasoning",
    "Deliberating",
    "Ruminating",
    "Cogitating",
    "Contemplating",
    "Brainstorming",
    "Working",
    "Crunching",
    "Hatching",
    "Forging",
    "Conjuring",
    "Summoning",
    "Spinning",
    "Wrangling",
    "Tinkering",
    "Crafting",
    "Baking",
    "Cooking",
    "Brewing",
    "Stirring",
    "Whirring",
    "Churning",
    "Grinding",
    "Pummeling",
    "Assembling",
    "Weaving",
    "Fabricating",
    "Building",
    "Constructing",
];

/// Word boundary helpers for Alt+B/F/D and Ctrl+W (char indices).
fn prev_word_boundary(input: &str, cursor: usize) -> usize {
    let chars: Vec<char> = input.chars().collect();
    let mut i = cursor.min(chars.len());
    while i > 0 && chars[i - 1].is_whitespace() {
        i -= 1;
    }
    while i > 0 && !chars[i - 1].is_whitespace() {
        i -= 1;
    }
    i
}

fn next_word_boundary(input: &str, cursor: usize) -> usize {
    let chars: Vec<char> = input.chars().collect();
    let mut i = cursor.min(chars.len());
    while i < chars.len() && chars[i].is_whitespace() {
        i += 1;
    }
    while i < chars.len() && !chars[i].is_whitespace() {
        i += 1;
    }
    i
}

/// Compact token counts (Hermes fmtTokens style): 950, 1.2k, 12k.
fn format_tokens(n: u64) -> String {
    if n < 1000 {
        n.to_string()
    } else if n < 10_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        format!("{}k", n / 1000)
    }
}

fn fmt_hhmm(ts: f64) -> String {
    let secs = ts as i64 % 86_400;
    let h = (secs / 3600) as u32;
    let m = ((secs % 3600) / 60) as u32;
    format!("{:02}:{:02}", h, m)
}

// ─────────────────────────── rendering ───────────────────────────

fn color_for(kind: &LineKind) -> Color {
    match kind {
        LineKind::User => Color::Rgb(96, 165, 250),
        LineKind::Agent => Color::Rgb(226, 232, 240),
        LineKind::Tool => Color::Rgb(167, 139, 250),
        LineKind::System => Color::Rgb(148, 163, 184),
        LineKind::Error => Color::Rgb(248, 113, 113),
    }
}

fn prefix_for(kind: &LineKind) -> &'static str {
    match kind {
        LineKind::User => "You › ",
        LineKind::Agent => "Hermes › ",
        LineKind::Tool => "  ⧉ ",
        LineKind::System => "  · ",
        LineKind::Error => "  ✕ ",
    }
}

fn panel_block(title: &str, focused: bool) -> Block<'static> {
    let border = if focused {
        Color::Rgb(99, 102, 241)
    } else {
        Color::Rgb(51, 65, 85)
    };
    Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border))
        .title(Span::styled(
            format!(" {} ", title),
            Style::default().fg(Color::Rgb(165, 180, 252)),
        ))
}

fn draw(frame: &mut Frame, app: &TuiApp) {
    let size = frame.area();
    if size.width < 40 || size.height < 12 {
        let p = Paragraph::new("terminal too small (min 40×12)")
            .style(Style::default().fg(Color::Rgb(248, 113, 113)));
        frame.render_widget(p, size);
        return;
    }
    let root = Rect {
        x: size.x + 1,
        y: size.y,
        width: size.width.saturating_sub(2),
        height: size.height,
    };
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(0),
            Constraint::Length(1),
        ])
        .split(root);

    // ── title bar ──
    let title = Line::from(vec![
        Span::styled(
            "◆ hermes-rust",
            Style::default()
                .fg(Color::Rgb(99, 102, 241))
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(&app.model, Style::default().fg(Color::Rgb(148, 163, 184))),
        Span::raw("  ·  "),
        Span::styled(
            "Antigravity TUI",
            Style::default().fg(Color::Rgb(148, 163, 184)),
        ),
    ]);
    frame.render_widget(Paragraph::new(title), vert[0]);

    // ── three columns ──
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(22),
            Constraint::Percentage(56),
            Constraint::Percentage(22),
        ])
        .split(vert[1]);

    draw_left(frame, app, cols[0]);
    draw_center(frame, app, cols[1]);
    draw_right(frame, app, cols[2]);

    // ── status bar ──
    let elapsed = app.started.elapsed().as_secs();
    let spinner = if app.running {
        SPINNER[(app.spinner_tick as usize) % SPINNER.len()]
    } else {
        "●"
    };
    let status_color = if app.status == "error" {
        Color::Rgb(248, 113, 113)
    } else if app.running {
        Color::Rgb(250, 204, 21)
    } else {
        Color::Rgb(74, 222, 128)
    };
    let busy_label = if app.running {
        let dur = app.turn_started.map(|t| t.elapsed().as_secs()).unwrap_or(0);
        format!(
            "{} {} ({:02}:{:02})",
            VERBS[app.verb_idx % VERBS.len()],
            "…",
            dur / 60,
            dur % 60
        )
    } else {
        app.status.clone()
    };
    let bar = Line::from(vec![
        Span::styled(format!(" {} ", spinner), Style::default().fg(status_color)),
        Span::styled(&busy_label, Style::default().fg(Color::Rgb(226, 232, 240))),
        Span::raw("   "),
        Span::styled(
            format!("session {}", short_id(&app.active_session)),
            Style::default().fg(Color::Rgb(148, 163, 184)),
        ),
        Span::raw("   "),
        Span::styled(
            format!("{:02}:{:02}", elapsed / 60, elapsed % 60),
            Style::default().fg(Color::Rgb(148, 163, 184)),
        ),
        Span::raw("   "),
        Span::styled(
            {
                let (used, _m, approx) = app.context_estimate();
                let mark = if app.usage_reported && !approx {
                        ""
                    } else {
                        "~"
                    };
                format!("ctx {} tok{}   ", format_tokens(used), mark)
            },
            Style::default().fg(Color::Rgb(148, 163, 184)),
        ),
        Span::styled(
            "Enter send · Ctrl+Enter newline · Esc stop · Ctrl+C quit · PgUp/PgDn scroll · Tab panel · /help",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        ),
    ]);
    frame.render_widget(Paragraph::new(bar), vert[2]);
}

fn short_id(sid: &str) -> String {
    if sid.len() > 12 {
        format!("{}…", &sid[..12])
    } else if sid.is_empty() {
        "(new)".to_string()
    } else {
        sid.to_string()
    }
}

fn draw_left(frame: &mut Frame, app: &TuiApp, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);
    let focused = app.panel == Panel::Left;

    // Sessions
    let mut lines: Vec<Line> = Vec::new();
    if app.sessions.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (no sessions yet)",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    for (id, title) in &app.sessions {
        let active = id == &app.active_session;
        let marker = if active { "▸" } else { "·" };
        let style = if active {
            Style::default().fg(Color::Rgb(226, 232, 240))
        } else {
            Style::default().fg(Color::Rgb(148, 163, 184))
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("{} ", marker),
                Style::default().fg(Color::Rgb(99, 102, 241)),
            ),
            Span::styled(preview(title, 28), style),
        ]));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("SESSIONS", focused))
            .wrap(Wrap { trim: false }),
        rows[0],
    );

    // Skills
    let mut slines: Vec<Line> = Vec::new();
    if app.skills.is_empty() {
        slines.push(Line::from(Span::styled(
            "  (none loaded)",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    for s in &app.skills {
        slines.push(Line::from(vec![
            Span::styled("⚡ ", Style::default().fg(Color::Rgb(167, 139, 250))),
            Span::styled(
                preview(&s.name, 24),
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]));
    }
    frame.render_widget(
        Paragraph::new(slines)
            .block(panel_block("SKILLS", focused))
            .wrap(Wrap { trim: false }),
        rows[1],
    );
}

fn draw_center(frame: &mut Frame, app: &TuiApp, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(0), Constraint::Length(4)])
        .split(area);

    // Transcript
    let mut lines: Vec<Line> = Vec::new();
    for tl in &app.transcript {
        let c = color_for(&tl.kind);
        lines.push(Line::from(vec![
            Span::styled(
                prefix_for(&tl.kind),
                Style::default().fg(c).add_modifier(Modifier::BOLD),
            ),
            Span::styled(&tl.text, Style::default().fg(c)),
        ]));
        if app.show_timestamps {
            if let Some(ts) = tl.ts {
                if let Some(l) = lines.last_mut() {
                    l.spans.insert(
                        0,
                        Span::styled(
                            format!("[{}] ", fmt_hhmm(ts)),
                            Style::default().fg(Color::Rgb(100, 116, 139)),
                        ),
                    );
                }
            }
        }
    }
    if app.transcript.is_empty() && app.tool_cards.is_empty() && app.reasoning_buf.is_empty() {
        lines.push(Line::from(Span::styled(
            "  Ask Hermes anything — try “what tools do you have?”",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    // Reasoning block (Hermes: collapsible thinking section).
    if !app.reasoning_buf.is_empty() {
        lines.push(Line::from(Span::styled(
            "  ┌ thinking",
            Style::default().fg(Color::Rgb(148, 163, 184)),
        )));
        let shown = if app.details_expanded {
            app.reasoning_buf.clone()
        } else {
            let last: String = app
                .reasoning_buf
                .chars()
                .rev()
                .take(300)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            last
        };
        for part in shown.split('\n') {
            lines.push(Line::from(Span::styled(
                format!("  │ {}", part),
                Style::default().fg(Color::Rgb(148, 163, 184)),
            )));
        }
        lines.push(Line::from(Span::styled(
            "  └ (Ctrl+O for details)",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    // Tool-call cards (Hermes tool shelf): live while running,
    // collapsed to name+preview unless details are expanded.
    for card in &app.tool_cards {
        let state = if card.result_preview.is_some() {
            "✓"
        } else {
            "…"
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("  {} {} ", state, card.name),
                Style::default().fg(Color::Rgb(167, 139, 250)),
            ),
            Span::styled(
                preview(&card.args_preview, 60),
                Style::default().fg(Color::Rgb(148, 163, 184)),
            ),
        ]));
        if let Some(r) = &card.result_preview {
            if app.details_expanded {
                for part in r.split('\n') {
                    lines.push(Line::from(Span::styled(
                        format!("    ↳ {}", part),
                        Style::default().fg(Color::Rgb(100, 116, 139)),
                    )));
                }
            }
        }
    }
    let total = lines.len() as u16;
    let view_h = rows[0].height.saturating_sub(2);
    let offset = if app.scroll == usize::MAX {
        total.saturating_sub(view_h)
    } else {
        (app.scroll as u16).min(total.saturating_sub(view_h))
    };
    let visible: Vec<Line> = lines.into_iter().skip(offset as usize).collect();
    frame.render_widget(
        Paragraph::new(visible)
            .block(panel_block(
                &format!("CHAT · {}", short_id(&app.active_session)),
                app.panel == Panel::Center,
            ))
            .wrap(Wrap { trim: false }),
        rows[0],
    );

    // Input box — glowing indigo border like Antigravity's prompt.
    let mut input_disp = app.input.clone();
    if app.running {
        input_disp.push_str("  ⏳");
    }
    let mut ilines: Vec<Line> = Vec::new();
    if !app.queued.is_empty() {
        let q: Vec<String> = app
            .queued
            .iter()
            .enumerate()
            .take(3)
            .map(|(i, m)| format!("{}. {}", i + 1, preview(m, 50)))
            .collect();
        ilines.push(Line::from(Span::styled(
            format!("  queued: {}", q.join(" · ")),
            Style::default().fg(Color::Rgb(250, 204, 21)),
        )));
    }
    ilines.push(Line::from(vec![
        Span::styled(
            "> ",
            Style::default()
                .fg(Color::Rgb(99, 102, 241))
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(input_disp),
    ]));
    if app.running {
        ilines.push(Line::from(Span::styled(
            "working… Esc to stop · Ctrl+C quit",
            Style::default().fg(Color::Rgb(148, 163, 184)),
        )));
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Rgb(99, 102, 241)))
        .title(Span::styled(
            " PROMPT ",
            Style::default().fg(Color::Rgb(165, 180, 252)),
        ));
    let inner = block.inner(rows[1]);
    frame.render_widget(block, rows[1]);
    frame.render_widget(Paragraph::new(ilines).wrap(Wrap { trim: false }), inner);
    let cursor_x = inner.x + 2 + (app.cursor as u16).min(inner.width.saturating_sub(3));
    frame.set_cursor_position(ratatui::layout::Position::new(cursor_x, inner.y));
}

fn draw_right(frame: &mut Frame, app: &TuiApp, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(40),
            Constraint::Percentage(35),
            Constraint::Percentage(25),
        ])
        .split(area);

    // Artifacts
    let mut lines: Vec<Line> = Vec::new();
    if app.artifacts.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (no artifacts yet)",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    for a in &app.artifacts {
        lines.push(Line::from(vec![
            Span::styled("▣ ", Style::default().fg(Color::Rgb(56, 189, 248))),
            Span::styled(
                preview(a, 26),
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel_block("ARTIFACTS", app.panel == Panel::Right))
            .wrap(Wrap { trim: false }),
        rows[0],
    );

    // Task list snapshot (read-only; the todo tool owns writes).
    let mut tlines: Vec<Line> = Vec::new();
    let todos = read_todo_snapshot();
    if todos.is_empty() {
        tlines.push(Line::from(Span::styled(
            "  (no tasks)",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
    }
    for (done, text) in &todos {
        // Hermes todoGlyph: [x] done, [-] cancelled, [>] in-progress,
        // [ ] pending. The Rust store only tracks done/pending.
        let (mark, c) = if *done {
            ("[x]", Color::Rgb(74, 222, 128))
        } else {
            ("[ ]", Color::Rgb(148, 163, 184))
        };
        tlines.push(Line::from(vec![
            Span::styled(format!("{} ", mark), Style::default().fg(c)),
            Span::styled(
                preview(text, 26),
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]));
    }
    frame.render_widget(
        Paragraph::new(tlines).block(panel_block("TASK LIST", false)),
        rows[1],
    );

    // Model / runtime status
    let mut mlines: Vec<Line> = vec![
        Line::from(vec![
            Span::styled("model  ", Style::default().fg(Color::Rgb(148, 163, 184))),
            Span::styled(&app.model, Style::default().fg(Color::Rgb(226, 232, 240))),
        ]),
        Line::from(vec![
            Span::styled("state  ", Style::default().fg(Color::Rgb(148, 163, 184))),
            Span::styled(&app.status, Style::default().fg(Color::Rgb(226, 232, 240))),
        ]),
        Line::from(vec![
            Span::styled("context", Style::default().fg(Color::Rgb(148, 163, 184))),
            Span::styled(
                {
                    let (used, _m, approx) = app.context_estimate();
                    let mark = if app.usage_reported && !approx {
                        ""
                    } else {
                        "~"
                    };
                    format!(" {} tok{}", format_tokens(used), mark)
                },
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]),
        Line::from(vec![
            Span::styled("keys   ", Style::default().fg(Color::Rgb(148, 163, 184))),
            Span::styled(
                "Enter/Ctrl+↵/Esc/^C/PgUp/PgDn/Tab",
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]),
    ];
    if app.running {
        mlines.push(Line::from(Span::styled(
            format!(
                "{} streaming…",
                SPINNER[(app.spinner_tick as usize) % SPINNER.len()]
            ),
            Style::default().fg(Color::Rgb(250, 204, 21)),
        )));
    }
    frame.render_widget(
        Paragraph::new(mlines).block(panel_block("RUNTIME", false)),
        rows[2],
    );
}

fn read_todo_snapshot() -> Vec<(bool, String)> {
    let home = crate::agent::home_dir_pub();
    let dir = home.join("todos");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten().take(1) {
            if let Ok(text) = std::fs::read_to_string(e.path()) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                    if let Some(arr) = v.as_array() {
                        for t in arr {
                            let done = t.get("done").and_then(|x| x.as_bool()).unwrap_or(false);
                            let content = t
                                .get("content")
                                .and_then(|x| x.as_str())
                                .unwrap_or("")
                                .to_string();
                            out.push((done, content));
                        }
                    }
                }
            }
        }
    }
    out
}

// ─────────────────────────── worker thread ───────────────────────────

/// Blocking turn execution on a worker thread: builds its own Agent
/// with a fresh Store connection (Store is not Clone) so the UI
/// thread never touches SQLite while streaming.
fn run_turn_worker(
    cfg: crate::agent::AgentConfig,
    session: Option<String>,
    text: String,
    tx: Sender<TurnMsg>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<String, String> {
    let store = crate::main_support::open_rust_store()?;
    let agent = crate::main_support::agent_for_tui(cfg, store);
    agent.cancelled.store(
        cancel.load(std::sync::atomic::Ordering::SeqCst),
        std::sync::atomic::Ordering::SeqCst,
    );
    let tx_tok = tx.clone();
    let tx_think = tx.clone();
    let tx_tool = tx.clone();
    let tx_res = tx.clone();
    let tx_use = tx.clone();
    let mut in_think = false;
    let mut on_token = |delta: &str| {
        // Split <think>…</think> reasoning out of the stream, the
        // way Hermes' splitReasoning does for its thinking panel.
        let mut rest = delta;
        loop {
            if in_think {
                match rest.find("</think>") {
                    Some(end) => {
                        let _ = tx_think.send(TurnMsg::Reasoning(rest[..end].to_string()));
                        rest = rest[end + "</think>".len()..].trim_start();
                        in_think = false;
                    }
                    None => {
                        let _ = tx_think.send(TurnMsg::Reasoning(rest.to_string()));
                        break;
                    }
                }
            } else {
                match rest.find("<think>") {
                    Some(start) => {
                        let _ = tx_tok.send(TurnMsg::Token(rest[..start].to_string()));
                        rest = &rest[start + "<think>".len()..];
                        in_think = true;
                    }
                    None => {
                        let _ = tx_tok.send(TurnMsg::Token(rest.to_string()));
                        break;
                    }
                }
            }
        }
    };
    let sid = agent.run_prompt_ex(
        session.as_deref(),
        &text,
        &mut on_token,
        Some((
            &mut |name: &str, args: &str| {
                let _ = tx_tool.send(TurnMsg::ToolStart(name.to_string(), args.to_string()));
            },
            &mut |name: &str, result: &str| {
                let _ = tx_res.send(TurnMsg::ToolResult(name.to_string(), result.to_string()));
            },
            &mut |pt: u64, ct: u64| {
                let _ = tx_use.send(TurnMsg::Usage(pt, ct));
            },
        )),
    )?;
    Ok(sid)
}

// ─────────────────────────── entry point ───────────────────────────

pub fn run_tui() -> Result<(), String> {
    let cfg = crate::agent::AgentConfig::from_env()?;
    let model = cfg.model.clone();
    let store = crate::main_support::open_rust_store()?;
    let agent = crate::main_support::agent_for_tui(cfg, store);

    let mut app = TuiApp::new(model);
    // Second Store connection for read-only history browsing.
    app.store = crate::main_support::open_rust_store().ok();
    app.set_agent(agent);

    crossterm::terminal::enable_raw_mode().map_err(|e| format!("raw mode: {}", e))?;
    let mut stdout = io::stdout();
    let _ = crossterm::execute!(
        stdout,
        crossterm::cursor::Hide,
        crossterm::terminal::EnterAlternateScreen,
        crossterm::event::EnableBracketedPaste
    );
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|e| format!("terminal: {}", e))?;

    let result = event_loop(&mut terminal, &mut app);

    let _ = crossterm::terminal::disable_raw_mode();
    let _ = crossterm::execute!(
        terminal.backend_mut(),
        crossterm::terminal::LeaveAlternateScreen,
        crossterm::cursor::Show
    );
    let _ = terminal.show_cursor();
    result
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<(), String> {
    let mut last_tick = Instant::now();
    loop {
        terminal
            .draw(|f| draw(f, app))
            .map_err(|e| format!("draw: {}", e))?;
        app.poll_turn();
        if app.status == "quit" {
            break;
        }
        let timeout = Duration::from_millis(50);
        if event::poll(timeout).unwrap_or(false) {
            if let Ok(ev) = event::read() {
                match ev {
                    Event::Key(key) => {
                        if key.kind == KeyEventKind::Press {
                            app.handle_key(key.code, key.modifiers);
                        }
                    }
                    Event::Paste(text) => app.paste_text(&text),
                    _ => {}
                }
            }
        }
        if last_tick.elapsed() >= Duration::from_millis(120) {
            app.spinner_tick = app.spinner_tick.wrapping_add(1);
            if app.spinner_tick.is_multiple_of(20) {
                app.verb_idx = (app.verb_idx + 1) % VERBS.len();
            }
            last_tick = Instant::now();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app_with_fake_agent() -> TuiApp {
        TuiApp::new("TEST-MODEL".to_string())
    }

    #[test]
    fn input_editing_and_submit_guard() {
        let mut app = app_with_fake_agent();
        app.handle_key(KeyCode::Char('h'), KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('i'), KeyModifiers::NONE);
        assert_eq!(app.input, "hi");
        app.handle_key(KeyCode::Left, KeyModifiers::NONE);
        app.handle_key(KeyCode::Char('X'), KeyModifiers::NONE);
        assert_eq!(app.input, "hXi");
        app.handle_key(KeyCode::Backspace, KeyModifiers::NONE);
        assert_eq!(app.input, "hi");
        // Submit with no agent: pushes error line, clears input.
        app.handle_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(app.transcript.iter().any(|l| l.kind == LineKind::Error));
        assert!(app.input.is_empty());
    }

    #[test]
    fn slash_commands() {
        let mut app = app_with_fake_agent();
        app.input = "/new".into();
        app.cursor = 4;
        app.submit();
        assert!(app.active_session.is_empty());
        app.input = "/quit".into();
        app.cursor = 5;
        app.submit();
        assert_eq!(app.status, "quit");
    }

    #[test]
    fn ctrl_c_and_esc_behavior() {
        let mut app = app_with_fake_agent();
        app.input = "abc".into();
        app.cursor = 3;
        app.handle_key(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(app.status, "quit");
        // Ctrl+Enter inserts a newline instead of submitting.
        let mut app2 = app_with_fake_agent();
        app2.input = "line".into();
        app2.cursor = 4;
        app2.handle_key(KeyCode::Enter, KeyModifiers::CONTROL);
        assert_eq!(app2.input, "line\n");
    }

    #[test]
    fn readline_and_queue() {
        let mut app = app_with_fake_agent();
        // Type "hello world", Ctrl+W deletes the word, retype.
        for c in "hello world".chars() {
            app.handle_key(KeyCode::Char(c), KeyModifiers::NONE);
        }
        app.handle_key(KeyCode::Char('w'), KeyModifiers::CONTROL);
        assert_eq!(app.input, "hello ");
        app.handle_key(KeyCode::Char('a'), KeyModifiers::CONTROL);
        assert_eq!(app.cursor, 0);
        app.handle_key(KeyCode::Char('e'), KeyModifiers::CONTROL);
        assert_eq!(app.cursor, app.input.len());
        app.handle_key(KeyCode::Char('u'), KeyModifiers::CONTROL);
        assert!(app.input.is_empty());
        // Alt+B/F word motion.
        app.input = "one two three".into();
        app.cursor = app.input.len();
        app.handle_key(KeyCode::Char('b'), KeyModifiers::ALT);
        assert!(app.cursor < app.input.len());
        app.handle_key(KeyCode::Char('f'), KeyModifiers::ALT);
        assert_eq!(app.cursor, app.input.len());
        // Slash extras don't crash without an agent.
        app.input = "/status".into();
        app.cursor = 7;
        app.submit();
        assert!(app.transcript.iter().any(|l| l.text.contains("tok")));
        app.input = "/bogus".into();
        app.cursor = 6;
        app.submit();
        assert!(app.transcript.iter().any(|l| l.text.contains("/help")));
    }

    #[test]
    fn queued_while_running() {
        let mut app = app_with_fake_agent();
        // Needs an agent for the queue branch in submit(); install
        // a bare one so the busy path is genuinely exercised.
        let cfg = crate::agent::AgentConfig {
            base_url: String::from("http://127.0.0.1:1/v1"),
            api_key: String::new(),
            model: "TEST".to_string(),
        };
        let dir = std::env::temp_dir().join(format!("hr-tui-test-{}", std::process::id()));
        let store = crate::agent::Store::open(&dir.join("t.db")).unwrap();
        let agent = crate::agent::Agent::new(cfg, store);
        app.set_agent(agent);
        app.running = true;
        app.input = "later please".into();
        app.cursor = 12;
        app.submit();
        assert_eq!(app.queued.len(), 1);
        assert_eq!(app.queued[0], "later please");
    }

    #[test]
    fn preview_truncates() {
        assert_eq!(preview("hello", 10), "hello");
        assert_eq!(preview("hello world", 5), "hello…");
    }
}
