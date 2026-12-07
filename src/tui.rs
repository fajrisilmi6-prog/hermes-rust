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
//! Keys: Enter submit · Ctrl+Enter newline · Esc stop/clear ·
//! Ctrl+C quit (or stop a running turn) · PgUp/PgDn scroll ·
//! Tab cycle panels · /new new session · /clear reset transcript.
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
use std::io::{self, Write};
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
        if let Some(store) = self.store.as_ref() {
            if let Ok(msgs) = store.history(session_id) {
                for m in msgs {
                    match m.role.as_str() {
                        "user" => self.push(LineKind::User, m.content.as_deref().unwrap_or("")),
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
                                    self.push(LineKind::Agent, c);
                                }
                            }
                        }
                        "tool" => self.push(
                            LineKind::Tool,
                            &preview(m.content.as_deref().unwrap_or(""), 200),
                        ),
                        _ => {}
                    }
                }
            }
        }
        self.scroll = usize::MAX;
    }

    fn push(&mut self, kind: LineKind, text: &str) {
        for part in text.split('\n') {
            self.transcript.push(TranscriptLine {
                kind: kind.clone(),
                text: part.to_string(),
            });
        }
        if self.scroll == usize::MAX {
            self.scroll = 0;
        }
    }

    pub fn submit(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.running {
            return;
        }
        self.input.clear();
        self.cursor = 0;
        if text == "/new" {
            self.new_session();
            return;
        }
        if text == "/clear" {
            self.transcript.clear();
            return;
        }
        if text == "/quit" || text == "/exit" {
            self.status = "quit".to_string();
            return;
        }
        if self.agent.is_none() {
            self.push(LineKind::Error, "agent not ready");
            return;
        }
        self.start_turn(text);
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

        std::thread::spawn(move || {
            let out = run_turn_worker(cfg, session, text, tx.clone());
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
                let done = !matches!(msg, TurnMsg::Token(_));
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
                    self.status = "idle".to_string();
                    self.refresh_sessions();
                    self.refresh_artifacts();
                }
                TurnMsg::Failed(e) => {
                    self.running = false;
                    self.status = "error".to_string();
                    self.push(LineKind::Error, &format!("agent error: {}", e));
                }
                TurnMsg::Token(_) => {}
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
                self.artifacts.push(e.file_name().to_string_lossy().into_owned());
            }
        }
        self.artifacts.sort();
    }

    pub fn handle_key(&mut self, code: KeyCode, modifiers: KeyModifiers) {
        let ctrl = modifiers.contains(KeyModifiers::CONTROL);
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
                    self.scroll = self.scroll.saturating_sub(1);
                }
            },
            KeyCode::Down => match self.panel {
                Panel::Left => self.step_session(1),
                _ => {
                    self.scroll = self.scroll.saturating_add(1);
                }
            },
            KeyCode::Char(c) => {
                if !ctrl && !modifiers.contains(KeyModifiers::ALT) {
                    self.input.insert(self.cursor, c);
                    self.cursor += 1;
                }
            }
            _ => {}
        }
    }

    fn stop_turn(&mut self, status: &str) {
        self.running = false;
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
        Span::styled(
            &app.model,
            Style::default().fg(Color::Rgb(148, 163, 184)),
        ),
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
    let bar = Line::from(vec![
        Span::styled(format!(" {} ", spinner), Style::default().fg(status_color)),
        Span::styled(
            &app.status,
            Style::default().fg(Color::Rgb(226, 232, 240)),
        ),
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
            "Enter send · Ctrl+Enter newline · Esc stop · Ctrl+C quit · PgUp/PgDn scroll · Tab panel · /new /clear /quit",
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
            Span::styled(
                "⚡ ",
                Style::default().fg(Color::Rgb(167, 139, 250)),
            ),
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
    }
    if app.transcript.is_empty() {
        lines.push(Line::from(Span::styled(
            "  Ask Hermes anything — try “what tools do you have?”",
            Style::default().fg(Color::Rgb(100, 116, 139)),
        )));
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
    let mut ilines: Vec<Line> = vec![Line::from(vec![
        Span::styled(
            "> ",
            Style::default()
                .fg(Color::Rgb(99, 102, 241))
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(input_disp),
    ])];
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
        let (mark, c) = if *done {
            ("✓", Color::Rgb(74, 222, 128))
        } else {
            ("○", Color::Rgb(148, 163, 184))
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
            Span::styled(
                "model  ",
                Style::default().fg(Color::Rgb(148, 163, 184)),
            ),
            Span::styled(
                &app.model,
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                "state  ",
                Style::default().fg(Color::Rgb(148, 163, 184)),
            ),
            Span::styled(
                &app.status,
                Style::default().fg(Color::Rgb(226, 232, 240)),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                "keys   ",
                Style::default().fg(Color::Rgb(148, 163, 184)),
            ),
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
) -> Result<String, String> {
    let store = crate::main_support::open_rust_store()?;
    let mut agent = crate::main_support::agent_for_tui(cfg, store);
    let tx2 = tx.clone();
    let mut cb = move |t: &str| {
        let _ = tx2.send(TurnMsg::Token(t.to_string()));
    };
    let sid = agent.run_prompt(session.as_deref(), &text, &mut cb)?;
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
        crossterm::terminal::EnterAlternateScreen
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
            if let Ok(Event::Key(key)) = event::read() {
                if key.kind == KeyEventKind::Press {
                    app.handle_key(key.code, key.modifiers);
                }
            }
        }
        if last_tick.elapsed() >= Duration::from_millis(120) {
            app.spinner_tick = app.spinner_tick.wrapping_add(1);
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
    fn preview_truncates() {
        assert_eq!(preview("hello", 10), "hello");
        assert_eq!(preview("hello world", 5), "hello…");
    }
}
