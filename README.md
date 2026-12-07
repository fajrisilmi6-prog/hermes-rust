# hermes-rust

Rewrite of [Hermes Agent](https://github.com/NousResearch/hermes-agent) in Rust.
GitHub Actions is the build farm; the homeserver never compiles Rust locally.

## Status: build pipeline proven + agent core running (verified in Actions)

Before porting 931k lines (1,161 units per `rust-anything analyze`) unit by
unit, v0 proves the delivery path end to end:

- `hermes-rust doctor` — resolves `$HERMES_HOME`, opens `state.db` read-only
- `hermes-rust sessions ls [N]` — lists recent sessions from the Python store
- `hermes-rust chat <prompt>` — real agent loop done: OpenAI-compatible streaming + tool calling (`read_file`/`exec`), own SQLite store

The workflow `.github/workflows/rebuild.yml` runs fmt, clippy, tests, a
release build, a smoke check, and uploads `hermes-rust-linux-x86_64` as an
artifact on every push to `main`.

The Rust binary opens `state.db` with `mode=ro` only — it never writes to the
live Python Hermes database during the strangler-port phase.

## Next spikes (risk-ordered)

1. ~~Agent loop core: provider transport (OpenAI-compatible streaming) + tool
   dispatch that matches Python Hermes semantics.~~ Done (5fad383+845799d,
   CI run 47737146064 green incl. gnu+musl builds).
2. ~~Config: parse `~/.hermes/config.yaml` (`model.default`/`base_url`/`api_key`;
   env `HERMES_RUST_*` wins, no new YAML dep).~~ Done (363a7c6+172cb19):
   env > `config.yaml` > `.env` `key_env` of the matching `custom_providers`
   entry > defaults. Verified end-to-end with zero env vars (CI 47799119499).
3. Gateway: two transports behind the same bridge core.
   - `hermes-rust gateway [bind]` (default `127.0.0.1:8642`) — localhost
     webhook (`/health`, `/webhook`), Telegram-update + generic JSON shapes,
     stable per-conversation sessions (`gateway_sessions` map).
   - `hermes-rust telegram` — live Telegram long-poll (`getUpdates` 30s,
     `sendMessage` replies, `TELEGRAM_ALLOWED_USERS` allowlist). Token from
     `TELEGRAM_BOT_TOKEN` (env or `~/.hermes/.env`). First TLS dep: `ureq`.
   - `hermes-rust discord` — live Discord gateway (v10): identify/resume,
     heartbeats, MESSAGE_CREATE → agent → REST reply, reconnect backoff.
     Token from `DISCORD_BOT_TOKEN` (env or `~/.hermes/.env`). TLS: rustls
     via `tokio-tungstenite`; agent runs on `spawn_blocking`.
   - `hermes-rust whatsapp` — live WhatsApp over the local Baileys bridge
     (`GET /messages` poll drains the queue — bridge already applies
     DM/group policy — replies via `POST /send`). Bridge URL from
     `HERMES_RUST_WHATSAPP_BRIDGE_URL` / `WHATSAPP_BRIDGE_URL`
     (default `http://127.0.0.1:3000`); token from
     `HERMES_WHATSAPP_BRIDGE_TOKEN` (env or `~/.hermes/.env`).
   - `hermes-rust cron` — ticker over the Python `cron/jobs.json`
     (read-only; state in our own `cron_state` table). Cron exprs,
     intervals and one-shot jobs; script jobs via `sh`, prompt jobs via
     the agent; delivery to `discord:` / `whatsapp:` / `telegram:`
     targets (tokens from env/`.env`), else stderr.
   - `hermes-rust skills [show <name>]` — list/load skills from
     `~/.hermes/skills` (frontmatter index; the agent also gets the
     index in its system prompt and a `load_skill` tool).
   - Always-on context: `SOUL.md` + `memories/MEMORY.md` +
     `memories/USER.md` are loaded from the Hermes home at startup
     and injected into the system prompt (same files the Python
     gateway uses; 8000-char cap each).
   - `hermes-rust tui` — interactive terminal UI cloned from
     Antigravity's agent surface: dark three-panel IDE layout
     (SESSIONS + SKILLS left rail, chat transcript with a glowing
     indigo prompt box center, ARTIFACTS + TASK LIST + RUNTIME
     right rail, status bar with spinner/elapsed/session). Turns
     run on a worker thread streaming tokens over a channel;
     PgUp/PgDn scrolls, Tab cycles panels, Esc/Ctrl+C stops or
     quits, `/new` `/clear` `/quit` slash commands. Feature pass
     against the Python Ink TUI: readline editing (Ctrl+A/E/U/K/W,
     Alt+B/F/D, input history), message queueing while busy,
     `[HH:MM]` timestamps (`/timestamps`), live tool-call cards
     (`/details`), a collapsible reasoning block, Hermes busy
     verbs + a context usage gauge in the status rule, todo
     glyphs `[x]/[>]`, and a real slash registry (`/stop`,
     `/status`, `/tools`, `/skills`, `/sessions`, `/history`,
     `/title`, `/model`); unknown commands error with
     "not available in hermes-rust yet". Layout stays three-panel
     per the Antigravity clone request; the Ink one-column layout
     (huge `ui-tui/` with overlays, model picker, pets) is the
     known remaining difference.
4. Strangler units from the analyze plan (618 Ready candidates) via
   `rust-anything record/diff/gate`, built only in Actions.

## Local build

Requires a Rust toolchain; CI is the source of truth:

```sh
cargo test
cargo build --release
./target/release/hermes-rust doctor
```
