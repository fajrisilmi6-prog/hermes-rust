//! Read-only access to the Python Hermes session store (`state.db`).
//!
//! The Rust binary opens the DB read-only (`mode=ro`) — it never writes to
//! the live Python Hermes database. That keeps the two implementations
//! side-by-side safe during the incremental port.

use rusqlite::{Connection, OpenFlags};
use std::path::Path;

fn open_ro(db: &Path) -> Result<Connection, String> {
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("open {}: {}", db.display(), e))
}

/// Count rows in `sessions` (0 if the table does not exist yet).
pub fn session_count(db: &Path) -> Result<i64, String> {
    let conn = open_ro(db)?;
    conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get::<_, i64>(0))
        .map_err(|e| format!("count sessions: {}", e))
}

/// List the most recent sessions as `id<TAB>updated_at<TAB>title`.
/// Falls back to selecting whichever of the known columns exist, so a
/// `state.db` with a slightly different schema still lists something.
pub fn sessions_ls(db: &Path, limit: usize) -> Result<Vec<String>, String> {
    let conn = open_ro(db)?;
    let has_table: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sessions'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .unwrap_or(false);
    if !has_table {
        return Err(format!("no `sessions` table in {}", db.display()));
    }
    // Probe optional columns so we don't hard-crash on schema drift.
    let cols: Vec<String> = {
        let mut stmt = conn
            .prepare("PRAGMA table_info(sessions)")
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(1))
            .map_err(|e| e.to_string())?;
        for c in rows.flatten() {
            out.push(c);
        }
        out
    };
    let has = |name: &str| cols.iter().any(|c| c.eq_ignore_ascii_case(name));
    let id_col = if has("id") { "id" } else { "rowid" };
    let title_expr = if has("title") {
        "COALESCE(title, '')"
    } else {
        "''"
    };
    let upd_expr = if has("updated_at") {
        "updated_at"
    } else if has("started_at") {
        "started_at"
    } else {
        "0"
    };
    let sql = format!(
        "SELECT CAST({} AS TEXT), CAST({} AS TEXT), {} FROM sessions ORDER BY {} DESC LIMIT ?1",
        id_col, upd_expr, title_expr, upd_expr
    );
    let mut stmt = conn.prepare(&sql).map_err(|e| format!("prepare: {}", e))?;
    let mapped = stmt
        .query_map([limit as i64], |r| {
            Ok(format!(
                "{}\t{}\t{}",
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?
            ))
        })
        .map_err(|e| format!("query: {}", e))?;
    let mut out = Vec::new();
    for row in mapped {
        out.push(row.map_err(|e| e.to_string())?);
    }
    Ok(out)
}
