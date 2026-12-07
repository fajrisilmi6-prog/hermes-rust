//! Skill loader: scan `~/.hermes/skills/**` for `SKILL.md` files.
//!
//! Format (interoperates with the Python loader):
//! - Markdown with YAML frontmatter at the top:
//!   `name: <id>`, `description: <one line>` between `---` markers.
//! - Body = the instructions below the frontmatter.
//!
//! Skills may nest one level deep (`<category>/<skill>/SKILL.md`).
//! The index is built once at agent startup; the full body is read
//! on demand via the `load_skill` tool / `skills show` command.

use std::path::{Path, PathBuf};

/// One indexed skill (metadata only; body loaded on demand).
pub struct SkillInfo {
    pub name: String,
    pub description: String,
}

fn fm_value(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.strip_prefix(':')?;
    let mut v = rest.trim().to_string();
    // Strip a trailing `# comment` only when not quoted (line-scan
    // YAML, same approach as the config parser).
    if !v.starts_with('"') && !v.starts_with('\'') {
        if let Some(idx) = v.find(" #") {
            v = v[..idx].trim().to_string();
        }
    }
    v = v.trim_matches(|c| c == '"' || c == '\'').to_string();
    Some(v)
}

/// Parse the frontmatter of a SKILL.md: (name, description).
/// Falls back to the parent directory name for `name`.
pub fn parse_frontmatter(text: &str, fallback_name: &str) -> (String, String) {
    let mut name = String::new();
    let mut desc = String::new();
    let mut in_fm = false;
    let mut seen_open = false;
    for line in text.lines() {
        let t = line.trim();
        if t == "---" {
            if !seen_open {
                seen_open = true;
                in_fm = true;
                continue;
            }
            break;
        }
        if !in_fm {
            continue;
        }
        if name.is_empty() {
            if let Some(v) = fm_value(t, "name") {
                name = v;
            }
        }
        if let Some(v) = fm_value(t, "description") {
            desc = v;
        }
    }
    if name.is_empty() {
        name = fallback_name.to_string();
    }
    (name, desc)
}

/// The skill body = everything after the closing `---` frontmatter
/// marker (or the whole text when there is no frontmatter).
pub fn skill_body(text: &str) -> String {
    let mut markers = 0;
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        if line.trim() == "---" {
            markers += 1;
            if markers == 2 {
                return text[offset + line.len()..]
                    .trim_start_matches('\n')
                    .trim_end()
                    .to_string();
            }
        }
        offset += line.len();
    }
    text.trim_start().to_string()
}

/// Scan `<root>/*/SKILL.md` and `<root>/*/*/SKILL.md`. Sorted by name.
pub fn scan_skills(root: &Path) -> Vec<SkillInfo> {
    let mut out: Vec<SkillInfo> = Vec::new();
    walk_skills(root, 0, &mut out);
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn walk_skills(dir: &Path, depth: usize, out: &mut Vec<SkillInfo>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() {
            let md = p.join("SKILL.md");
            if md.is_file() {
                if let Ok(text) = std::fs::read_to_string(&md) {
                    let parent = p
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let (name, description) = parse_frontmatter(&text, &parent);
                    out.push(SkillInfo { name, description });
                }
            } else if depth < 2 {
                walk_skills(&p, depth + 1, out);
            }
        }
    }
}

/// Locate the SKILL.md file for a skill name under `root`.
pub fn find_skill_path(root: &Path, name: &str) -> Option<PathBuf> {
    find_skill_path_at(root, name, 0)
}

fn find_skill_path_at(dir: &Path, name: &str, depth: usize) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let md = p.join("SKILL.md");
        if md.is_file() {
            let parent = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            if parent == name {
                return Some(md);
            }
            if let Ok(text) = std::fs::read_to_string(&md) {
                let (n, _) = parse_frontmatter(&text, &parent);
                if n == name {
                    return Some(md);
                }
            }
        } else if depth < 2 {
            if let Some(found) = find_skill_path_at(&p, name, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// Load a skill body by name (frontmatter stripped).
pub fn load_skill_body(root: &Path, name: &str) -> Result<String, String> {
    match find_skill_path(root, name) {
        Some(path) => {
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("read {}: {}", path.display(), e))?;
            Ok(skill_body(&text))
        }
        None => Err(format!("unknown skill: {}", name)),
    }
}

/// Render the compact skills index appended to the system prompt.
pub fn skills_index_text(skills: &[SkillInfo]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "\n\nAvailable skills (load the full instructions with the `load_skill` tool when one matches the task):\n",
    );
    for sk in skills {
        s.push_str(&format!("- {}: {}\n", sk.name, sk.description));
    }
    s
}
